#!/bin/bash -l
# ---------------------------------------------------------------------------
# Hands-off follow-up for the polygon-fix batch: once its Stage 2 jobs have all
# left the queue, test convergence at N = 8192 and resubmit at N = 32768 only the
# combinations that still fail. Nothing needs a person in between.
#
#   DRY=1 bash reruns/20261120_polygon_fix/auto_convergence.sh   # checks only
#   bash reruns/20261120_polygon_fix/auto_convergence.sh         # set it up (login node)
#
# How it waits: a 1-CPU job (conv_autowatch) checks the queue for the batch's own
# Stage 2 job ids (from jobs_<scenario>.log) and, while any are left, resubmits
# itself to start again POLL_MIN minutes later (--begin). So it holds a job slot
# for seconds per check, not for days like a polling job would, and it never
# chains dependencies (SLURM's max_depend_depth broke that on 2026-11-20).
#
# When the batch is done, the watcher submits one job (conv_autorun) that
#   1. reads the final state of every batch job (sacct) and writes
#      auto/completed_combos.csv: the combinations whose N = 8192 rerun COMPLETED.
#      A failed rerun leaves the pre-fix archive the newest, so those
#      combinations are left out of the plan and listed in auto/failed_combos.csv;
#   2. python -m src.convergence_tests --resume (tests the new archives);
#   3. python -m src.plan_convergence_reruns with the criteria of the last plan
#      (ST rank-rho + halfwidth, N = 32768 only), limited to completed_combos.csv;
#   4. bash convergence/reruns/<stamp>/submit.sh in the polygon-fix venv: backs
#      up, submits the reruns and the retest job that tests them afterwards;
#   5. mails a report (auto/report.txt).
#
# Settings (environment): POLL_MIN (30), AUTO_SUBMIT (1; 0 = plan but do not
# submit), MAIL_TO (default: the address in notify_when_drained.sh), EXCLUDE,
# PARTITION, RUN_CPUS (32), RUN_MEM (64G), RUN_TIME (120:00:00).
#
# Stop it:  scancel -n conv_autowatch -u $USER   (and conv_autorun, if it started)
# ---------------------------------------------------------------------------
set -uo pipefail
MODE=${1:-setup}

HERE=${AUTO_HERE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
SELF="${HERE}/auto_convergence.sh"
REPO=$(cd "${HERE}/../.." && pwd)
AUTO="${HERE}/auto"
USER_NAME=${USER:-$(id -un)}
USER_DIR=${USER_DIR:-/scistor/ivm/${USER_NAME}}
export VENV=${VENV:-${USER_DIR}/.venvs/miraca_uq_dsfix}
export PYTHON=${VENV}/bin/python
export MODULES=${MODULES:-"gdal/3.6.2"}
export MIRACA_CONFIG=${MIRACA_CONFIG:-${REPO}/config.cluster.yml}
export EXCLUDE=${EXCLUDE:-node002,node009}
POLL_MIN=${POLL_MIN:-30}
AUTO_SUBMIT=${AUTO_SUBMIT:-1}
RUN_CPUS=${RUN_CPUS:-32}
RUN_MEM=${RUN_MEM:-64G}
RUN_TIME=${RUN_TIME:-120:00:00}
PARTITION=${PARTITION:-}
# The address lives in one place only, notify_when_drained.sh.
MAIL_TO=${MAIL_TO:-$(sed -n 's/^MAIL_TO=\${MAIL_TO:-\([^}]*\)}.*/\1/p' "${REPO}/notify_when_drained.sh" | head -1)}
# The same criteria as the last convergence plan (convergence/reruns/20261117_1334).
PLAN_ARGS=(--index ST --criteria rank-rho halfwidth --min-n 32768 --max-n 32768 --only-current-n 8192)

mkdir -p "${AUTO}"
log() { echo "$(date '+%F %T')  $*" | tee -a "${AUTO}/watch.log"; }

# id scenario country asset, for every Stage 2 job of the batch (not N = 32768)
batch_jobs() {
    local f scen
    for f in "${HERE}"/jobs_*.log; do
        scen=$(basename "$f" .log); scen=${scen#jobs_}
        case "$scen" in n32768|stage1*) continue ;; esac
        sed -n "s/^submitted \([A-Z]\{3\}\)_\([a-z]*\): run=\([0-9]*\).*/\3 ${scen} \1 \2/p" "$f"
    done
}

# "id state reason" for every batch job still queued or running
remaining() {
    squeue -h -u "${USER_NAME}" -o "%i %T %r" \
        | awk 'NR==FNR {w[$1]; next} ($1 in w)' <(batch_jobs | cut -d' ' -f1) -
}

mail_report() {   # subject file
    if command -v mail >/dev/null 2>&1; then mail -s "$1" "${MAIL_TO}" < "$2"
    elif command -v mailx >/dev/null 2>&1; then mailx -s "$1" "${MAIL_TO}" < "$2"
    elif command -v sendmail >/dev/null 2>&1; then
        { echo "To: ${MAIL_TO}"; echo "Subject: $1"; echo; cat "$2"; } | sendmail -t
    else echo "[no mail command on $(hostname); report at $2]"; fi
}

clean_env() {   # submitting from inside a job: drop its SLURM_* so the new job starts clean
    local v
    for v in $(compgen -v SLURM_); do unset "$v"; done
}

submit() {   # sbatch arguments...; retries, because one failed sbatch would end the chain
    local i jid
    for i in 1 2 3 4 5; do
        jid=$(clean_env; sbatch --parsable "$@" 2>>"${AUTO}/sbatch.err") && { echo "$jid"; return 0; }
        sleep 60
    done
    return 1
}

COMMON=(--export=ALL,AUTO_HERE="${HERE}" --exclude="${EXCLUDE}" --mail-user="${MAIL_TO}")
[[ -n "${PARTITION}" ]] && COMMON+=(--partition="${PARTITION}")

submit_watch() {   # begin-time
    submit "${COMMON[@]}" --job-name=conv_autowatch --begin="$1" --ntasks=1 --cpus-per-task=1 \
        --mem=1G --time=00:15:00 --mail-type=FAIL \
        --output="${AUTO}/watch_%j.out" --error="${AUTO}/watch_%j.err" "${SELF}" watch
}

case "${MODE}" in
# ── set up (login node) ─────────────────────────────────────────────────────
setup)
    [[ -n "${MAIL_TO}" ]] || { echo "No mail address (MAIL_TO)." >&2; exit 1; }
    [[ -x "${PYTHON}" ]] || { echo "No venv at ${VENV}." >&2; exit 1; }
    n_all=$(batch_jobs | wc -l)
    [[ "${n_all}" -gt 0 ]] || { echo "No batch job ids found in ${HERE}/jobs_*.log." >&2; exit 1; }
    big=$(squeue -h -u "${USER_NAME}" -o "%i" \
          | grep -xFf <(grep -o 'run=[0-9]*' "${HERE}/jobs_n32768.log" | cut -d= -f2) || true)
    if [[ -n "${big}" ]]; then
        echo "The N = 32768 jobs of this batch are still queued; cancel them first:" >&2
        echo "  scancel $(echo ${big})" >&2
        exit 1
    fi
    if squeue -h -u "${USER_NAME}" -n conv_autowatch,conv_autorun -o %i | grep -q .; then
        echo "A conv_autowatch/conv_autorun job is already queued; not adding a second." >&2
        exit 1
    fi
    [[ -e "${AUTO}/run_submitted" ]] && { echo "Already ran: ${AUTO}/run_submitted" >&2; exit 1; }
    echo "Batch: ${n_all} Stage 2 jobs, $(remaining | wc -l) still queued or running."
    echo "Then: convergence tests, plan (${PLAN_ARGS[*]}), auto-submit=${AUTO_SUBMIT}."
    echo "venv ${VENV}; mail to ${MAIL_TO}; checks every ${POLL_MIN} min."
    [[ -n "${DRY:-}" ]] && { echo "DRY set - nothing submitted."; exit 0; }
    jid=$(submit_watch now) || { echo "sbatch failed: $(tail -3 "${AUTO}/sbatch.err")" >&2; exit 1; }
    log "setup: watcher ${jid} submitted (${n_all} batch jobs)"
    echo "Watcher: ${jid}. Log: ${AUTO}/watch.log. Stop: scancel -n conv_autowatch -u ${USER_NAME}"
    ;;

# ── one check (1-CPU job) ───────────────────────────────────────────────────
watch)
    left=$(remaining)
    n_left=$(grep -c . <<<"${left}" || true)
    # Jobs that can never start do not count as work still to come.
    n_live=$(grep -vc DependencyNeverSatisfied <<<"${left}" || true)
    [[ -z "${left}" ]] && n_live=0
    if [[ "${n_live}" -gt 0 ]]; then
        if jid=$(submit_watch "now+${POLL_MIN}minutes"); then
            log "watch: ${n_left} batch job(s) left; next check ${jid} in ${POLL_MIN} min"
            exit 0
        fi
        log "watch: could not resubmit the watcher - automation stopped"
        printf 'The conv_autowatch chain could not resubmit itself (sbatch from %s failed):\n%s\n%s batch jobs still queued.\nRestart: bash %s\n' \
            "$(hostname)" "$(tail -5 "${AUTO}/sbatch.err")" "${n_left}" "${SELF}" > "${AUTO}/report.txt"
        mail_report "MIRACA: convergence automation STOPPED" "${AUTO}/report.txt"
        exit 1
    fi
    [[ -e "${AUTO}/run_submitted" ]] && { log "watch: run already submitted; nothing to do"; exit 0; }
    if jid=$(submit "${COMMON[@]}" --job-name=conv_autorun --ntasks=1 --cpus-per-task="${RUN_CPUS}" \
            --mem="${RUN_MEM}" --time="${RUN_TIME}" --mail-type=END,FAIL \
            --output="${AUTO}/run_%j.out" --error="${AUTO}/run_%j.err" "${SELF}" run); then
        echo "${jid}" > "${AUTO}/run_submitted"
        log "watch: batch drained (${n_left} never-startable left); run job ${jid} submitted"
        exit 0
    fi
    log "watch: batch drained but the run job could not be submitted"
    printf 'Batch drained, but sbatch for conv_autorun failed on %s:\n%s\nRun by hand: sbatch ... %s run\n' \
        "$(hostname)" "$(tail -5 "${AUTO}/sbatch.err")" "${SELF}" > "${AUTO}/report.txt"
    mail_report "MIRACA: convergence automation STOPPED" "${AUTO}/report.txt"
    exit 1
    ;;

# ── after the batch (RUN_CPUS job) ──────────────────────────────────────────
run)
    REPORT="${AUTO}/report.txt"
    module load ${MODULES} 2>/dev/null || true
    cd "${REPO}" || exit 1
    STATUS="ok"
    {
        echo "MIRACA polygon-fix batch: automatic convergence follow-up"
        echo "$(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-?}"
        echo
    } > "${REPORT}"

    # 1. final state of every batch job -> completed / failed combinations
    batch_jobs > "${AUTO}/batch_jobs.txt"
    sacct -n -P -X -o JobID,State -j "$(cut -d' ' -f1 "${AUTO}/batch_jobs.txt" | paste -sd,)" \
        | tr '|' ' ' > "${AUTO}/batch_states.txt"
    awk 'NR==FNR {st[$1]=$2; next}
         {k=$3","$4","$2; s=($1 in st) ? st[$1] : "UNKNOWN"; seen[k]=1
          if (s=="COMPLETED") ok[k]=1; else if (!(k in last)) last[k]=s}
         END {print "country,asset,scenario" > ok_f; print "country,asset,scenario,state" > bad_f
              for (k in seen) if (k in ok) print k >> ok_f; else print k","last[k] >> bad_f}' \
        ok_f="${AUTO}/completed_combos.csv" bad_f="${AUTO}/failed_combos.csv" \
        "${AUTO}/batch_states.txt" "${AUTO}/batch_jobs.txt"
    n_ok=$(($(wc -l < "${AUTO}/completed_combos.csv") - 1))
    n_bad=$(($(wc -l < "${AUTO}/failed_combos.csv") - 1))
    {
        echo "Batch: ${n_ok} combination(s) rerun at N = 8192, ${n_bad} without a completed rerun."
        [[ "${n_bad}" -gt 0 ]] && { echo "Not planned (newest archive is still pre-fix) - rerun these by hand:"
                                   tail -n +2 "${AUTO}/failed_combos.csv" | sort | sed 's/^/  /'; }
        echo
    } >> "${REPORT}"

    # 2. convergence tests on the new archives
    echo "--- convergence tests ---" >> "${REPORT}"
    if "${PYTHON}" -W ignore -m src.convergence_tests --resume --workers "${SLURM_CPUS_PER_TASK:-${RUN_CPUS}}" \
            > "${AUTO}/convergence_tests.log" 2>&1; then
        tail -n 4 "${AUTO}/convergence_tests.log" >> "${REPORT}"
        "${PYTHON}" -m src.screening_factors > "${AUTO}/screening_factors.log" 2>&1 \
            || echo "(screening_factors failed - see auto/screening_factors.log)" >> "${REPORT}"
    else
        STATUS="FAILED in convergence_tests"
        tail -n 20 "${AUTO}/convergence_tests.log" >> "${REPORT}"
    fi

    # 3. plan, 4. submit
    if [[ "${STATUS}" == ok ]]; then
        printf '\n--- plan ---\n' >> "${REPORT}"
        if "${PYTHON}" -m src.plan_convergence_reruns "${PLAN_ARGS[@]}" \
                --combos "${AUTO}/completed_combos.csv" > "${AUTO}/plan.log" 2>&1; then
            cat "${AUTO}/plan.log" >> "${REPORT}"
            FOLDER=$(sed -n 's/^Wrote \(.*\)\. On the cluster.*/\1/p' "${AUTO}/plan.log" | tail -1)
            if [[ -z "${FOLDER}" ]]; then
                echo "Nothing to rerun at N = 32768." >> "${REPORT}"
            elif [[ "${AUTO_SUBMIT}" != 1 ]]; then
                echo "AUTO_SUBMIT=${AUTO_SUBMIT}: not submitted. Submit with: bash ${FOLDER}/submit.sh" >> "${REPORT}"
            else
                printf '\n--- submit %s ---\n' "${FOLDER}" >> "${REPORT}"
                if (clean_env; bash "${FOLDER}/submit.sh") > "${AUTO}/submit.log" 2>&1; then
                    grep -E "^Submitted|retest job|run=" "${AUTO}/submit.log" >> "${REPORT}"
                else
                    STATUS="FAILED in submit.sh"
                    tail -n 20 "${AUTO}/submit.log" >> "${REPORT}"
                fi
            fi
        else
            STATUS="FAILED in plan_convergence_reruns"
            tail -n 20 "${AUTO}/plan.log" >> "${REPORT}"
        fi
    fi

    echo >> "${REPORT}"; echo "Status: ${STATUS}. Logs: ${AUTO}/" >> "${REPORT}"
    cat "${REPORT}"
    SUBJ="MIRACA: polygon-fix batch done, convergence follow-up ${STATUS}"
    [[ "${n_bad}" -gt 0 ]] && SUBJ="${SUBJ} (${n_bad} combination(s) without a rerun)"
    mail_report "${SUBJ}" "${REPORT}"
    [[ "${STATUS}" == ok ]]
    ;;

*)
    echo "usage: $0 [setup|watch|run]" >&2; exit 2 ;;
esac
