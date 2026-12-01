"""Run EMA Workbench experiments for one (country, asset, scenario) combination.

Usage:
    python -m src.run_experiments --country LUX --asset roads --scenario flood_absprot_ds --n 3000
    python -m src.run_experiments --country LUX --asset roads --scenario flood_absprot_ds \\
        --sampler sobol --n 512 --workers 8

Scenarios (src/ema_model.py::SCENARIOS): six river-flood variants
(flood_baseline / flood_absprot / flood_noprot, each with a _ds twin that uses
a multiplicative depth error instead of an additive one), the same six mirrored
for coastal, plus earthquake, windstorm and windstorm_absprot.

With --sampler sobol, --n is the SALib base sample size N (use a power of 2);
the actual number of model runs is N * (2k + 2), k = number of uncertainty
factors (varies by scenario - see ema_model.py), or N * (k + 2) when the config
sets sobol.second_order: false (S1/ST only). Analyze Sobol results with
`python -m src.analyze_sobol`.

Results are saved as a tar.gz into a per-country subfolder (results/<ISO3>/),
named so that no (country, asset, scenario, sampler) combination can ever
overwrite another - re-running the same combo adds a new timestamped file
rather than replacing the old one.
"""

import argparse
from datetime import datetime
from importlib.metadata import version

from ema_workbench import (
    MultiprocessingEvaluator,
    Samplers,
    SequentialEvaluator,
    ema_logging,
    save_results,
)

from .ema_model import SCENARIOS, build_model
from .sobol_design import runs_per_base, second_order_enabled
from .paths import (
    country_results_dir,
    load_config,
    result_stem,
    set_asset_override,
    set_country_override,
    set_scenario_override,
)

# ema_workbench 3 takes the S1/ST-only switch as uncertainty_sampling_kwargs;
# 2.x (2.5.3 is what the MIRACA book environment pins) has no such argument, and
# its SobolSampler cannot be passed as uncertainty_sampling there, so 2.x gets
# the Sobol designs generated up front and passed as `scenarios` instead. Both
# draw them with SALib's sobol.sample, so the row layout is the same.
EMA_MAJOR = int(version("ema_workbench").split(".")[0])


def _sobol_designs_2x(model, n: int, second_order: bool):
    from ema_workbench.em_framework.salib_samplers import SobolSampler
    from ema_workbench.em_framework.samplers import sample_uncertainties

    return sample_uncertainties(model, n, sampler=SobolSampler(second_order=second_order))


def perform(model, sampler: str, n: int, workers: int = 1, second_order: bool = True,
            progress_bar: bool = True):
    """Run one experiment set; returns ema_workbench's (experiments, outcomes).

    sampler is "lhs" (n experiments) or "sobol" (base sample size n, Saltelli
    design with or without the second-order rows). progress_bar=False sends
    ema_workbench's progress to its logger instead of a tqdm bar on stderr
    (which fills a notebook's saved output with one line per update).
    """
    kwargs = {"scenarios": n}
    if not progress_bar:
        kwargs["log_progress"] = True
    if sampler == "sobol":
        if EMA_MAJOR >= 3:
            kwargs["uncertainty_sampling"] = Samplers.SOBOL
            kwargs["uncertainty_sampling_kwargs"] = {"calc_second_order": second_order}
        else:
            kwargs["scenarios"] = _sobol_designs_2x(model, n, second_order)

    if workers > 1:
        with MultiprocessingEvaluator(model, n_processes=workers) as evaluator:
            return evaluator.perform_experiments(**kwargs)
    with SequentialEvaluator(model) as evaluator:
        return evaluator.perform_experiments(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1000,
                        help="number of experiments (LHS) or base sample size N (Sobol)")
    parser.add_argument("--sampler", choices=["lhs", "sobol"], default="lhs")
    parser.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    parser.add_argument("--tag", type=str, default="", help="optional extra tag for the output filename")
    parser.add_argument("--country", default=None, help="ISO3 override of config country")
    parser.add_argument("--asset", default=None, help="asset type override; any asset in src/curves.py::ASSET_CONFIGS")
    parser.add_argument("--scenario", choices=SCENARIOS, default=None,
                        help=f"modeling scenario (default: src.paths.DEFAULT_SCENARIO); one of {SCENARIOS}")
    args = parser.parse_args()

    set_country_override(args.country)
    set_asset_override(args.asset)
    set_scenario_override(args.scenario)
    ema_logging.log_to_stderr(ema_logging.INFO)
    cfg = load_config()
    print(f"Country: {cfg['country']}  Asset: {cfg['asset_type']}  Scenario: {cfg['scenario']}")
    model = build_model(cfg)

    second_order = second_order_enabled(cfg)
    if args.sampler == "sobol":
        if args.n & (args.n - 1) != 0:
            print(f"WARNING: Sobol base sample n={args.n} is not a power of 2; "
                  "SALib convergence properties are better with one.")
        k = len(model.uncertainties)
        print(f"Sobol/Saltelli: N={args.n}, k={k} -> {args.n * runs_per_base(k, second_order)} "
              f"model runs (second order {'included' if second_order else 'not sampled'})")

    results = perform(model, args.sampler, args.n, args.workers, second_order)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    out = (
        country_results_dir(cfg)
        / f"experiments_{result_stem(cfg)}_{args.sampler}_n{args.n}{tag}_{stamp}.tar.gz"
    )
    save_results(results, out)
    print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
