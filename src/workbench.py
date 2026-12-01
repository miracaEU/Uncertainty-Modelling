"""Notebook API for the uncertainty model: the MIRACA book chapter runs through this.

Everything here wraps the study's own code - the same model (src.ema_model,
src.risk_model), the same Saltelli experiments (src.run_experiments.perform),
the same Sobol analysis (src.sobol_indices) - so a result from the notebook is a
result of the study's model at a smaller sample size, not a re-implementation.

    import sys; sys.path.append("..")            # from book/
    from src import workbench as wb
    wb.use_book_data()                            # inputs from book/data
    runs = wb.run_many("GRC", ["power", "rail"], {"earthquake": "earthquake_pga0p9to1p1"}, n=512)
    wb.plot_ead_ranges(runs); wb.plot_sobol_heatmap(runs)

Kept free of the CLI figure modules at import time: they switch matplotlib to
the non-interactive Agg backend, which would stop figures showing inline.
"""
from __future__ import annotations

import importlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ema_workbench import load_results, save_results
from ema_workbench.em_framework.salib_samplers import get_SALib_problem

from .aggregate_results import FACTOR_DESCRIPTIONS, readable_factor
from .archive_exclusions import usable
from .curves import ASSET_CONFIGS
from .ema_model import SCENARIO_HAZARD, build_model, scenario_applies
from .paths import (PROJECT_ROOT, country_results_dir, load_config, result_stem,
                    set_asset_override, set_country_override, set_scenario_override)
from .run_experiments import perform
from .sobol_design import runs_per_base, second_order_enabled, sobol_layout
from .sobol_indices import compute_indices, extract_ab

BOOK_CONFIG = PROJECT_ROOT / "book" / "config.book.yml"
OUTCOME = "total_EAD_MEUR"
SEED = 42
HAZARD_ORDER = ["river", "coastal", "earthquake", "windstorm"]
HAZARD_NAMES = {"river": "River flood", "coastal": "Coastal flood",
                "earthquake": "Earthquake", "windstorm": "Windstorm"}

# Short names for the scalar factors; curve factors are named by
# aggregate_results.readable_factor, the same labels the study workbook uses.
FACTOR_LABELS = {
    "cost_level": "Repair cost level",
    "aggregation": "Aggregation over a feature",
    "protection_scale": "Protection standard (x)",
    "protection_abs_rp": "Protection standard (yr)",
    "depth_scale": "Flood depth (x)",
    "depth_offset": "Flood depth offset (m)",
    "warming": "Global warming level",
    "slr": "Sea-level-rise state",
    "pga_scale": "Ground shaking, PGA (x)",
    "gust_scale": "Gust speed (x)",
}
# Short, reader-facing meanings for the book's factor table; the study's longer
# FACTOR_DESCRIPTIONS cover anything not listed here.
CURVE_TEXT = "One of the curves in this group, chosen per run."
FACTOR_TEXT = dict(FACTOR_DESCRIPTIONS) | {
    "cost_level": "Unit repair cost, from the minimum (-1) through the mean (0) to the maximum (+1) "
                  "estimate.",
    "aggregation": "per_cell applies the damage curve to each hazard-map cell and sums; mean_depth "
                   "applies it once, to the mean intensity over the feature.",
    "protection_scale": "Multiplier on the recorded flood protection standard (FLOPROS for river, "
                        "COASTPROS-EU for coastal floods).",
    "protection_abs_rp": "A uniform flood protection standard, in years, in place of the recorded one.",
    "depth_scale": "Multiplier on flood water depth.",
    "depth_offset": "Metres added to flood water depth.",
    "warming": "Shifts the return periods of river floods to those expected at this level of warming.",
    "slr": "Sea level: the CoCliCo coastal flood maps for today, and for 2030, 2050 and 2100 under "
           "SSP1-2.6, SSP2-4.5 and SSP5-8.5.",
    "pga_scale": "Multiplier on peak ground acceleration.",
    "gust_scale": "Multiplier on 3-second gust speed.",
}

# Chart ink and surface (dataviz reference palette, light mode).
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
HEAT_BLUES = ["#eff3ff", "#bdd7e7", "#6baed6", "#3182bd", "#08519c"]
HEAT_BOUNDS = [0, 0.05, 0.1, 0.2, 0.4, 1.0001]   # one class per colour above
SERIES = {"ST": "#2a78d6", "S1": "#eb6834"}   # categorical slots 1 and 2

# Figures are drawn at the width of the book's text column, so that text in
# them prints at about the size of the text around them (12 pt at 100 dpi is
# about 16 px).
FIG_W = 8.0
FS = 12


# ---------------------------------------------------------------------------
# Setup and data
# ---------------------------------------------------------------------------


def use_book_data(config: Path | str = BOOK_CONFIG) -> dict:
    """Point the model at the notebook's inputs (book/data) and return the config.

    The setting is an environment variable, so worker processes inherit it.
    """
    os.environ["MIRACA_CONFIG"] = str(Path(config).resolve())
    return load_config()


def versions() -> pd.Series:
    """The package versions this run used."""
    from importlib.metadata import version
    pkgs = ["ema_workbench", "SALib", "numpy", "pandas", "scipy", "matplotlib", "pyarrow"]
    return pd.Series({p: version(p) for p in pkgs}, name="version")


def _set_scope(country: str, asset: str, scenario: str | None = None) -> dict:
    set_country_override(country)
    set_asset_override(asset)
    set_scenario_override(scenario)
    return load_config()


def available(country: str) -> pd.DataFrame:
    """Which asset types have model inputs for `country`, and how many features
    are exposed to each hazard (any return period)."""
    idir = load_config()["intermediate_dir"]
    rows = []
    for asset in ASSET_CONFIGS:
        meta = idir / f"{country}_{asset}_meta.json"
        if not meta.exists():
            continue
        m = json.loads(meta.read_text(encoding="utf-8"))
        row = {"asset": asset, "features": m.get("n_segments")}
        for hz in HAZARD_ORDER:
            h = (m.get("hazards") or {}).get(hz)
            row[f"exposed: {HAZARD_NAMES[hz]}"] = h.get("n_segments_exposed") if h else None
        rows.append(row)
    return pd.DataFrame(rows).set_index("asset") if rows else pd.DataFrame()


def factor_label(asset: str, factor: str) -> str:
    if factor.startswith("curve_"):
        return readable_factor(asset, factor)
    return FACTOR_LABELS.get(factor, factor)


def scenario_factors(asset: str, scenario: str, country: str = "GRC") -> pd.DataFrame:
    """The uncertainty factors of one model, with their ranges and meaning."""
    cfg = _set_scope(country, asset, scenario)
    model = build_model(cfg)
    rows = []
    for u in model.uncertainties:
        cats = getattr(u, "categories", None)
        if cats is not None:
            values = [str(getattr(c, "value", c)) for c in cats]
            if u.name == "warming":   # "current", "1.5C", ... as written in the text
                values = ["today" if v == "current" else f"+{v.rstrip('C')} °C" for v in values]
            rng = ", ".join(values) if len(values) <= 6 else f"{len(values)} options"
            kind, n_options = "choice", len(values)
        else:
            rng = f"{u.lower_bound:.3g} to {u.upper_bound:.3g}"
            kind, n_options = "range", None
        text = FACTOR_TEXT.get(u.name, CURVE_TEXT if u.name.startswith("curve_") else "")
        rows.append({"factor": factor_label(asset, u.name), "code": u.name, "kind": kind,
                     "values": rng, "n_options": n_options, "meaning": text})
    return pd.DataFrame(rows)


# Factors that play the same role in different hazard models, shown as one row.
# Flood depth, PGA and gust speed never share a model, nor do warming and sea
# level, so one row per family is exact for them. Curve groups do share a model.
INTENSITY = {"depth_scale", "pga_scale", "gust_scale"}
FAMILY_LABELS = {
    "curve": "Damage curve choice",
    "intensity": "Hazard intensity (x)",
    "protection": "Flood protection",
    "climate": "Climate change",
}
FAMILY_TEXT = {
    "curve": "One factor per group of objects that share a set of damage curves (e.g. towers, "
             "substations); each run picks one curve per group.",
    "intensity": "Multiplier on the hazard map: flood depth, peak ground acceleration or 3-second "
                 "gust speed.",
}


def factor_family(code: str, coarse: bool = False) -> str:
    """The row a factor is shown in. `coarse` also merges protection and climate
    factors, for the Sobol heatmap."""
    if code.startswith("curve_"):
        return "curve"
    if code in INTENSITY or (coarse and code == "depth_offset"):
        return "intensity"
    if coarse and code in ("protection_scale", "protection_abs_rp"):
        return "protection"
    if coarse and code in ("warming", "slr"):
        return "climate"
    return code


def factor_table(asset: str, scenarios: dict[str, str], country: str = "GRC") -> pd.DataFrame:
    """The factors of an asset's models in one table. Each hazard column gives
    how many of that model's factors the row stands for; the last row adds them
    up to k, the model's number of factors.

    Curve groups share one row, as do the hazard-intensity multipliers (flood
    depth, PGA, gust speed) when they span the same range. `scenarios` maps
    hazard -> scenario, as passed to run_many.
    """
    rows: dict[tuple[str, str], dict] = {}
    hazards = [HAZARD_NAMES[h] for h in scenarios]
    n_curves: list[int] = []
    for h_idx, (hazard, scenario) in enumerate(scenarios.items()):
        for pos, r in scenario_factors(asset, scenario, country).iterrows():
            fam = factor_family(r["code"])
            if fam == "curve":
                n_curves.append(int(r["n_options"]))
            key = (fam, "" if fam == "curve" else r["values"])
            row = rows.setdefault(key, {
                "factor": FAMILY_LABELS.get(fam, r["factor"]), "values": r["values"],
                "meaning": FAMILY_TEXT.get(fam, r["meaning"]),
                "_n": 0, "_h": h_idx, "_pos": pos})
            row[HAZARD_NAMES[hazard]] = row.get(HAZARD_NAMES[hazard], 0) + 1
    if ("curve", "") in rows:
        rows[("curve", "")]["values"] = f"{min(n_curves)} to {max(n_curves)} curves per group"
    df = pd.DataFrame(list(rows.values()))
    df = df.reindex(columns=[*df.columns, *[h for h in hazards if h not in df.columns]])
    df["_n"] = df[hazards].notna().sum(axis=1)
    df = df.sort_values(["_n", "_h", "_pos"], ascending=[False, True, True])
    total = {"factor": "All factors (k)", "values": "", "meaning": "",
             **{h: df[h].sum() for h in hazards}}
    df = pd.concat([df, pd.DataFrame([total])], ignore_index=True)
    for h in hazards:
        df[h] = [f"{v:.0f}" if pd.notna(v) and v else "" for v in df[h]]
    return df[["factor", "values", *hazards, "meaning"]].fillna("")


# ---------------------------------------------------------------------------
# Running the model
# ---------------------------------------------------------------------------


@dataclass
class Run:
    country: str
    asset: str
    scenario: str
    n: int
    path: Path
    experiments: pd.DataFrame
    outcomes: dict
    problem: dict
    second_order: bool
    seconds: float | None = None
    reused: bool = False
    indices: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def hazard(self) -> str:
        return SCENARIO_HAZARD[self.scenario]

    @property
    def zero_variance(self) -> bool:
        return bool(np.var(np.asarray(self.outcomes[OUTCOME], dtype=float)) < 1e-30)


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def _runtime_file(archive: Path) -> Path:
    """Sidecar next to an experiment archive, recording how long the run took."""
    return archive.with_name(archive.name.removesuffix(".tar.gz") + "_runtime.json")


def _runtime(archive: Path) -> dict:
    f = _runtime_file(archive)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def run_sobol(country: str, asset: str, scenario: str, n: int = 1024, workers: int | None = None,
              reuse: bool = True) -> Run:
    """One Saltelli experiment set (base sample size n) and its Sobol indices.

    The archive goes to the results folder of the active config, named like the
    study's own (experiments_<country>_<asset>_<scenario>_sobol_n<n>_<time>.tar.gz).
    With reuse=True an existing archive at the same n is loaded instead of rerun.
    """
    cfg = _set_scope(country, asset, scenario)
    model = build_model(cfg)
    problem = get_SALib_problem(model.uncertainties)
    k = problem["num_vars"]
    rdir = country_results_dir(cfg)
    stem = f"experiments_{result_stem(cfg)}_sobol_n{n}"
    old = sorted(usable(rdir.glob(f"{stem}_*.tar.gz")), key=lambda p: p.stat().st_mtime)
    if reuse and old:
        path, reused = old[-1], True
        seconds = _runtime(path).get("seconds")
        experiments, outcomes = load_results(str(path))
    else:
        second_order = second_order_enabled(cfg)
        workers = workers or default_workers()
        t0 = time.perf_counter()
        experiments, outcomes = perform(model, "sobol", n, workers, second_order, progress_bar=False)
        seconds = time.perf_counter() - t0
        path = rdir / f"{stem}_{datetime.now():%Y%m%d_%H%M%S}.tar.gz"
        save_results((experiments, outcomes), str(path))
        _runtime_file(path).write_text(json.dumps({"seconds": round(seconds, 1), "workers": workers}),
                                       encoding="utf-8")
        reused = False
    _, second_order = sobol_layout(len(experiments), k, n)
    run = Run(country, asset, scenario, n, path, experiments, outcomes, problem, second_order,
              seconds, reused)
    table, _ = compute_indices(problem, outcomes, [OUTCOME], second_order, seed=SEED, verbose=False)
    run.indices = table.assign(label=[factor_label(asset, f) for f in table["factor"]])
    return run


def run_many(country: str, assets: list[str], scenarios: dict[str, str], n: int = 1024,
             workers: int | None = None, reuse: bool = True) -> dict[tuple[str, str], Run]:
    """run_sobol for every (asset, scenario); scenarios maps hazard -> scenario.

    Combinations a hazard does not apply to (e.g. coastal for a landlocked
    country) are skipped with a note.
    """
    runs = {}
    for asset in assets:
        for hazard, scenario in scenarios.items():
            if not scenario_applies(scenario, asset, country):
                print(f"{asset:11s} {hazard:10s} skipped: does not apply")
                continue
            cfg = _set_scope(country, asset, scenario)
            k = len(build_model(cfg).uncertainties)
            print(f"{asset:11s} {hazard:10s} k={k}, {n * runs_per_base(k, second_order_enabled(cfg)):,} "
                  "model runs ... ", end="", flush=True)
            r = run_sobol(country, asset, scenario, n, workers, reuse)
            if r.seconds is None:
                print("loaded from an earlier run")
            else:
                print(f"{r.seconds / 60:.1f} min" + (" (reloaded)" if r.reused else ""))
            runs[(asset, hazard)] = r
    return runs


# ---------------------------------------------------------------------------
# Results as tables
# ---------------------------------------------------------------------------


def ead_sample(run: Run) -> np.ndarray:
    """Expected annual damage (M EUR/yr) over the independent A and B rows of the
    Saltelli design: 2n draws from the joint uncertainty distribution. The other
    rows re-use A and B with one factor swapped, so they are not independent."""
    return extract_ab(np.asarray(run.outcomes[OUTCOME], dtype=float), run.n)


def summary_table(runs: dict) -> pd.DataFrame:
    rows = []
    for (asset, hazard), r in runs.items():
        v = ead_sample(r)
        p = np.percentile(v, [5, 25, 50, 75, 95])
        rows.append({"asset": asset, "hazard": HAZARD_NAMES[hazard], "p5": p[0], "p25": p[1],
                     "median": p[2], "p75": p[3], "p95": p[4], "mean": v.mean(),
                     "runs with no damage": (v <= 0).mean(),
                     "(p95 - p5) / mean": (p[4] - p[0]) / v.mean() if v.mean() > 0 else np.nan})
    return pd.DataFrame(rows).set_index(["asset", "hazard"])


def significant(v: float, digits: int = 2, smallest: float = 0.001) -> str:
    """A number rounded to `digits` significant digits, for tables: 3,100,
    27, 0.35, 0.026; below `smallest` it reads "<0.001"."""
    if pd.isna(v):
        return "-"
    if v == 0:
        return "0"
    if abs(v) < smallest:
        return f"<{smallest:g}"
    r = float(f"{v:.{digits}g}")
    decimals = max(0, digits - 1 - int(np.floor(np.log10(abs(r)))))
    return f"{r:,.{decimals}f}"


def indices_table(runs: dict) -> pd.DataFrame:
    """S1/ST (+95% CI half-width) for every factor of every run, total EAD."""
    frames = []
    for (asset, hazard), r in runs.items():
        frames.append(r.indices.assign(asset=asset, hazard=hazard, zero_variance=r.zero_variance))
    cols = ["asset", "hazard", "label", "factor", "S1", "S1_conf", "ST", "ST_conf", "zero_variance"]
    return pd.concat(frames, ignore_index=True)[cols]


def precision_table(runs: dict, limit: float = 0.10) -> pd.DataFrame:
    """Widest ST confidence half-width per run, against the study's criterion
    (every factor below 0.10, convergence/ in the repo)."""
    rows = []
    for (asset, hazard), r in runs.items():
        if r.zero_variance:
            rows.append({"asset": asset, "hazard": HAZARD_NAMES[hazard], "widest ST CI half-width": np.nan,
                         "converged": "no damage, no indices"})
            continue
        w = float(r.indices["ST_conf"].max())
        rows.append({"asset": asset, "hazard": HAZARD_NAMES[hazard], "widest ST CI half-width": w,
                     "converged": "yes" if w < limit else f"no: above {limit:.2f}, raise N"})
    return pd.DataFrame(rows).set_index(["asset", "hazard"])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _import_keeping_backend(name: str):
    """Import a CLI module that sets the Agg backend, then restore the notebook's."""
    backend = matplotlib.get_backend()
    mod = importlib.import_module(name, __package__)
    if matplotlib.get_backend() != backend:
        plt.switch_backend(backend)
    return mod


def hazard_colors() -> dict[str, str]:
    colors = _import_keeping_backend(".ead_ranges").HAZARD_COLORS
    return {"river": colors["flood"], "coastal": colors["coastal"],
            "earthquake": colors["earthquake"], "windstorm": colors["windstorm"]}


def scenario_title(scenario: str) -> str:
    return _import_keeping_backend(".plot_pyramid").scenario_label(scenario)


def _finish(fig):
    """Lay out and close the figure, then return it.

    A closed figure is still shown by IPython when it is a cell's last
    expression (once), whatever the backend - importing the CLI figure
    modules (Agg) would otherwise stop inline figures from appearing."""
    fig.tight_layout()
    plt.close(fig)
    return fig


def _style(ax) -> None:
    ax.grid(False)   # plot_pyramid's house style turns the grid on for both axes
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=INK_2, labelsize=FS)


def plot_ead_ranges(runs: dict, floor: float = 1e-4):
    """One panel per asset, stacked on a shared log axis: the spread of
    expected annual damage per hazard.

    Whiskers: 5th to 95th percentile; box: 25th to 75th; vertical line:
    median; diamond: mean. Draws of zero (no damage in that run) sit at `floor`.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    assets = list(dict.fromkeys(a for a, _ in runs))
    hazards = [h for h in HAZARD_ORDER if any(h == hz for _, hz in runs)]
    y = {h: len(hazards) - 1 - i for i, h in enumerate(hazards)}
    half = 0.28   # half the box height
    fig, axes = plt.subplots(len(assets), 1, figsize=(FIG_W, 0.5 * len(hazards) * len(assets) + 1.4),
                             sharex=True, squeeze=False, facecolor=SURFACE)
    for ax, asset in zip(axes[:, 0], assets):
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for hz in hazards:
            r = runs.get((asset, hz))
            if r is None:
                ax.text(floor, y[hz], "  not run", va="center", color=MUTED, fontsize=FS)
                continue
            raw = ead_sample(r)
            v = np.maximum(raw, floor)
            p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
            if p95 <= floor:
                ax.text(floor, y[hz], "  no damage in any run", va="center", color=MUTED, fontsize=FS)
                continue
            yy = y[hz]
            ax.hlines([yy, yy], [p5, p75], [p25, p95], color=INK_2, linewidth=1.3, zorder=2)
            ax.vlines([p5, p95], yy - half / 2, yy + half / 2, color=INK_2, linewidth=1.3, zorder=2)
            ax.add_patch(Rectangle((p25, yy - half), p75 - p25, 2 * half, facecolor="white",
                                   edgecolor=INK, linewidth=1.3, zorder=3))
            ax.vlines(p50, yy - half, yy + half, color=INK, linewidth=2.4, zorder=4)
            ax.plot(max(raw.mean(), floor), yy, "D", ms=7, mfc=INK, mec="white", mew=0.8, zorder=5)
        ax.set_xscale("log")
        ax.set_ylim(-0.6, len(hazards) - 0.4)
        ax.set_title(asset.capitalize(), color=INK, fontsize=FS, loc="left", fontweight="bold")
        ax.set_yticks(list(y.values()), [HAZARD_NAMES[h] for h in y])
        ax.tick_params(axis="y", length=0)
    axes[-1, 0].set_xlabel("Expected annual damage (million EUR per year)", color=INK_2, fontsize=FS)
    handles = [Line2D([], [], color=INK_2, linewidth=1.3, label="5th to 95th percentile"),
               Patch(facecolor="white", edgecolor=INK, linewidth=1.3, label="25th to 75th percentile"),
               Line2D([], [], color=INK, marker="|", linestyle="none", ms=14, mew=2.4, label="Median"),
               Line2D([], [], color=INK, marker="D", linestyle="none", ms=7, mec="white", label="Mean")]
    fig.tight_layout()
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               frameon=False, fontsize=FS, labelcolor=INK_2)
    plt.close(fig)
    return fig


HEATMAP_ROWS = {   # family -> row label, top to bottom
    "intensity": "Hazard intensity",
    "protection": "Flood protection",
    "climate": "Climate change",
    "curve": "Damage curve",       # the most influential curve group, see family_indices
    "cost_level": "Repair cost level",
    "aggregation": "Aggregation",
}


def family_indices(runs: dict, index: str = "ST") -> pd.DataFrame:
    """One Sobol index per factor family (rows of HEATMAP_ROWS), asset and hazard.

    Every family but the curves holds at most one factor of a given model, so
    its value is that factor's index. For the curves it is the largest index of
    any one curve group: a lower bound for the curves as a whole, whose joint
    index this design cannot estimate (it would need the groups resampled
    together)."""
    tab = indices_table(runs)
    tab = tab[~tab["zero_variance"]]
    tab = tab.assign(family=[factor_family(f, coarse=True) for f in tab["factor"]])
    return (tab.groupby(["asset", "hazard", "family"])[index].max().clip(0, 1)
               .unstack("hazard"))


def plot_sobol_heatmap(runs: dict, index: str = "ST", show_from: float = 0.05):
    """Total-effect (ST) or first-order (S1) Sobol index per factor family (see
    family_indices), one panel per asset, hazards as columns. Values of
    `show_from` and above are printed, smaller ones only coloured; a dash means
    the family is not part of that hazard's model."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    fam = family_indices(runs, index)
    assets = list(dict.fromkeys(a for a, _ in runs))
    hazards = [h for h in HAZARD_ORDER if any(h == hz for _, hz in runs)]
    rows = [f for f in HEATMAP_ROWS if f in set(fam.index.get_level_values("family"))]
    rows += sorted(set(fam.index.get_level_values("family")) - set(rows))
    cmap = ListedColormap(HEAT_BLUES)
    norm = BoundaryNorm(HEAT_BOUNDS, cmap.N)
    fig, axes = plt.subplots(1, len(assets), figsize=(FIG_W, 0.34 * len(rows) + 1.9),
                             sharey=True, squeeze=False, facecolor=SURFACE)
    for ax, asset in zip(axes[0], assets):
        mat = np.full((len(rows), len(hazards)), np.nan)
        sub = fam.loc[asset] if asset in fam.index.get_level_values("asset") else pd.DataFrame()
        for i, f in enumerate(rows):
            for j, hz in enumerate(hazards):
                if f in sub.index and hz in sub.columns:
                    mat[i, j] = sub.at[f, hz]
        ax.grid(False)
        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(rows)):
            for j, hz in enumerate(hazards):
                r = runs.get((asset, hz))
                if r is None:
                    txt, col = ("not run" if i == 0 else ""), MUTED
                elif r.zero_variance:
                    txt, col = ("no damage" if i == 0 else ""), MUTED
                elif np.isnan(mat[i, j]):
                    txt, col = "–", MUTED
                elif mat[i, j] >= show_from:
                    txt, col = f"{mat[i, j]:.2f}", ("white" if mat[i, j] >= 0.2 else INK)
                else:
                    txt, col = "", INK
                ax.text(j, i, txt, ha="center", va="center", fontsize=FS - 1, color=col)
        ax.xaxis.tick_top()
        ax.set_xticks(range(len(hazards)), [HAZARD_NAMES[h] for h in hazards],
                      fontsize=FS - 1, color=INK_2, rotation=45, ha="left", rotation_mode="anchor")
        ax.set_yticks(range(len(rows)), [HEATMAP_ROWS.get(f, f) for f in rows], fontsize=FS, color=INK_2)
        ax.set_title(asset.capitalize(), color=INK, fontsize=FS, fontweight="bold", pad=78)
        ax.set_xticks(np.arange(-0.5, len(hazards)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
        ax.grid(which="minor", color=INK, linewidth=0.8)
        ax.tick_params(which="both", length=0)
        for side in ax.spines.values():
            side.set_color(INK)
            side.set_linewidth(0.8)
    fig.tight_layout()
    name = {"ST": "Total-effect index ST", "S1": "First-order index S1"}.get(index, index)
    cax = fig.add_axes([0.3, -0.1, 0.4, 0.05])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=HEAT_BOUNDS[:-1] + [1.0])
    cb.ax.set_xticklabels([f"{b:g}" for b in HEAT_BOUNDS[:-1]] + ["1"], fontsize=FS - 1, color=INK_2)
    cb.ax.tick_params(length=0)
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.8)
    cb.ax.set_xlabel(name,
                     fontsize=FS - 1, color=INK_2)
    plt.close(fig)
    return fig


def plot_sobol_bars(run: Run, top: int | None = None):
    """S1 and ST with their 95% confidence intervals for one run."""
    df = run.indices.sort_values("ST")
    if top:
        df = df.tail(top)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(FIG_W, 0.5 * len(df) + 1.4), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for off, idx in ((0.19, "ST"), (-0.19, "S1")):
        ax.barh(y + off, df[idx], height=0.34, color=SERIES[idx], xerr=df[f"{idx}_conf"],
                error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 2},
                label={"ST": "ST, total effect", "S1": "S1, first order"}[idx])
    ax.set_yticks(y, df["label"], fontsize=FS)
    ax.set_xlim(left=min(0.0, float(df[["S1", "ST"]].min().min()) - 0.02))
    ax.set_xlabel("Sobol index (share of the variance of total EAD)", color=INK_2, fontsize=FS)
    ax.set_title(f"{run.asset.capitalize()}, {scenario_title(run.scenario)} (N = {run.n})", loc="left",
                 color=INK, fontsize=FS, fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=FS)
    return _finish(fig)
