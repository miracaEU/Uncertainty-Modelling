"""EMA Workbench model definition: scenario-aware, works for any asset type.

Every scenario computes exactly ONE hazard (hazards are never combined - they
are studied independently so their uncertainty structures don't mix).
The fifteen scenarios:

  River flood (six - three protection treatments x two depth treatments):
    flood_baseline        Protection = JRC design standard x protection_scale
                          (multiplier in [0, 2]). Depth error additive:
                          depth_offset in [-0.5, +0.5] m.
    flood_baseline_ds     Same protection, but depth error MULTIPLICATIVE:
                          depth_scale in [0.9, 1.1] (i.e. +/-10%) instead of the
                          additive offset. ("ds" = depth-scale.)
    flood_absprot         Protection sampled as an ABSOLUTE return period
                          (protection_abs_rp in [5, 200] years) applied uniformly
                          to every feature, replacing protection_scale entirely.
                          Unlike the multiplier, this actually varies protection
                          for features the JRC map marks as unprotected (baseline
                          RP=0). Additive depth error.
    flood_absprot_ds      Same absolute protection, multiplicative depth error.
    flood_noprot          Protection held fixed at the JRC map (protection_scale=1.0,
                          not sampled), isolating the other flood factors.
                          Additive depth error.
    flood_noprot_ds       Same fixed protection, multiplicative depth error.

  Coastal flood (six - the river-flood set mirrored for the coastal hazard):
    coastal_baseline / _ds, coastal_absprot / _ds, coastal_noprot / _ds
                          Same three protection treatments x two depth
                          treatments as the river flood scenarios, reusing the
                          identical flood depth-damage curves, but for the
                          coastal hazard and against the COASTPROS coastal
                          protection standard. No 'warming' factor (coastal
                          sea-level rise is a separate mechanism, not modelled
                          here). Only defined for coastal (non-landlocked)
                          countries - skipped for e.g. LUX.

  Earthquake (one):
    earthquake            Earthquake only (eq curve group(s), cost_level,
                          pga_scale, aggregation). No protection standard.

  Windstorm (two - two protection treatments):
    windstorm             Windstorm only (wind curve group(s), cost_level,
                          gust_scale, aggregation). Fixed RP50 design standard
                          (WIND_DESIGN_RP, not sampled).
    windstorm_absprot     Same as windstorm, but the design standard is sampled
                          as an ABSOLUTE return period (protection_abs_rp in
                          [25, 200] years) applied uniformly to every feature,
                          replacing the fixed RP50 - isolating the sensitivity
                          to the assumed wind design standard.
    windstorm_unprotected Same as windstorm, but with no design standard at all
                          (protection 0): every wind map counts, from the
                          shortest return period on. Added November 2026.
                          All three only defined for assets that support
                          windstorm (not roads/ports).

Each scenario maps to exactly one hazard (SCENARIO_HAZARD); a scenario only
applies to an asset when that hazard applies to the asset
(src/curves.py::applicable_hazards) - so the study orchestrator skips e.g.
windstorm for roads automatically.

Every uncertainty factor is declared as either an ema_workbench Parameter
(sampled) or a Constant (held fixed but still passed to the model function -
this is what lets "flood_noprot" call compute_risk with protection_scale=1.0
without exposing it as a samplable uncertainty).

Curve-choice factors are named "curve_<group>" where <group> is one of the
asset's automatically-derived curve group names (src/curves.py). A group with
only one available curve becomes a Constant (there is nothing to vary);
groups with >1 curve become a CategoricalParameter.
"""

import os
from importlib.metadata import version

from scipy import stats
from ema_workbench import CategoricalParameter, Constant, Model, RealParameter, ScalarOutcome

from .curves import AssetConfig, applicable_hazards, get_asset_config
from .risk_model import WARMING_LEVELS, ModelData, compute_risk, is_slr, load_model_data  # noqa: F401
from .paths import load_config

_EMA_MAJOR = int(version("ema_workbench").split(".")[0])


def _model_name(cfg: dict, scenario: str) -> str:
    """'<country>_<asset>_<scenario>'. ema_workbench 2.x (the MIRACA book
    environment) only accepts alphanumeric model names, so there the
    underscores are dropped; 3.x keeps the name the study's archives carry."""
    name = f"{cfg['country']}_{cfg['asset_type']}_{scenario}"
    return name if _EMA_MAJOR >= 3 else "".join(ch for ch in name if ch.isalnum())

# Ordered so each hazard's protection treatments and their depth-scale twins
# sit together. Coastal mirrors the river flood scenarios (same treatments,
# same curves) but for the coastal hazard.
SCENARIOS = [
    "flood_baseline", "flood_baseline_ds",
    "flood_absprot", "flood_absprot_ds",
    "flood_noprot", "flood_noprot_ds",
    "coastal_baseline", "coastal_baseline_ds",
    "coastal_absprot", "coastal_absprot_ds",
    "coastal_noprot", "coastal_noprot_ds",
    "earthquake",
    "windstorm", "windstorm_absprot", "windstorm_unprotected",
]

# The subset the study orchestrator runs by default. All 15 scenarios above
# remain available via `run_study.py --scenarios ...`; this just narrows the
# no-argument run. For both flood types we keep the absolute-protection and
# no-protection multiplicative-depth (_ds) variants, plus earthquake and the
# two windstorm scenarios.
DEFAULT_SCENARIOS = [
    "flood_absprot_ds",
    "flood_noprot_ds",
    "coastal_absprot_ds",
    "coastal_noprot_ds",
    "earthquake_pga0p9to1p1",
    "windstorm",
    "windstorm_absprot",
]

# The default earthquake scenario is the narrower PGA range, earthquake_pga0p9to1p1
# (x0.9-1.1, the +/-10% that depth_scale and gust_scale use), decided 2026-11-20 for
# comparability across hazards. The base "earthquake" keeps x0.8-1.2 (its archives
# carry that name) and is run as a sensitivity alongside it.
#
# What the report shows. Coastal flood is reported ONLY with sea-level rise
# (decided November 2026): river flood samples `warming`, so a present-day-only
# coastal result beside it would compare a warmed river world with an unwarmed
# coast. The SLR factor's 2010_None state is the present day, so nothing is lost.
# The pan-European figures (eu_totals, cascade, plot_pyramid, plot_maps,
# plot_heatmap, plot_drivers) take this list as their default and drop any other
# coastal scenario unless asked for it explicitly.
REPORT_SCENARIOS = [
    "flood_absprot_ds",
    "flood_noprot_ds",
    "coastal_absprot_ds_slr",
    "coastal_noprot_ds_slr",
    "earthquake_pga0p9to1p1",
    "windstorm",
    "windstorm_absprot",
]


def is_reported(scenario: str) -> bool:
    """False for a present-day coastal scenario, which the report does not show."""
    return SCENARIO_HAZARD.get(scenario) != "coastal" or is_slr(scenario)


# Which single hazard each scenario computes. Used to decide applicability
# (a scenario applies to an asset/country iff its hazard does) and to pick the
# include_* flag in build_model.
SCENARIO_HAZARD = {
    "flood_baseline": "river", "flood_baseline_ds": "river",
    "flood_absprot": "river", "flood_absprot_ds": "river",
    "flood_noprot": "river", "flood_noprot_ds": "river",
    "coastal_baseline": "coastal", "coastal_baseline_ds": "coastal",
    "coastal_absprot": "coastal", "coastal_absprot_ds": "coastal",
    "coastal_noprot": "coastal", "coastal_noprot_ds": "coastal",
    "earthquake": "earthquake",
    "windstorm": "windstorm", "windstorm_absprot": "windstorm", "windstorm_unprotected": "windstorm",
}

# The protection treatment (scale/abs/fixed) and depth-error treatment
# (offset = additive, scale = multiplicative "_ds" twin) for each flood-type
# scenario. Coastal entries carry no 'warming' factor (see _build_flood_model).
_FLOOD_SCENARIOS = {
    "flood_baseline": ("scale", "offset"),
    "flood_baseline_ds": ("scale", "scale"),
    "flood_absprot": ("abs", "offset"),
    "flood_absprot_ds": ("abs", "scale"),
    "flood_noprot": ("fixed", "offset"),
    "flood_noprot_ds": ("fixed", "scale"),
}
_COASTAL_SCENARIOS = {
    "coastal_baseline": ("scale", "offset"),
    "coastal_baseline_ds": ("scale", "scale"),
    "coastal_absprot": ("abs", "offset"),
    "coastal_absprot_ds": ("abs", "scale"),
    "coastal_noprot": ("fixed", "offset"),
    "coastal_noprot_ds": ("fixed", "scale"),
}

# ---------------------------------------------------------------------------
# Alternative protection ranges
# ---------------------------------------------------------------------------
# The bracket a protection factor is sampled from is an assumption, not data:
# RP 5-200 and a 0-2 multiplier were both chosen, not derived. Testing another
# bracket therefore has to be possible WITHOUT redefining what the existing
# scenarios mean, or an old Sobol index and a new one stop being comparable.
#
# So each bracket is its own scenario, named "<base>_<suffix>". The suffix then
# travels through result_stem() into every output filename, workbook row, cascade
# folder and figure label for free, and no existing result is overwritten.
# Variants stay out of DEFAULT_SCENARIOS, so an ordinary run never picks them up.
#
#   scale - multiplier on the recorded JRC/COASTPROS standard per feature
#           (1.0 = exactly the recorded value), so the standard is perturbed
#           rather than replaced.
#   abs   - one return period replacing the standard outright, everywhere.
#
#   sc0p5to2p0 replaces sc0p5to1p5 (November 2026): half to double the recorded
#   standard, sampled LOG-uniformly, so halving and doubling are equally likely
#   and the median multiplier is 1, i.e. the recorded standard itself. Uniform
#   on [0.5, 2] would put the median at 1.25 and two draws in three above the
#   recorded value. sc0p5to1p5 stays registered (uniform, as it was run) so its
#   archives keep their name and label; it is no longer submitted.
#
#   sc0p75to1p33 (November 2026): the recorded standard is off, but only a bit.
#   0.75 and 1.33 (exactly 4/3) are reciprocals, so sampled log-uniformly an increase is as
#   likely as a decrease of the same factor and the median multiplier is 1. It
#   is the narrow companion to sc0p5to2p0.
PROTECTION_RANGES = {
    "scale": {"": (0.0, 2.0), "sc0p5to1p5": (0.5, 1.5), "sc0p5to2p0": (0.5, 2.0),
              "sc0p75to1p33": (0.75, 4.0 / 3.0)},
    "abs": {"": (5.0, 200.0), "rp10to100": (10.0, 100.0), "rp25to200": (25.0, 200.0)},
}
# rp25to200 (November 2026) keeps the default's upper bound and raises only the
# floor, so against RP 5-200 it isolates what a 25-year minimum standard removes.
# It replaces rp10to100 as the submitted absolute-range test; rp10to100 stays
# registered for its existing archives.
# Brackets sampled log-uniformly. The factor keeps its name and still holds the
# multiplier itself: ema_workbench maps each (0, 1) draw through the parameter's
# dist.ppf, for the Sobol and LHS samplers alike, so experiments.csv and every
# downstream reader see a protection_scale within the bracket as before.
LOG_UNIFORM_BRACKETS = {"sc0p5to2p0", "sc0p75to1p33"}

# Which base scenarios get range twins, and which factor each varies. Only the
# _ds (multiplicative depth error) forms, since those are the study defaults.
# The coastal SLR scenarios get twins too, named <base>_slr_<suffix>: the range
# suffix has to come last for _bracket(), so SLR is detected with is_slr(), not
# by the name's ending.
_RANGE_BASES = {
    "flood_baseline_ds": "scale",
    "coastal_baseline_ds": "scale",
    "flood_absprot_ds": "abs",
    "coastal_absprot_ds": "abs",
    "coastal_baseline_ds_slr": "scale",
    "coastal_absprot_ds_slr": "abs",
}

# Hazard-intensity brackets, on the same "<base>_<suffix>" scheme. The +/-20% on
# PGA is the widest intensity band in the model (see the note above the depth
# block in _build_water_model), so it is the one worth testing narrower:
#   pga - multiplier on the PGA map; x0.9-1.1 matches depth_scale and gust_scale.
INTENSITY_RANGES = {
    "pga": {"": (0.8, 1.2), "pga0p9to1p1": (0.9, 1.1)},
}
_INTENSITY_RANGE_BASES = {
    "earthquake": "pga",
}


# Sea-level-rise scenarios. Coastal flood is the only hazard whose climate
# response is data-side rather than analytical: each (time, SSP) state is a
# different set of CoCLiCo rasters, so it cannot be applied by shifting return
# periods the way the river `warming` factor is. These scenarios therefore pair
# an existing coastal treatment with an `slr` factor selecting among the states
# Stage 1 extracted.
#
# They are separate scenarios rather than an extra factor on the existing
# coastal ones, so present-day results stay valid and comparable.
#
#   _absprot_ds_slr  protection sampled as well - does sea-level rise matter
#                    more than the protection standard?
#   _noprot_ds_slr   protection held at the recorded COASTPROS value - does it
#                    matter more than the curves and the cost table?
#   _baseline_ds_slr recorded value times a multiplier; registered as the base of
#                    the x0.5-2.0 range twin, not run with the 0-2 default.
SLR_SUFFIX = "slr"
SLR_BASES = ["coastal_absprot_ds", "coastal_noprot_ds", "coastal_baseline_ds"]


def _register_slr_variants() -> None:
    for base in SLR_BASES:
        name = f"{base}_{SLR_SUFFIX}"
        if name in SCENARIO_HAZARD:
            continue
        SCENARIOS.append(name)
        SCENARIO_HAZARD[name] = SCENARIO_HAZARD[base]
        _COASTAL_SCENARIOS[name] = _COASTAL_SCENARIOS[base]


def _register_range_variants() -> None:
    """Add one scenario per (base, non-default bracket) at import time.

    Registering rather than hardcoding keeps SCENARIOS, SCENARIO_HAZARD and the
    treatment maps in step automatically, so a new bracket is one dict entry and
    every consumer that validates against SCENARIOS accepts it immediately.
    """
    for base, kind in _RANGE_BASES.items():
        hazard = SCENARIO_HAZARD[base]
        treatments = _FLOOD_SCENARIOS if hazard == "river" else _COASTAL_SCENARIOS
        for suffix in PROTECTION_RANGES[kind]:
            name = f"{base}_{suffix}"
            if not suffix or name in SCENARIO_HAZARD:
                continue
            SCENARIOS.append(name)
            SCENARIO_HAZARD[name] = hazard
            treatments[name] = treatments[base]
    # Intensity brackets have no treatment map to extend: build_model dispatches
    # them on their hazard.
    for base, kind in _INTENSITY_RANGE_BASES.items():
        for suffix in INTENSITY_RANGES[kind]:
            name = f"{base}_{suffix}"
            if not suffix or name in SCENARIO_HAZARD:
                continue
            SCENARIOS.append(name)
            SCENARIO_HAZARD[name] = SCENARIO_HAZARD[base]


# SLR first: the SLR scenarios are themselves range bases.
_register_slr_variants()
_register_range_variants()


def protection_range(scenario: str, kind: str) -> tuple[float, float]:
    """(lo, hi) for this scenario's protection factor.

    A scenario whose name ends in a registered suffix takes that bracket;
    everything else takes the study default.
    """
    return _bracket(scenario, PROTECTION_RANGES[kind])


def protection_log_uniform(scenario: str) -> bool:
    """True if this scenario's protection bracket is sampled log-uniformly."""
    return any(scenario.endswith(f"_{s}") for s in LOG_UNIFORM_BRACKETS)


def intensity_range(scenario: str, kind: str) -> tuple[float, float]:
    """(lo, hi) for this scenario's hazard-intensity factor; as protection_range."""
    return _bracket(scenario, INTENSITY_RANGES[kind])


def _bracket(scenario: str, ranges: dict[str, tuple[float, float]]) -> tuple[float, float]:
    for suffix, bounds in ranges.items():
        if suffix and scenario.endswith(f"_{suffix}"):
            return bounds
    return ranges[""]


CURVE_PREFIX = "curve_"

_DATA_CACHE: dict[tuple, ModelData] = {}
# Everything load_config() takes from the environment that can change which
# data a worker needs. Keying on these, not on the parsed config, means the
# config file is read once per worker instead of once per experiment.
_DATA_ENV = ("MIRACA_CONFIG", "MIRACA_COUNTRY", "MIRACA_ASSET")


def scenario_applies(scenario: str, asset: str, country: str | None = None) -> bool:
    """True iff `scenario`'s hazard applies to this asset (and country).

    country matters only for coastal scenarios (skipped for landlocked
    countries); pass it so those are filtered correctly.
    """
    return SCENARIO_HAZARD[scenario] in applicable_hazards(asset, country)


def applicable_scenarios(asset: str, country: str | None = None) -> list[str]:
    return [s for s in SCENARIOS if scenario_applies(s, asset, country)]


def _get_data() -> ModelData:
    """Per-process cache: each MultiprocessingEvaluator worker loads once.

    Reads (country, asset) from config/env vars rather than a captured
    argument on purpose: the model function below must be a plain
    module-level function (not a closure) so MultiprocessingEvaluator can
    pickle it for spawned worker processes on Windows - closures over local
    variables are not picklable. Workers inherit the parent's environment at
    spawn time, so the MIRACA_COUNTRY/MIRACA_ASSET overrides set by the CLI
    scripts before evaluation starts are still visible here.

    The cache is keyed on those environment variables, so the config file is
    only opened on a cache miss. Re-reading it on every experiment put one
    network-storage open per model run on the cluster: cheap combinations
    spent nearly all their time waiting on it, and a stuck open
    (nfs_set_open_stateid_lock) hung a whole job, because ema_workbench
    collects results in submission order.
    """
    key = tuple(os.environ.get(v) for v in _DATA_ENV)
    if key not in _DATA_CACHE:
        _DATA_CACHE[key] = load_model_data(load_config())
    return _DATA_CACHE[key]


def flood_risk_model(**kwargs) -> dict:
    """The EMA Workbench model function - identical across every scenario/asset.

    Accepts **kwargs so it can serve any (asset-specific, dynamically named)
    set of curve_<group> parameters and Constants without per-asset
    branching - they're split out here by the 'curve_' prefix and forwarded
    to compute_risk() as curve_choices.
    """
    data = _get_data()
    curve_choices = {
        k[len(CURVE_PREFIX):]: v for k, v in kwargs.items() if k.startswith(CURVE_PREFIX)
    }
    scalar_kwargs = {k: v for k, v in kwargs.items() if not k.startswith(CURVE_PREFIX)}
    return compute_risk(data, curve_choices=curve_choices, **scalar_kwargs)


def _add_curve_params(
    uncertainties: list, constants: list, groups: dict[str, list[str]]
) -> None:
    for name in sorted(groups):
        curves = groups[name]
        pname = f"{CURVE_PREFIX}{name}"
        if len(curves) > 1:
            uncertainties.append(CategoricalParameter(pname, curves))
        else:
            constants.append(Constant(pname, curves[0]))


def _class_outcomes(asset_cfg: AssetConfig) -> list[str]:
    return [f"EAD_{c}_MEUR" for c in asset_cfg.report_classes]


def _build_water_model(cfg: dict, asset_cfg: AssetConfig, scenario: str, hazard: str) -> Model:
    """Build a river- or coastal-flood scenario model (they share everything
    but the hazard flag, the outcome names, and - for coastal - dropping the
    river-only 'warming' climate factor)."""
    treatments = _FLOOD_SCENARIOS if hazard == "river" else _COASTAL_SCENARIOS
    prot_kind, depth_kind = treatments[scenario]
    uncertainties: list = []
    constants: list = []

    _add_curve_params(uncertainties, constants, asset_cfg.flood_groups)
    uncertainties += [
        RealParameter("cost_level", -1.0, 1.0),
        CategoricalParameter("aggregation", ["per_cell", "mean_depth"]),
    ]
    if hazard == "river":
        # Climate-driven RP shift is river-basin-anchor based; coastal
        # sea-level rise is a separate (SSP-horizon) mechanism not modelled here.
        uncertainties.append(CategoricalParameter("warming", list(WARMING_LEVELS.keys())))

    # protection treatment (against the JRC standards for river, COASTPROS for coastal -
    # same parameter names, the baseline differs inside compute_risk)
    if prot_kind == "scale":
        lo, hi = protection_range(scenario, "scale")
        if protection_log_uniform(scenario):
            uncertainties.append(RealParameter.from_dist("protection_scale", stats.loguniform(lo, hi)))
        else:
            uncertainties.append(RealParameter("protection_scale", lo, hi))
    elif prot_kind == "abs":
        uncertainties.append(RealParameter("protection_abs_rp", *protection_range(scenario, "abs")))
    elif prot_kind == "fixed":
        constants.append(Constant("protection_scale", 1.0))

    # Sea-level-rise state, coastal only and only for the _slr scenarios. The
    # levels come from the config so the factor can never offer a state Stage 1
    # did not extract; a scenario asking for it with none configured is an error
    # rather than a silently single-valued factor.
    if hazard == "coastal" and is_slr(scenario):
        states = list((cfg["hazards"].get("coastal") or {}).get("slr_states") or {})
        if len(states) < 2:
            raise ValueError(
                f"{scenario} needs at least two coastal slr_states in the config; "
                f"found {states}"
            )
        uncertainties.append(CategoricalParameter("slr", states))

    # Hazard-map intensity bias: +/-10% on flood depth and gust speed, +/-20% on PGA.
    # The wider seismic band is deliberate. Damaging ground motion recurs on
    # centennial-to-millennial timescales in most of Europe, so a PGA map at a given
    # return period is extrapolated well beyond the instrumental record, and the
    # ground-motion models it rests on carry large epistemic spread before local site
    # effects - which pan-European maps proxy only crudely - are added. Flood depth
    # and gust speed at a comparable return period are constrained by far longer and
    # denser observational series.
    #
    # Recorded retrospectively: the ranges predate this note. pga_scale was set in
    # the first version of the model, when flood depth error was expressed additively
    # as depth_offset (+/-0.5 m) and so had no percentage to be compared against;
    # depth_scale and gust_scale were added later at +/-10%. Note that +/-10% is
    # NARROWER than the additive form it mirrors - +/-0.5 m on a typical 1.5 m
    # inundation is about +/-33% - so the flood figure is not an independent estimate
    # of depth-map error.
    #
    # The asymmetry is not cosmetic: pga_scale is the top driver in 12% of earthquake
    # combinations, while neither depth factor leads anywhere. Widening or narrowing
    # it would move real results, so it should be changed only with a reason.
    #
    # Since 2026-11-20 the default earthquake scenario is earthquake_pga0p9to1p1, at
    # the same +/-10% as depth and gust, so the hazards compare on equal terms; the
    # +/-20% above stays as the base "earthquake", reported as a sensitivity.

    # depth-error treatment: additive offset OR multiplicative scale
    if depth_kind == "offset":
        uncertainties.append(RealParameter("depth_offset", -0.5, 0.5))
    else:
        uncertainties.append(RealParameter("depth_scale", 0.9, 1.1))

    constants += [
        Constant("include_river", hazard == "river"),
        Constant("include_earthquake", False),
        Constant("include_windstorm", False),
        Constant("include_coastal", hazard == "coastal"),
    ]
    hz = "river" if hazard == "river" else "coastal"
    outcomes = (
        ["total_EAD_MEUR", f"EAD_{hz}_MEUR", f"damage_RP100_{hz}_MEUR", f"exposed_qty_RP100_{hz}"]
        + _class_outcomes(asset_cfg)
    )
    model = Model(_model_name(cfg, scenario), function=flood_risk_model)
    model.uncertainties = uncertainties
    model.constants = constants
    model.outcomes = [ScalarOutcome(name) for name in outcomes]
    return model


def _build_earthquake_model(cfg: dict, asset_cfg: AssetConfig, scenario: str) -> Model:
    uncertainties: list = []
    constants: list = []
    _add_curve_params(uncertainties, constants, asset_cfg.eq_groups)
    uncertainties += [
        RealParameter("cost_level", -1.0, 1.0),
        # +/-20%, wider than the +/-10% used for depth and gust; see the
        # hazard-map intensity note above _build_water_model's depth block.
        # earthquake_pga0p9to1p1, the default scenario, narrows it to +/-10%
        # (INTENSITY_RANGES).
        RealParameter("pga_scale", *intensity_range(scenario, "pga")),
        CategoricalParameter("aggregation", ["per_cell", "mean_depth"]),
    ]
    constants += [
        Constant("include_river", False),
        Constant("include_earthquake", True),
        Constant("include_windstorm", False),
        Constant("include_coastal", False),
    ]
    outcomes = ["total_EAD_MEUR", "EAD_earthquake_MEUR"] + _class_outcomes(asset_cfg)
    model = Model(_model_name(cfg, scenario), function=flood_risk_model)
    model.uncertainties = uncertainties
    model.constants = constants
    model.outcomes = [ScalarOutcome(name) for name in outcomes]
    return model


def _build_windstorm_model(cfg: dict, asset_cfg: AssetConfig, scenario: str) -> Model:
    if not asset_cfg.supports_windstorm:
        raise ValueError(
            f"Asset '{cfg['asset_type']}' does not support windstorm "
            f"(no non-degenerate wind curve group); scenario '{scenario}' is not applicable."
        )
    uncertainties: list = []
    constants: list = []
    _add_curve_params(uncertainties, constants, asset_cfg.wind_groups)
    uncertainties += [
        RealParameter("cost_level", -1.0, 1.0),
        # +/-10%, matching depth_scale rather than pga_scale. Note this is a
        # narrower band on a STEEPER response: wind fragility rises much faster
        # in intensity than a depth-damage curve, so equal input ranges across
        # hazards do not give equal influence.
        RealParameter("gust_scale", 0.9, 1.1),
        CategoricalParameter("aggregation", ["per_cell", "mean_depth"]),
    ]
    # 'windstorm' holds the design standard fixed at RP50 (WIND_DESIGN_RP inside
    # compute_risk); 'windstorm_absprot' samples it as an absolute return period
    # applied uniformly to every feature (analogous to flood/coastal absprot);
    # 'windstorm_unprotected' fixes it at 0, so no wind map is cut off.
    if scenario == "windstorm_absprot":
        uncertainties.append(RealParameter("protection_abs_rp", 25.0, 200.0))
    elif scenario == "windstorm_unprotected":
        constants.append(Constant("protection_abs_rp", 0.0))
    constants += [
        Constant("include_river", False),
        Constant("include_earthquake", False),
        Constant("include_windstorm", True),
        Constant("include_coastal", False),
    ]
    outcomes = (
        ["total_EAD_MEUR", "EAD_windstorm_MEUR", "damage_RP100_windstorm_MEUR",
         "exposed_qty_RP100_windstorm"]
        + _class_outcomes(asset_cfg)
    )
    model = Model(_model_name(cfg, scenario), function=flood_risk_model)
    model.uncertainties = uncertainties
    model.constants = constants
    model.outcomes = [ScalarOutcome(name) for name in outcomes]
    return model


def build_model(cfg: dict | None = None) -> Model:
    if cfg is None:
        cfg = load_config()
    scenario = cfg["scenario"]
    asset_cfg = get_asset_config(cfg["asset_type"])

    if scenario in _FLOOD_SCENARIOS:
        return _build_water_model(cfg, asset_cfg, scenario, hazard="river")
    if scenario in _COASTAL_SCENARIOS:
        return _build_water_model(cfg, asset_cfg, scenario, hazard="coastal")
    if SCENARIO_HAZARD.get(scenario) == "earthquake":
        return _build_earthquake_model(cfg, asset_cfg, scenario)
    if SCENARIO_HAZARD.get(scenario) == "windstorm":
        return _build_windstorm_model(cfg, asset_cfg, scenario)
    raise ValueError(f"Unknown scenario '{scenario}'; choose from {SCENARIOS}")
