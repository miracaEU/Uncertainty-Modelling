"""Stage 1: one-off geospatial preprocessing (expensive, no uncertainty factors).

Extracts everything the fast risk model (Stage 2) needs, so that no GIS
operation has to be repeated during the thousands of EMA Workbench runs, for
any asset type (roads, airports, education, power - anything registered in
src/curves.py's ASSET_CONFIGS) and any of its geometry types (line/polygon/
point features can coexist within one asset, e.g. power has all three):

  1. Per feature, per hazard, per return period: the exact per-raster-cell
     fragments (hazard intensity, exposed quantity). "Quantity" is in the
     physically correct unit for that feature's geometry - metres for lines,
     m^2 for polygons, a count of 1 for points - computed here so Stage 2 can
     multiply directly by a matching EUR/unit cost without knowing about
     geometry at all. This mirrors damagescanner's own per-geometry-type
     damage formula (vector.py::_get_damage_per_object) exactly: coverage is
     already in metres for lines (VectorExposure converts it), a 0-1 fraction
     of one raster cell for polygons (multiplied here by cell_area_m2), and a
     fixed 1 for points.
  2. Per feature: JRC river flood protection standard (Dottori et al., 2023) (design return period) at
     the feature centroid, by the config's river_protection method: the 5 km
     block mean as MIRACA reads it, with 0-blocks filled from the nearest
     protected block within fill_km (src/river_protection.py), or the 500 m
     pixel as before November 2026.
  3. Per feature: HydroBASINS basin id + the basin-level "new return period"
     anchors for RP10/100/500 under 1.5/2.0/3.0/4.0 degC warming
     (river flood only - absolute shifted RPs, as in AssetRisk_PanEU).

Outputs (in intermediate_dir), shared across every modeling scenario for the
same (country, asset) pair - scenarios only vary Stage 2:
  {country}_{asset}_segments.parquet          - one row per feature
  {country}_{asset}_{hazard}_profiles.parquet - one row per (feature, RP, cell)
  {country}_{asset}_meta.json                 - provenance and summary stats

Run:  python -m src.preprocess --country DNK --asset power
      python -m src.preprocess --hazards earthquake   # subset
"""

import argparse
import json
import time
from datetime import datetime, timezone

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from damagescanner.core import VectorExposure

from . import ds_version
from .coastal import extract_coastal_profiles, sample_coastal_protection
from .curves import (
    applicable_hazards,
    country_has_coast,
    get_asset_config,
    is_mapped,
    maxdam_arrays,
    report_class_for,
)
from .paths import base_stem, hazard_stem, load_config, set_asset_override, set_country_override
from .river_protection import FROM_BLOCK, NONE, assign_river_protection

WARMING_CODES = ("15", "20", "30", "40")
ANCHOR_RPS = (10, 100, 500)

# shapely geom_type -> quantity kind: 0 = line (metres), 1 = polygon (m^2), 2 = point (count)
GEOM_KIND = {
    "LineString": 0, "MultiLineString": 0,
    "Polygon": 1, "MultiPolygon": 1,
    "Point": 2,
}


def load_exposure(cfg: dict) -> gpd.GeoDataFrame:
    path = cfg["exposure_dir"] / f"{cfg['country']}_{cfg['asset_type']}_exposure.parquet"
    print(f"Loading exposure: {path}")
    gdf = gpd.read_parquet(path, columns=["osm_id", "object_type", "geometry"])
    gdf = gdf.reset_index(drop=True)
    print(f"  {len(gdf)} features, CRS EPSG:{gdf.crs.to_epsg()}")
    return gdf


def classify_geometry(features: gpd.GeoDataFrame) -> np.ndarray:
    """Per-feature geometry kind: 0=line, 1=polygon, 2=point."""
    geom_types = features.geometry.geom_type
    kind = geom_types.map(GEOM_KIND)
    if kind.isna().any():
        bad = sorted(geom_types[kind.isna()].unique())
        raise ValueError(f"Unsupported geometry type(s) in exposure data: {bad}")
    return kind.to_numpy(np.int8)


def extract_hazard_profiles(
    features: gpd.GeoDataFrame, geom_kind: np.ndarray, hazard_cfg: dict
) -> tuple[pd.DataFrame, dict, float | None]:
    """Overlay every return-period raster of one hazard; return fragment table.

    Returns (profiles, exposed_quantity_per_rp, cell_area_m2). cell_area_m2 is
    None if the hazard/country combination has no polygon features (never
    needed in that case).
    """
    bounds = features.to_crs(4326).total_bounds
    buffer = 0.1
    clip_kw = dict(
        minx=bounds[0] - buffer,
        miny=bounds[1] - buffer,
        maxx=bounds[2] + buffer,
        maxy=bounds[3] + buffer,
    )

    seg_parts, rp_parts, val_parts, qty_parts = [], [], [], []
    exposed_qty_per_rp = {}
    cell_area_m2 = None
    has_polygons = bool((geom_kind == 1).any())

    for rp in hazard_cfg["return_periods"]:
        t0 = time.time()
        path = hazard_cfg["dir"] / hazard_cfg["filename_template"].format(rp=rp)
        hazard = xr.open_dataset(path, engine="rasterio").rio.clip_box(**clip_kw)
        geographic = bool(hazard.rio.crs is not None and hazard.rio.crs.is_geographic)

        exposed, _, _, rp_cell_area_m2 = VectorExposure(
            hazard_file=hazard,
            feature_file=features[["object_type", "geometry"]],
            hazard_value_col="band_data",
            disable_progress=True,
            return_full=False,
        )
        hazard.close()
        # With the polygon fix the coverage of a polygon is already in m2 and the
        # returned cell area is 1; with 1.0.1 it is a fraction of one cell and the
        # cell area is that cell's m2. Either way q = coverage x cell area below, but
        # the value must match the version ds_version detected.
        ds_version.check_cell_area(rp_cell_area_m2, geographic, has_polygons)
        if rp_cell_area_m2 is not None:
            cell_area_m2 = rp_cell_area_m2

        n_frag = 0
        rp_exposed_qty = 0.0
        for seg_idx, values, coverage in zip(
            exposed.index, exposed["values"], exposed["coverage"]
        ):
            v = np.asarray(values, dtype=np.float64)
            c = np.asarray(coverage, dtype=np.float64)
            keep = np.isfinite(v) & (v > 0) & (c > 0)
            if not keep.any():
                continue
            v, c = v[keep], c[keep]
            if geom_kind[seg_idx] == 1:  # polygon: fraction-of-cell (1.0.1) or m^2 (fix) -> m^2
                q = c * cell_area_m2
            else:  # line: already metres: point: already 1
                q = c
            seg_parts.append(np.full(len(v), seg_idx, dtype=np.int32))
            val_parts.append(v.astype(np.float32))
            qty_parts.append(q.astype(np.float32))
            rp_parts.append(np.full(len(v), rp, dtype=np.int32))
            n_frag += len(v)
            rp_exposed_qty += float(q.sum())

        exposed_qty_per_rp[rp] = rp_exposed_qty
        print(
            f"  RP{rp:>5}: {n_frag:>9} exposed cell fragments, "
            f"exposed quantity {rp_exposed_qty:14.1f} "
            f"({time.time() - t0:.1f}s)"
        )

    if seg_parts:
        profiles = pd.DataFrame(
            {
                "seg": np.concatenate(seg_parts),
                "rp": np.concatenate(rp_parts),
                "intensity": np.concatenate(val_parts),
                "quantity": np.concatenate(qty_parts),
            }
        ).sort_values(["seg", "rp"], ignore_index=True)
    else:
        print("  NOTE: zero exposed fragments at every RP for this hazard - "
              "this asset/country combination has no exposure to it.")
        profiles = pd.DataFrame(
            {
                "seg": pd.Series(dtype=np.int32),
                "rp": pd.Series(dtype=np.int32),
                "intensity": pd.Series(dtype=np.float32),
                "quantity": pd.Series(dtype=np.float32),
            }
        )
    return profiles, exposed_qty_per_rp, cell_area_m2


PROTECTION_METHODS = ("block5km_fill", "pixel")


def river_protection_settings(cfg: dict) -> dict:
    """The configured river protection method; 'pixel' when the config predates it."""
    rp = dict(cfg.get("river_protection") or {"method": "pixel"})
    if rp.get("method") not in PROTECTION_METHODS:
        raise SystemExit(f"river_protection.method must be one of {PROTECTION_METHODS}, "
                         f"not {rp.get('method')!r}")
    if rp["method"] == "block5km_fill":
        rp["fill_km"] = float(rp.get("fill_km", 5.0))
    return rp


def river_protection(features: gpd.GeoDataFrame, cfg: dict) -> pd.DataFrame:
    """prot_rp per feature, plus where it came from (prot_source, prot_fill_km)."""
    rp = river_protection_settings(cfg)
    if rp["method"] == "pixel":
        vals = sample_protection_standards(features, cfg)
        return pd.DataFrame({"prot_rp": vals,
                             "prot_source": np.where(vals > 0, FROM_BLOCK, NONE).astype(np.int8),
                             "prot_fill_km": np.full(len(vals), np.nan, np.float32)})
    print(f"Assigning protection standards: 5 km JRC protection blocks, 0-blocks filled within "
          f"{rp['fill_km']:g} km...")
    cent = features.to_crs(3035).geometry.centroid
    a = assign_river_protection(cent.x.to_numpy(), cent.y.to_numpy(),
                                cfg["protection_standard_path"], rp["fill_km"])
    n = len(a)
    print(f"  protection RP: mean {a.prot_rp.mean():.0f} yr, max {a.prot_rp.max():.0f} yr; "
          f"from block {(a.source == 1).mean() * 100:.1f}%, filled {(a.source == 2).mean() * 100:.1f}%, "
          f"unprotected {(a.prot_rp == 0).mean() * 100:.1f}% of {n}")
    return pd.DataFrame({"prot_rp": a.prot_rp.to_numpy(np.float32),
                         "prot_source": a.source.to_numpy(np.int8),
                         "prot_fill_km": a.fill_km.to_numpy(np.float32)})


def sample_protection_standards(features: gpd.GeoDataFrame, cfg: dict) -> np.ndarray:
    """The 500 m JRC protection pixel at each centroid: the 'pixel' method, used until November 2026."""
    print("Sampling protection standards at feature centroids...")
    ds = xr.open_dataset(cfg["protection_standard_path"], engine="rasterio")
    ds = ds.rio.write_crs("EPSG:3035")
    feats_3035 = features.to_crs(3035)
    b = feats_3035.total_bounds
    ds = ds.rio.clip_box(minx=b[0] - 5000, miny=b[1] - 5000, maxx=b[2] + 5000, maxy=b[3] + 5000)

    cent = feats_3035.geometry.centroid
    vals = (
        ds["band_data"]
        .squeeze("band", drop=True)
        .sel(
            x=xr.DataArray(cent.x.to_numpy(), dims="pts"),
            y=xr.DataArray(cent.y.to_numpy(), dims="pts"),
            method="nearest",
        )
        .to_numpy()
    )
    ds.close()
    vals = np.nan_to_num(vals, nan=0.0)
    vals = np.clip(vals, 0.0, None)
    print(
        f"  protection RP: mean {vals.mean():.0f} yr, max {vals.max():.0f} yr, "
        f"{(vals == 0).mean() * 100:.1f}% unprotected"
    )
    return vals.astype(np.float32)


def join_basin_anchors(features: gpd.GeoDataFrame, cfg: dict) -> pd.DataFrame:
    """Spatially join feature centroids to basins; return anchor new-RP columns."""
    print("Joining basin-level climate RP shifts...")
    basins = gpd.read_parquet(cfg["basin_data_path"])
    anchor_cols = [
        f"{a}_rp_change_{w}" for a in ANCHOR_RPS for w in WARMING_CODES
    ]
    basins = basins[["HYBAS_ID", "geometry"] + anchor_cols]

    cent = gpd.GeoDataFrame(
        geometry=features.geometry.to_crs(basins.crs).centroid, index=features.index
    )
    joined = gpd.sjoin(cent, basins, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")].reindex(features.index)

    out = joined[["HYBAS_ID"] + anchor_cols].copy()
    out = out.rename(
        columns={
            f"{a}_rp_change_{w}": f"new_rp{a}_w{w}"
            for a in ANCHOR_RPS
            for w in WARMING_CODES
        }
    )
    n_matched = out["HYBAS_ID"].notna().sum()
    print(f"  {n_matched}/{len(out)} features matched to a basin")
    return out


def drop_unmapped_object_types(
    features: gpd.GeoDataFrame, geom_kind: np.ndarray, cfg: dict
) -> tuple[gpd.GeoDataFrame, np.ndarray]:
    """Drop features whose object_type has no vulnerability curve for this asset.

    Rather than assume a curve for an object_type that isn't in src/curves.py,
    the analysis proceeds with only the mapped types. River + earthquake curves
    are required for every asset (plus windstorm for the wind-bearing assets),
    so a type missing any required group is dropped here, before build_segments
    and hazard extraction, and the feature order is reset so the positional
    ``seg`` index shared by the segments table and every hazard profile stays
    0..n-1 over the kept set. Exits (skipping the combo) if nothing is left.
    """
    asset_cfg = get_asset_config(cfg["asset_type"])
    obj = features["object_type"]
    mapped = is_mapped(asset_cfg, obj)
    if bool(mapped.all()):
        return features, geom_kind

    dropped = obj[~mapped].value_counts().to_dict()
    print(
        f"  NOTE: dropping {int((~mapped).sum())}/{len(features)} feature(s) with "
        f"no vulnerability curve for asset '{cfg['asset_type']}'; unmapped "
        f"object_type(s): {dropped}. Continuing with the mapped types only."
    )
    keep = mapped.to_numpy()
    features = features[keep].reset_index(drop=True)
    geom_kind = geom_kind[keep]
    if len(features) == 0:
        raise SystemExit(
            f"  All {int((~mapped).sum())} features of {cfg['country']}/"
            f"{cfg['asset_type']} are unmapped object type(s) {sorted(dropped)}; "
            f"there is nothing to analyse - skipping this combination."
        )
    return features, geom_kind


def build_segments(features: gpd.GeoDataFrame, geom_kind: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Asset-generic feature attributes (curve groups, costs, protection, basins)."""
    asset_cfg = get_asset_config(cfg["asset_type"])
    object_types = features["object_type"]

    segments = pd.DataFrame(
        {
            "osm_id": features["osm_id"].to_numpy(),
            "object_type": object_types.to_numpy(),
            "geom_kind": geom_kind,
        }
    )
    segments["flood_group"] = object_types.map(asset_cfg.flood_object_group).to_numpy()
    segments["eq_group"] = object_types.map(asset_cfg.eq_object_group).to_numpy()
    segments["report_class"] = report_class_for(asset_cfg, object_types).to_numpy()

    md = maxdam_arrays(asset_cfg, object_types)
    segments["maxdam_min"] = md[:, 0].astype(np.float32)
    segments["maxdam_mean"] = md[:, 1].astype(np.float32)
    segments["maxdam_max"] = md[:, 2].astype(np.float32)

    n_unmapped_flood = segments["flood_group"].isna().sum()
    n_unmapped_eq = segments["eq_group"].isna().sum()
    if n_unmapped_flood or n_unmapped_eq:
        unknown = sorted(
            set(object_types[segments["flood_group"].isna()])
            | set(object_types[segments["eq_group"].isna()])
        )
        raise ValueError(
            f"{n_unmapped_flood} features have no flood curve group, "
            f"{n_unmapped_eq} have no EQ curve group. Unknown object_type(s): "
            f"{unknown}. Add them to FLOOD_CURVES_RAW/EQ_CURVES_RAW in src/curves.py."
        )

    # wind_group is only written for assets that actually support windstorm
    # (airports/education/power); roads have no wind curves at all. Every
    # object type of a windstorm asset must map to a wind group (some map to
    # the zero placeholder group - see WIND_CURVES_RAW).
    if asset_cfg.supports_windstorm:
        segments["wind_group"] = object_types.map(asset_cfg.wind_object_group).to_numpy()
        n_unmapped_wind = segments["wind_group"].isna().sum()
        if n_unmapped_wind:
            unknown = sorted(set(object_types[segments["wind_group"].isna()]))
            raise ValueError(
                f"{n_unmapped_wind} features have no wind curve group. Unknown "
                f"object_type(s): {unknown}. Add them to WIND_CURVES_RAW in src/curves.py."
            )

    prot = river_protection(features, cfg)
    for col in prot.columns:
        segments[col] = prot[col].to_numpy()

    # Coastal design standard (COASTPROS x NUTS2) - only for coastal countries
    # with the coastal hazard configured. No network needed for this part.
    if country_has_coast(cfg["country"]) and "coastal" in cfg["hazards"]:
        segments["coast_prot_rp"] = sample_coastal_protection(features, cfg["hazards"]["coastal"])

    basin_df = join_basin_anchors(features, cfg)
    return pd.concat([segments, basin_df.reset_index(drop=True)], axis=1)


def _extract_slr_states(cfg, ccfg, features, geom_kind, meta) -> None:
    """One coastal profile file per sea-level-rise state, for the *_slr scenarios.

    Each state is a CoCLiCo (time, scenario) pair and produces
    {country}_{asset}_coastal_{label}_profiles.parquet. The plain coastal
    profiles written by the caller are left alone, so scenarios without the slr
    factor keep reading exactly what they read before.

    The state matching the configured time_horizon/climate_scenario is skipped:
    its profiles are the ones just written, and load_model_data falls back to
    them. Re-extracting it would cost a full pass over the catalogue for an
    identical result. An existing file is skipped too, so a run interrupted
    part-way resumes instead of starting over - this step is network-bound and
    the slowest country-asset combination takes about an hour per state.
    """
    states = ccfg.get("slr_states") or {}
    if not states:
        return
    base = (str(ccfg.get("time_horizon")), str(ccfg.get("climate_scenario")))
    for label, spec in states.items():
        pair = (str(spec["time_horizon"]), str(spec["climate_scenario"]))
        out = cfg["intermediate_dir"] / f"{hazard_stem(cfg, 'coastal')}_{label}_profiles.parquet"
        if pair == base:
            print(f"  [slr] {label}: same as the configured baseline - reusing its profiles")
            continue
        if out.exists():
            print(f"  [slr] {label}: already extracted - skipping")
            continue
        print(f"  [slr] {label}: streaming {pair[1]} / {pair[0]} ...")
        state_cfg = {**ccfg, "time_horizon": pair[0], "climate_scenario": pair[1]}
        profiles, exposed_per_rp, cell_area_m2 = extract_coastal_profiles(
            features, geom_kind, state_cfg
        )
        profiles.to_parquet(out, index=False)
        print(f"  [slr] {label}: saved {out.name}")
        meta.setdefault("coastal_slr", {})[label] = {
            "time_horizon": pair[0],
            "climate_scenario": pair[1],
            "n_profile_rows": int(len(profiles)),
            "n_segments_exposed": int(profiles["seg"].nunique()),
            "exposed_quantity_per_rp": exposed_per_rp,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hazards", nargs="+", default=None,
        help="subset of configured hazards to (re)process (default: all)",
    )
    parser.add_argument("--country", default=None, help="ISO3 override of config country")
    parser.add_argument("--asset", default=None, help="asset type override (roads/airports/education/power)")
    parser.add_argument(
        "--slr-only", action="store_true",
        help="extract only the coastal sea-level-rise states. The river, "
             "earthquake, windstorm and baseline coastal profiles already on "
             "disk are left untouched, so this adds the states to an existing "
             "Stage 1 instead of recomputing it.",
    )
    parser.add_argument(
        "--segments-only", action="store_true",
        help="rebuild {country}_{asset}_segments.parquet and stop, without "
             "touching any hazard profile. The protection standards live in "
             "that one table, so a change to the JRC/COASTPROS standards needs nothing "
             "re-extracted - and re-extracting coastal would re-stream the "
             "whole CoCLiCo catalogue for an identical result.",
    )
    args = parser.parse_args()

    set_country_override(args.country)
    set_asset_override(args.asset)
    cfg = load_config()

    # Only extract hazards that are both configured (have data paths) AND
    # apply to this asset/country (windstorm is skipped for roads, coastal for
    # landlocked countries). An explicit --hazards subset is still intersected
    # with applicability.
    applicable = applicable_hazards(cfg["asset_type"], cfg["country"])
    default_hazards = [h for h in cfg["hazards"] if h in applicable]
    if args.slr_only:
        # Nothing else to do: the other hazards are untouched by the states.
        args.hazards = ["coastal"]
    hazards = args.hazards or default_hazards
    unknown = set(hazards) - set(cfg["hazards"])
    if unknown:
        raise SystemExit(f"Unknown hazards {unknown}; configured: {list(cfg['hazards'])}")
    skipped = [h for h in hazards if h not in applicable]
    if skipped:
        print(f"  NOTE: {skipped} not applicable to asset '{cfg['asset_type']}' - skipping.")
        hazards = [h for h in hazards if h in applicable]

    print(f"Country: {cfg['country']}  Asset: {cfg['asset_type']}")
    # Refuse before anything is written: each asset type runs on one DamageScanner
    # (src/ds_version.py). Rebuilding segments alone never calls it.
    ds_info = None if args.segments_only else ds_version.check(cfg["asset_type"], "Stage 1")
    t_start = time.time()

    features = load_exposure(cfg)
    geom_kind = classify_geometry(features)
    features, geom_kind = drop_unmapped_object_types(features, geom_kind, cfg)
    kind_counts = pd.Series(geom_kind).map({0: "line", 1: "polygon", 2: "point"}).value_counts()
    print(f"  geometry mix: {kind_counts.to_dict()}")

    segments = build_segments(features, geom_kind, cfg)
    seg_path = cfg["intermediate_dir"] / f"{base_stem(cfg)}_segments.parquet"
    segments.to_parquet(seg_path, index=False)
    print(f"Saved {seg_path}")

    meta_path = cfg["intermediate_dir"] / f"{base_stem(cfg)}_meta.json"
    meta = {}
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    meta.update(
        {
            "created": datetime.now(timezone.utc).isoformat(),
            "country": cfg["country"],
            "asset_type": cfg["asset_type"],
            "n_segments": int(len(segments)),
            "geometry_mix": kind_counts.to_dict(),
            # Absent in segments built before November 2026, which all used 'pixel'.
            "river_protection": river_protection_settings(cfg),
        }
    )

    if args.segments_only:
        # The protection standards are columns of the segments table, so a
        # change to the JRC/COASTPROS standards is fully applied by the write above.
        meta["segments_only_rebuild"] = meta["created"]
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(
            f"\n--segments-only: rebuilt {seg_path.name} "
            f"({len(segments)} rows); hazard profiles left untouched."
        )
        return

    # Which DamageScanner the hazards extracted by THIS run used. Per hazard below
    # too, because a later --hazards or --slr-only run redoes only some of them.
    meta["damagescanner_last_run"] = ds_info | {"hazards": hazards, "at": meta["created"]}
    for hazard in hazards:
        print(f"\nExtracting {hazard} profiles (the expensive step)...")
        if hazard == "coastal":
            # Coastal maps are streamed from the remote CoCLiCo STAC catalogue
            # rather than read from local rasters (needs pystac-client + network).
            ccfg = cfg["hazards"]["coastal"]
            _extract_slr_states(cfg, ccfg, features, geom_kind, meta)
            if args.slr_only:
                # The baseline profiles are already on disk and are what every
                # non-SLR scenario reads. Re-extracting them would cost another
                # full pass over the catalogue to produce an identical file.
                continue
            profiles, exposed_per_rp, cell_area_m2 = extract_coastal_profiles(
                features, geom_kind, ccfg
            )
        else:
            profiles, exposed_per_rp, cell_area_m2 = extract_hazard_profiles(
                features, geom_kind, cfg["hazards"][hazard]
            )
        prof_path = cfg["intermediate_dir"] / f"{hazard_stem(cfg, hazard)}_profiles.parquet"
        profiles.to_parquet(prof_path, index=False)
        print(f"Saved {prof_path}")
        meta.setdefault("hazards", {})[hazard] = {
            "return_periods": cfg["hazards"][hazard]["return_periods"],
            "n_profile_rows": int(len(profiles)),
            "n_segments_exposed": int(profiles["seg"].nunique()),
            "cell_area_m2": cell_area_m2,
            "exposed_quantity_per_rp": exposed_per_rp,
            "damagescanner": ds_info,
        }

    meta["elapsed_s"] = round(time.time() - t_start, 1)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved {meta_path}\nDone in {meta['elapsed_s']}s")


if __name__ == "__main__":
    main()
