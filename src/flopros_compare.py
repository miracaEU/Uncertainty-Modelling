"""Compare the river protection raster the model uses with the original FLOPROS V1.

The model's river standards (config protection_standard_path,
floodProtection_v2019_paper3.tif) are the JRC protection map (Dottori et al.,
2023), which is often called FLOPROS. This script checks how far it really is
FLOPROS: it rasterizes the FLOPROS V1 shapefile (Scussolini et al., 2016, NHESS
supplement) onto the raster's 500 m grid and compares the two pixel by pixel on
the land of the study countries (country outlines as in src.protection_stats).

FLOPROS has four river layers: design (DL, min-max), policy (PL, min-max),
model (ModL) and merged (MerL: design where there is one, else policy max, else
model). The main comparison is against MerL; a second block compares each layer
on its own. Everything is by area (pixels), not weighted by assets.

  python -m src.flopros_compare --flopros "<...>/nhess-16-1049-2016-supplement.zip"
  python -m src.flopros_compare --flopros <...>/FLOPROS_shp_V1.shp --out results/protection_stats

--flopros takes the supplement zip as downloaded or the extracted .shp. "Same"
means within 2 %; ratios are ours / FLOPROS.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import load_config
from .protection_stats import BORDER_KM, RiverRaster

SHP_IN_ZIP = "Scussolini_etal_Suppl_info/FLOPROS_shp_V1/FLOPROS_shp_V1.shp"
SAME = np.log(1.02)
LAYERS = (("design", "DL_Min_Riv", "DL_Max_Riv"), ("policy", "PL_Min_Riv", "PL_Max_Riv"),
          ("model", "ModL_Riv", "ModL_Riv"))


def read_flopros(path: Path):
    import geopandas as gpd

    src = f"/vsizip/{path.as_posix()}/{SHP_IN_ZIP}" if path.suffix.lower() == ".zip" else str(path)
    g = gpd.read_file(src).to_crs(3035).reset_index(drop=True)
    g["pid"] = np.arange(1, len(g) + 1)
    g["src"] = np.select([g.DL_Max_Riv > 0, g.PL_Max_Riv > 0, g.ModL_Riv > 0],
                         ["design", "policy", "model"], "none")
    return g


def pixel_table(R: RiverRaster, g) -> pd.DataFrame:
    """One row per study-country land pixel: our value, the FLOPROS region and its layers."""
    from rasterio.features import rasterize

    pid = rasterize(((geom, i) for geom, i in zip(g.geometry, g.pid) if geom is not None),
                    out_shape=R.a.shape, transform=R.transform, fill=0, dtype="int32")
    inv = {v: k for k, v in R.ids.items()}
    m = (R.lab > 0) & (R.lab <= len(R.ids))
    px = pd.DataFrame({"country": pd.Series(R.lab[m]).map(inv).values,
                       "ours": np.where(R.valid[m], R.a[m], np.nan).astype(float),
                       "pid": pid[m], "border_km": R.dist[m]})
    cols = ["name", "src", "MerL_Riv"] + [c for _, lo, hi in LAYERS for c in (lo, hi)]
    px = px.join(g.set_index("pid")[list(dict.fromkeys(cols))], on="pid")
    px["flo"] = px.MerL_Riv.where(px.MerL_Riv > 0)
    return px


def agreement(x: pd.DataFrame) -> dict:
    lr = np.abs(np.log(x.ours / x.flo))
    return {"same_%": float(100 * (lr < SAME).mean()),
            "x1.33_%": float(100 * (lr <= np.log(4 / 3) + 1e-9).mean()),
            "x2_%": float(100 * (lr <= np.log(2) + 1e-9).mean()),
            "ratio_p50": float(np.median(x.ours / x.flo))}


def q3(s: pd.Series) -> str:
    return "-".join(f"{v:.0f}" for v in np.quantile(s, (.05, .5, .95)))


def country_table(both: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, x in both.groupby("country"):
        a = px[px.country == c]
        r = x.ours / x.flo
        corr = (np.corrcoef(np.log(x.ours), np.log(x.flo))[0, 1]
                if x.ours.nunique() > 1 and x.flo.nunique() > 1 else np.nan)
        rows.append({"country": c, "land_px": len(a),
                     "ours_%": 100 * a.ours.notna().mean(), "flo_%": 100 * a.flo.notna().mean(),
                     "ours_p5-p50-p95": q3(x.ours), "flo_p5-p50-p95": q3(x.flo),
                     "flo_src": "/".join(f"{k[0]}{100 * v:.0f}"
                                         for k, v in x.src.value_counts(normalize=True).items()),
                     **agreement(x), "ratio_p5": r.quantile(.05), "ratio_p95": r.quantile(.95),
                     "corr_log": corr})
    return pd.DataFrame(rows).set_index("country")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--flopros", type=Path, required=True,
                    help="FLOPROS V1: the NHESS supplement .zip or FLOPROS_shp_V1.shp")
    ap.add_argument("--countries", nargs="+", help="ISO3 codes (default: every country with Stage 1 data)")
    ap.add_argument("--border-km", type=float, default=BORDER_KM,
                    help=f"the interior summary drops pixels this close to foreign land (default {BORDER_KM:g})")
    ap.add_argument("--min-region-px", type=int, default=20,
                    help="FLOPROS regions with fewer overlapping pixels are left out of the region table")
    ap.add_argument("--out", type=Path, help="also write the tables as CSV into this folder")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 500)

    cfg = load_config()
    countries = args.countries or sorted({p.name[:3] for p in
                                          Path(cfg["intermediate_dir"]).glob("*_segments.parquet")})
    countries = [c.upper() for c in countries]
    print(f"ours   : {cfg['protection_standard_path']}")
    print(f"FLOPROS: {args.flopros}")
    t0 = time.time()
    R = RiverRaster(cfg, countries)
    g = read_flopros(args.flopros)
    px = pixel_table(R, g)
    print(f"raster, outlines and {len(g)} FLOPROS regions in {time.time() - t0:.0f} s")
    both = px.dropna(subset=["ours", "flo"])
    tables = {}

    t = country_table(both, px)
    tables["flopros_vs_ours_by_country"] = t
    print("\n=== Per country, land pixels where both have a standard (ratio = ours / FLOPROS merged) ===")
    print("ours_% / flo_% = share of land with a standard; flo_src = FLOPROS layer behind the merged "
          "value (d design, p policy, m model)")
    print(t.round(2).to_string())

    lr = np.log(both.ours / both.flo)
    print(f"\nAll study countries, {len(both):,} pixels:",
          {k: round(v, 2) for k, v in agreement(both).items()},
          f"corr_log {np.corrcoef(np.log(both.ours), np.log(both.flo))[0, 1]:.2f}")
    inner = both[both.border_km > args.border_km]
    print(f"  only pixels more than {args.border_km:g} km from foreign land ({len(inner):,}):",
          {k: round(v, 2) for k, v in agreement(inner).items()})
    for s, x in both.groupby("src"):
        a = agreement(x)
        print(f"  merged value from FLOPROS {s:6s}: {100 * len(x) / len(both):5.1f}% of pixels, "
              f"same {a['same_%']:5.1f}%, within x1.33 {a['x1.33_%']:5.1f}%, "
              f"within x2 {a['x2_%']:5.1f}%, ratio p50 {a['ratio_p50']:.2f}")
    print(f"  ours higher than FLOPROS by more than 2 %: {100 * (lr > SAME).mean():.1f}% of pixels; "
          f"lower: {100 * (lr < -SAME).mean():.1f}%")

    print("\n=== Against each FLOPROS layer on its own (pixels where that layer has a value) ===")
    for name, lo, hi in LAYERS:
        x = both[both[hi] > 0]
        what = "value" if lo == hi else "max"
        same = np.abs(np.log(x.ours / x[hi])) < SAME
        inside = (x.ours >= x[lo].where(x[lo] > 0, x[hi]) / 1.02) & (x.ours <= x[hi] * 1.02)
        print(f"  {name:6s}: {len(x):10,d} px in {x.country.nunique():2d} countries; ours equals its {what} "
              f"in {100 * same.mean():5.1f}%, lies inside its min-max in {100 * inside.mean():5.1f}%, "
              f"ours/{what} p50 {np.median(x.ours / x[hi]):.2f}")
        print("          same % per country:",
              " ".join(f"{c}:{100 * v:.0f}" for c, v in same.groupby(x.country).mean().items()))

    pp = both.groupby("pid").agg(country=("country", "first"), region=("name", "first"),
                                 src=("src", "first"), flo=("flo", "first"), n=("ours", "size"),
                                 n_vals=("ours", "nunique"),
                                 mode_share=("ours", lambda s: s.value_counts(normalize=True).iloc[0]),
                                 ours_p50=("ours", "median"), ours_min=("ours", "min"),
                                 ours_max=("ours", "max"))
    pp = pp[pp.n >= args.min_region_px]
    pp["ratio_p50"] = pp.ours_p50 / pp.flo
    tables["flopros_vs_ours_by_region"] = pp
    print(f"\n=== Inside each FLOPROS region ({len(pp)} regions with >= {args.min_region_px} px) ===")
    print(f"  ours is a single value in {100 * (pp.n_vals == 1).mean():.0f}% of regions; its most common "
          f"value covers >= 90% of the region in {100 * (pp.mode_share >= .9).mean():.0f}%")
    print("  median distinct values of ours per FLOPROS region:",
          " ".join(f"{c}:{v:.0f}" for c, v in pp.groupby("country").n_vals.median().items()))

    o, f = px.ours.notna(), px.flo.notna()
    cov = pd.DataFrame({"ours_only_%": o & ~f, "flopros_only_%": ~o & f, "neither_%": ~o & ~f,
                        "no_flopros_region_%": px.pid == 0}).groupby(px.country).mean() * 100
    tables["flopros_vs_ours_coverage"] = cov
    print("\n=== Coverage: share of each country's land ===")
    print(cov.round(1).to_string())

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_csv(args.out / f"{name}.csv")
        print(f"\n{len(tables)} CSV files written to {args.out}")


if __name__ == "__main__":
    main()
