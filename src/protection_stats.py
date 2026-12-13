"""Recorded flood protection standards: how they differ between and within countries.

Prints the statistics that matter for choosing the protection treatment of the
paper's main scenario. Four sections:

  1  River, JRC raster (Dottori et al., 2023; source data, by area). The single-band 500 m raster
     the model reads (config protection_standard_path), cut by country
     outlines (NUTS 2024, UK from NUTS 2016, Andorra from Natural Earth).
     No-data pixels carry no standard.
       1a all pixels of each country
       1b only pixels more than --border-km from foreign land that carries a
          standard, to see whether a country's extremes are really its own or
          neighbouring values spilling over the border
  2  Coastal, COASTPROS-EU table (source data, by NUTS2 region). Its layers:
     GEOSPATIAL (flag only, no usable return period), POLICY (recorded in
     legislation, often a range such as "50-200") and MODELLED (Tiggeloven et
     al. 2020, one number). The model uses MODELLED; where it is missing, a
     recorded policy override, then the country mean (src/coastal.py). The
     region table compares the layers wherever both exist.
  3  The values the model actually applies (Stage 1 segments, prot_rp and
     coast_prot_rp), for the features exposed to the hazard (intensity > 0 at
     some return period), unweighted and weighted by exposed value
     (maxdam_mean x largest exposed quantity).
     For river, also the raw 500 m pixel under each exposed feature's centroid,
     before the 5 km coarsening and gap fill the model applies (3r). The 5 km
     block mean of a feature near a border mixes in the neighbour's pixels,
     and the fill can reach a further 5 km, so 3r also splits the features
     by distance to foreign land. Centroids come from the exposure files and
     are cached in results/protection_stats/river_centroids (first run: a
     few minutes; later runs: seconds).
  4  Summary against the protection brackets of the scenarios
     (src/ema_model.PROTECTION_RANGES): how wide is the spread between
     countries, within countries and between layers, compared with
     x0.75-1.33, x0.5-2 and RP 25-200.

Windstorm has no protection data: the design standard is an assumption
(fixed RP 50; windstorm_absprot samples RP 25-200).

    python -m src.protection_stats                          # all four sections
    python -m src.protection_stats --skip-assets            # source data only (1-2 min)
    python -m src.protection_stats --no-raw                 # section 3 without the raw pixels
    python -m src.protection_stats --border-km 20           # what counts as near a border
    python -m src.protection_stats --assets power rail      # section 3 for these assets only
    python -m src.protection_stats --by-asset               # section 3 also per asset type
    python -m src.protection_stats --out results/protection_stats   # also write the tables as CSV

Spread factors are p95/p5 of the positive standards (unprotected excluded),
so "x4" means the top 5 % are four times the bottom 5 %.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .coastal import MINIMUM_STANDARD, POLICY_OVERRIDES
from .curves import get_asset_config, is_mapped
from .ema_model import LOG_UNIFORM_BRACKETS, PROTECTION_RANGES
from .paths import PROJECT_ROOT, load_config
from .risk_model import WIND_DESIGN_RP

ISO3_TO_NUTS = {
    "ALB": "AL", "AND": None, "AUT": "AT", "BEL": "BE", "BGR": "BG", "CHE": "CH",
    "CYP": "CY", "CZE": "CZ", "DEU": "DE", "DNK": "DK", "ESP": "ES", "EST": "EE",
    "FIN": "FI", "FRA": "FR", "GBR": "UK", "GRC": "EL", "HRV": "HR", "HUN": "HU",
    "IRL": "IE", "ISL": "IS", "ITA": "IT", "LIE": "LI", "LTU": "LT", "LUX": "LU",
    "LVA": "LV", "MKD": "MK", "MLT": "MT", "NLD": "NL", "NOR": "NO", "POL": "PL",
    "PRT": "PT", "ROU": "RO", "SRB": "RS", "SVK": "SK", "SVN": "SI", "SWE": "SE",
}
NUTS_TO_ISO3 = {v: k for k, v in ISO3_TO_NUTS.items() if v}
# Natural Earth units that NUTS counts as part of a country, so never "foreign".
NE_ALIAS = {"ALD": "FIN", "CYN": "CYP", "CNM": "CYP", "ESB": "CYP"}
NE_BBOX = (-30.0, 25.0, 60.0, 75.0)      # lon/lat window cut before reprojecting

BORDER_KM = 10.0       # 5 km block (up to 7 km to its far corner) plus up to 5 km fill
BORDER_CAP_KM = 60.0   # distances beyond this are not computed (treated as far)
CENTROID_CACHE = PROJECT_ROOT / "results" / "protection_stats" / "river_centroids"

# COASTPROS policy entries that are text, read as (lowest, highest) return period.
# Anything not listed here falls back to the numbers in the text, with a warning.
POLICY_TEXT = {
    "100 (or DL: 1/200 + 0,5 m)": (100.0, 200.0),
    "100 (or DL: protection height = height(1:200,2010) +  SLR(2010-2020, observed) "
    "+ SLR(2020-2030, computed) )": (100.0, 200.0),
    "100-50": (50.0, 100.0),
    "100-500": (100.0, 500.0),
    "1000-3000": (1000.0, 3000.0),
    "10000-30000": (10000.0, 30000.0),
    "20, 100 , 1000": (20.0, 1000.0),
    "20,50,100,200,500 Based on economic value of land cover, or ecological value": (20.0, 500.0),
    "5-10: agricultural area, 20-100: populated areas": (5.0, 100.0),
    "50-200": (50.0, 200.0),
}

Q = (0.05, 0.25, 0.50, 0.75, 0.95)


# ----------------------------------------------------------------------------- helpers
def fmt_factor(x: float) -> str:
    return "-" if not np.isfinite(x) else f"x{x:.2f}" if x < 10 else f"x{x:.0f}"


def wquantile(v: np.ndarray, w: np.ndarray, q: float) -> float:
    """Weighted quantile (step function), NaN when there is no weight."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    if not len(v) or w.sum() <= 0:
        return np.nan
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][min(np.searchsorted(c, q * c[-1]), len(v) - 1)])


def describe(v) -> dict:
    """Quantiles, extremes and p95/p5 spread of the positive values in v."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v) & (v > 0)]
    if not len(v):
        return {"n_pos": 0}
    p = np.quantile(v, Q)
    return {"n_pos": len(v), "min": v.min(), "p5": p[0], "p25": p[1], "p50": p[2],
            "p75": p[3], "p95": p[4], "max": v.max(), "spread": p[4] / p[0]}


def compact(v) -> str:
    """'min | p5-p95 | max' of the positive values, for side-by-side tables."""
    d = describe(v)
    if not d["n_pos"]:
        return "-"
    return f"{d['min']:.0f} | {d['p5']:.0f}-{d['p95']:.0f} | {d['max']:.0f}"


def show(title: str, df: pd.DataFrame, note: str | None = None) -> None:
    print()
    print("=" * len(title))
    print(title)
    print("=" * len(title))
    if note:
        print(note)
    with pd.option_context("display.width", 250, "display.max_columns", 50,
                           "display.max_rows", 500, "display.max_colwidth", 40):
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


def bracket_lines() -> list[str]:
    out = []
    for key, (lo, hi) in PROTECTION_RANGES["scale"].items():
        if lo <= 0:
            continue
        dist = "log-uniform" if key in LOG_UNIFORM_BRACKETS else "uniform"
        out.append(f"  x{lo:g}-{hi:.3g} ({key}, {dist}): every recorded standard moved together, "
                   f"span {fmt_factor(hi / lo)}; unprotected features stay unprotected")
    for key, (lo, hi) in PROTECTION_RANGES["abs"].items():
        out.append(f"  RP {lo:g}-{hi:g} ({key or 'default absprot'}): one standard everywhere, "
                   f"span {fmt_factor(hi / lo)}; replaces the recorded differences")
    return out


# ----------------------------------------------------------------------------- 1 river raster
def country_outlines(cfg: dict, countries: list[str]):
    """Polygons in EPSG:3035: {ISO3: outline} for the study countries, and a list of
    every other country's outline (NUTS where it has one, else Natural Earth)."""
    import geopandas as gpd
    from shapely.geometry import box

    coastal = cfg["hazards"]["coastal"]
    g = gpd.read_parquet(coastal["nuts2_path"])
    g = g[g["LEVL_CODE"] == 0].to_crs(3035)
    nuts = {NUTS_TO_ISO3.get(c, c): geom for c, geom in zip(g["CNTR_CODE"], g.geometry)}
    if "GBR" not in nuts and coastal.get("nuts2_uk_path"):
        uk = gpd.read_file(coastal["nuts2_uk_path"])
        uk = uk[(uk["LEVL_CODE"] == 0) & (uk["CNTR_CODE"] == "UK")].to_crs(3035)
        if len(uk):
            nuts["GBR"] = uk.geometry.iloc[0]
    ne_path = Path(cfg["protection_standard_path"]).parent / "ne_10m_admin_0_countries.shp"
    ne = gpd.read_file(ne_path, bbox=NE_BBOX)
    ne["geometry"] = ne.geometry.intersection(box(*NE_BBOX))
    ne = ne[~ne.geometry.is_empty].to_crs(3035)
    ne["code"] = ne["ADM0_A3"].map(lambda c: NE_ALIAS.get(c, c))
    ne_by = ne.dissolve("code").geometry.to_dict()
    # NUTS uses EL/UK etc.; the 2-letter codes of non-study NUTS countries stay as they are
    nuts_iso = {k for k in nuts if len(k) == 3}
    own = {c: nuts.get(c, ne_by.get(c)) for c in countries}
    own = {c: geom for c, geom in own.items() if geom is not None}
    others = [geom for k, geom in nuts.items() if k not in own]
    # Natural Earth only where NUTS has nothing (Belarus, Russia, Moldova, ...)
    nuts_ne_codes = nuts_iso | {"BIH", "MNE", "TUR", "UKR", "KOS"} & set(ne_by)
    others += [geom for k, geom in ne_by.items() if k not in own and k not in nuts_ne_codes]
    return own, others


class RiverRaster:
    """The JRC river protection raster, a country label per pixel, and each pixel's distance to
    the nearest pixel of foreign land that carries a standard."""

    def __init__(self, cfg: dict, countries: list[str]):
        import rasterio
        from rasterio.features import rasterize

        with rasterio.open(cfg["protection_standard_path"]) as src:
            a = src.read(1)
            nodata, self.transform, self.res = src.nodata, src.transform, src.res[0]
        self.valid = np.isfinite(a) & (a != nodata) & (a > 0)
        self.a = np.where(self.valid, a, 0).astype(np.float32)
        own, others = country_outlines(cfg, countries)
        self.countries = [c for c in countries if c in own]
        self.missing = [c for c in countries if c not in own]
        self.ids = {c: i + 1 for i, c in enumerate(self.countries)}
        n = len(self.ids)
        shapes = [(geom, n + 1 + k) for k, geom in enumerate(others)]
        shapes += [(own[c], self.ids[c]) for c in self.countries]      # drawn last: on top
        self.lab = rasterize(shapes, out_shape=a.shape, transform=self.transform,
                             fill=0, dtype="int32")
        self.dist = self._border_distance()

    def _border_distance(self) -> np.ndarray:
        from scipy.ndimage import distance_transform_edt

        px_km = self.res / 1000.0
        m = int(np.ceil(BORDER_CAP_KM / px_km))
        H, W = self.lab.shape
        out = np.full(self.lab.shape, np.inf, np.float32)
        for c, i in self.ids.items():
            own = self.lab == i
            rows, cols = np.flatnonzero(own.any(axis=1)), np.flatnonzero(own.any(axis=0))
            if not rows.size:
                continue
            r0, r1 = max(rows[0] - m, 0), min(rows[-1] + m + 1, H)
            c0, c1 = max(cols[0] - m, 0), min(cols[-1] + m + 1, W)
            lab = self.lab[r0:r1, c0:c1]
            foreign = self.valid[r0:r1, c0:c1] & (lab > 0) & (lab != i)
            if not foreign.any():
                continue
            d = (distance_transform_edt(~foreign) * px_km).astype(np.float32)
            d[d > BORDER_CAP_KM] = np.inf
            o = own[r0:r1, c0:c1]
            out[r0:r1, c0:c1][o] = d[o]
        return out

    def lookup(self, x: np.ndarray, y: np.ndarray):
        """Raw pixel value (0 = no data) and border distance (km) under each point."""
        t = self.transform
        col = np.floor((x - t.c) / t.a).astype(np.int64)
        row = np.floor((y - t.f) / t.e).astype(np.int64)
        ok = (row >= 0) & (row < self.a.shape[0]) & (col >= 0) & (col < self.a.shape[1])
        pix, dist = np.zeros(len(x)), np.full(len(x), np.inf)
        pix[ok] = self.a[row[ok], col[ok]]
        dist[ok] = self.dist[row[ok], col[ok]]
        return pix, dist

    def tables(self, border_km: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        km2 = (self.res / 1000.0) ** 2
        lab_v, a_v, d_v = self.lab[self.valid], self.a[self.valid], self.dist[self.valid]
        land = np.bincount(self.lab.ravel(), minlength=len(self.ids) + 1)
        all_rows, in_rows = [], []
        for iso in self.countries:
            i = self.ids[iso]
            sel = lab_v == i
            v, d = a_v[sel].astype(float), d_v[sel]
            row = {"country": iso, "land_km2": land[i] * km2,
                   "with_std_%": 100.0 * len(v) / max(land[i], 1)}
            inner = d > border_km
            irow = {"country": iso, "kept_%": 100.0 * inner.mean() if len(v) else np.nan}
            for r, vv in ((row, v), (irow, v[inner])):
                if len(vv):
                    vals, n = np.unique(vv, return_counts=True)
                    r.update({k: x for k, x in describe(vv).items() if k != "n_pos"})
                    r.update({"n_values": len(vals), "mode": vals[n.argmax()],
                              "mode_%": 100.0 * n.max() / len(vv)})
            if inner.any():
                beyond = (v < v[inner].min()) | (v > v[inner].max())
                irow["n_beyond"] = int(beyond.sum())
                irow["beyond_near_border_%"] = (100.0 * (~inner[beyond]).mean()
                                                if beyond.any() else np.nan)
            all_rows.append(row)
            in_rows.append(irow)
        for iso in self.missing:
            all_rows.append({"country": iso})
        return pd.DataFrame(all_rows), pd.DataFrame(in_rows)


# ----------------------------------------------------------------------------- 2 COASTPROS
def parse_policy(x) -> tuple[float, float]:
    if pd.isna(x):
        return np.nan, np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x), float(x)
    s = " ".join(str(x).split())
    for key, val in POLICY_TEXT.items():
        if " ".join(key.split()) == s:
            return val
    try:
        v = float(s)
        return v, v
    except ValueError:
        pass
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", s) if float(n) >= 2]
    print(f"  WARNING: unlisted COASTPROS policy text read as {min(nums, default=np.nan)}-"
          f"{max(nums, default=np.nan)}: {s[:80]!r}")
    return (min(nums), max(nums)) if nums else (np.nan, np.nan)


def coastpros_regions(cfg: dict) -> pd.DataFrame:
    """One row per COASTPROS region: its layers and the value the model applies."""
    c = cfg["hazards"]["coastal"]
    d = pd.read_excel(c["coastpros_path"], sheet_name=c.get("protection_sheet", "COASTPROS-EU"))
    d.columns = d.columns.str.strip()
    d["NUTS2 ID"] = d["NUTS2 ID"].astype(str).str.strip()
    d = d[d["NUTS2 ID"].str.match(r"^[A-Z]{2}")].copy()
    d["CNTR_CODE"] = d["CNTR_CODE"].astype(str).str.strip()
    lo_hi = d["POLICY RETURN PERIOD"].map(parse_policy)
    out = pd.DataFrame({
        "country": d["CNTR_CODE"].map(lambda c: NUTS_TO_ISO3.get(c, c)),
        "nuts2": d["NUTS2 ID"],
        "name": d["NUTS2 NAME"].astype(str).str.strip(),
        "geo_layer": d["GEOSPATIAL LAYER"].astype(str).str.strip(),
        "policy_text": d["POLICY RETURN PERIOD"].astype(str).where(d["POLICY RETURN PERIOD"].notna(), ""),
        "policy_lo": [t[0] for t in lo_hi],
        "policy_hi": [t[1] for t in lo_hi],
        "modelled": pd.to_numeric(d[c.get("protection_rp_col", "MODELLED RETURN PERIOD")],
                                  errors="coerce"),
    })
    out["policy_mid"] = np.sqrt(out.policy_lo * out.policy_hi)        # geometric middle
    out["policy/modelled"] = out.policy_mid / out.modelled
    out["modelled_in_policy"] = np.where(
        out.policy_lo.notna() & out.modelled.notna(),
        (out.modelled >= out.policy_lo) & (out.modelled <= out.policy_hi), np.nan)

    # the value the model applies, following src/coastal.sample_coastal_protection
    used = out.modelled.copy()
    source = np.where(used.notna(), "modelled", "").astype(object)
    for nuts, v in POLICY_OVERRIDES.items():
        hit = (out.nuts2 == nuts) & used.isna()
        used[hit], source[hit.to_numpy()] = v, "policy override"
    cmean = used.groupby(out.country).mean()
    miss = used.isna()
    used[miss] = out.country[miss].map(cmean)
    source[(miss & used.notna()).to_numpy()] = "country mean"
    for nuts, v in MINIMUM_STANDARD.items():
        hit = (out.nuts2 == nuts) & ~(used > 0)
        used[hit], source[hit.to_numpy()] = v, "minimum standard"
    out["used"], out["used_from"] = used.fillna(0.0), np.where(used.isna(), "none (0)", source)
    return out


def coastpros_country_table(reg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for iso, g in reg.groupby("country"):
        m, u = describe(g.modelled), describe(g.used)
        both = g["policy/modelled"].dropna()
        rows.append({
            "country": iso, "regions": len(g),
            "with_modelled": int(g.modelled.notna().sum()),
            "with_policy": int(g.policy_lo.notna().sum()),
            "with_geo_flag": int(g.geo_layer.str.startswith("Y").sum()),
            "modelled_min": m.get("min", np.nan), "modelled_med": m.get("p50", np.nan),
            "modelled_max": m.get("max", np.nan),
            "modelled_max/min": m.get("max", np.nan) / m.get("min", np.nan) if m["n_pos"] else np.nan,
            "used_min": u.get("min", np.nan), "used_max": u.get("max", np.nan),
            "policy_lo": g.policy_lo.min(), "policy_hi": g.policy_hi.max(),
            "policy/modelled_med": both.median() if len(both) else np.nan,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 3 model inputs
HAZARD_COLUMN = {"river": "prot_rp", "coastal": "coast_prot_rp"}


def exposed_centroids(cfg: dict, iso: str, asset: str, seg_osm: np.ndarray, idx: np.ndarray,
                      refresh: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """EPSG:3035 centroids of segments idx (sorted), as Stage 1 computes them; cached."""
    import shapely

    cache = CENTROID_CACHE / f"{iso}_{asset}_river.parquet"
    if cache.exists() and not refresh:
        c = pq.read_table(cache).to_pandas()
        if len(c) == len(idx) and (c.seg.to_numpy() == idx).all() \
                and (c.osm_id.to_numpy() == seg_osm[idx]).all():
            return c.x.to_numpy(), c.y.to_numpy()
    expo = Path(cfg["exposure_dir"]) / f"{iso}_{asset}_exposure.parquet"
    pf = pq.ParquetFile(expo)
    geo = json.loads(pf.schema_arrow.metadata[b"geo"])["columns"]["geometry"].get("crs") or {}
    epsg = (geo.get("id") or {}).get("code") if isinstance(geo, dict) else None
    if epsg not in (None, 3035):
        raise ValueError(f"{expo.name}: geometry is EPSG:{epsg}, expected 3035")
    ids = pq.read_table(expo, columns=["osm_id", "object_type"]).to_pandas()
    keep = np.flatnonzero(np.asarray(is_mapped(get_asset_config(asset), ids.object_type)))
    if len(keep) != len(seg_osm) or not (ids.osm_id.to_numpy()[keep] == seg_osm).all():
        raise ValueError(f"{expo.name}: exposure rows do not line up with the segments")
    rows = keep[idx]
    bounds = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    xs, ys = [], []
    for i in range(pf.num_row_groups):
        lo, hi = np.searchsorted(rows, [bounds[i], bounds[i + 1]])
        if lo == hi:
            continue
        col = pf.read_row_group(i, columns=["geometry"]).column(0).take(rows[lo:hi] - bounds[i])
        c = shapely.centroid(shapely.from_wkb(col.to_numpy(zero_copy_only=False)))
        xs.append(shapely.get_x(c))
        ys.append(shapely.get_y(c))
    x = np.concatenate(xs) if xs else np.empty(0)
    y = np.concatenate(ys) if ys else np.empty(0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"seg": idx, "osm_id": seg_osm[idx], "x": x, "y": y}).to_parquet(cache, index=False)
    return x, y


def _read_one(cfg: dict, iso: str, asset: str, raster: RiverRaster | None, refresh: bool):
    inter = Path(cfg["intermediate_dir"])
    seg_p = inter / f"{iso}_{asset}_segments.parquet"
    names = pq.ParquetFile(seg_p).schema_arrow.names
    cols = [c for c in ("osm_id", "prot_rp", "prot_source", "coast_prot_rp", "maxdam_mean")
            if c in names]
    seg = pq.read_table(seg_p, columns=cols).to_pandas()
    frames, counts = [], []
    for hz, col in HAZARD_COLUMN.items():
        prof_p = inter / f"{iso}_{asset}_{hz}_profiles.parquet"
        if col not in seg or not prof_p.exists():
            continue
        t = pq.read_table(prof_p, columns=["seg", "intensity", "quantity"]).to_pandas()
        q = t[t.intensity > 0].groupby("seg").quantity.max()
        idx = q.index.to_numpy(np.int64)
        maxdam = np.nan_to_num(seg["maxdam_mean"].to_numpy(float)[idx]) if "maxdam_mean" in seg else 1.0
        f = pd.DataFrame({
            "country": iso, "asset": asset, "hazard": hz,
            "prot": seg[col].to_numpy(float)[idx],
            "filled": (seg["prot_source"].to_numpy()[idx] == 2) if hz == "river" else False,
            "weight": maxdam * q.to_numpy(float),
        })
        if hz == "river" and raster is not None and len(idx):
            try:
                x, y = exposed_centroids(cfg, iso, asset, seg["osm_id"].to_numpy(), idx, refresh)
                f["pixel"], f["border_km"] = raster.lookup(x, y)
            except Exception as e:      # noqa: BLE001 - report and carry on without raw values
                print(f"  WARNING {iso} {asset}: no raw pixel values ({e})", flush=True)
        frames.append(f)
        counts.append({"country": iso, "asset": asset, "hazard": hz,
                       "n_features": len(seg), "n_exposed": len(idx)})
    return frames, counts


def load_exposed(cfg: dict, countries: list[str], assets: list[str] | None, workers: int,
                 raster: RiverRaster | None, refresh: bool):
    inter = Path(cfg["intermediate_dir"])
    jobs = []
    for p in sorted(inter.glob("*_segments.parquet")):
        iso, asset = p.name[:3], p.name[4:-len("_segments.parquet")]
        if iso in countries and (not assets or asset in assets):
            jobs.append((iso, asset))
    what = " and the raw river pixel under each exposed feature" if raster is not None else ""
    print(f"\n  reading {len(jobs)} country x asset segment files, their river/coastal profiles"
          f"{what} ...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda j: _read_one(cfg, *j, raster, refresh), jobs))
    print(f"  done in {time.time() - t0:.0f} s", flush=True)
    feats = pd.concat([f for fr, _ in res for f in fr], ignore_index=True)
    counts = pd.DataFrame([c for _, cs in res for c in cs])
    return feats, counts


def exposed_table(feats: pd.DataFrame, counts: pd.DataFrame, keys: list[str],
                  rp_min: dict) -> pd.DataFrame:
    n = counts.groupby(keys)[["n_features", "n_exposed"]].sum()
    rows = []
    for k, g in feats.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        hz = dict(zip(keys, k)).get("hazard")
        v, w = g.prot.to_numpy(), g.weight.to_numpy()
        pos = v > 0
        d = describe(v)
        row = dict(zip(keys, k))
        row.update({
            "n_exposed": int(n.loc[k, "n_exposed"]) if k in n.index else len(g),
            "unprot_%": 100.0 * (~pos).mean(),
            "<map_rp_%": 100.0 * (pos & (v < rp_min.get(hz, 0))).mean(),
            "filled_%": 100.0 * g.filled.mean() if hz == "river" else np.nan,
            "<25_%": 100.0 * (v < 25).mean(), ">200_%": 100.0 * (v > 200).mean(),
            "p5": d.get("p5", np.nan), "p50": d.get("p50", np.nan), "p95": d.get("p95", np.nan),
            "spread": d.get("spread", np.nan),
            "p50_valuewt": wquantile(v[pos], w[pos], 0.5),
            "unprot_value_%": 100.0 * w[~pos].sum() / w.sum() if w.sum() > 0 else np.nan,
            "n_values": int(np.unique(np.round(v[pos], 1)).size),
        })
        rows.append(row)
    return pd.DataFrame(rows)


RAW_VARIANTS = (("model", "prot", False), ("model_interior", "prot", True),
                ("pixel", "pixel", False), ("pixel_interior", "pixel", True))


def raw_table(feats: pd.DataFrame, border_km: float) -> pd.DataFrame:
    """River per country: model value vs raw pixel, all exposed features vs those
    more than border_km from foreign land."""
    r = feats[(feats.hazard == "river") & feats.get("pixel", pd.Series(dtype=float)).notna()]
    rows = []
    for iso, g in r.groupby("country"):
        inner = (g.border_km > border_km).to_numpy()
        row = {"country": iso, "n_exposed": len(g),
               f"near_border_%": 100.0 * (~inner).mean(),
               "pixel_nodata_%": 100.0 * (g.pixel <= 0).mean(),
               "pixel!=model_%": 100.0 * (np.abs(g.pixel - g.prot) > 0.5).mean()}
        for name, col, interior in RAW_VARIANTS:
            v = g[col].to_numpy()[inner] if interior else g[col].to_numpy()
            row[name] = compact(v)
        for name, col, interior in RAW_VARIANTS:
            v = g[col].to_numpy()[inner] if interior else g[col].to_numpy()
            d = describe(v)
            row[f"{name}_spread"] = d.get("spread", np.nan)
            row[f"{name}_p50"] = d.get("p50", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 4 summary
def spread_line(label: str, s: pd.Series) -> str:
    s = s.dropna()
    s = s[s > 0]
    if not len(s):
        return f"  {label}: no data"
    lo, hi = s.idxmin(), s.idxmax()
    return (f"  {label}: median {s.median():.0f} yr, p5-p95 {s.quantile(.05):.0f}-{s.quantile(.95):.0f} yr "
            f"({fmt_factor(s.quantile(.95) / s.quantile(.05))}), lowest {lo} {s.min():.0f} yr, "
            f"highest {hi} {s.max():.0f} yr ({fmt_factor(s.max() / s.min())}); n={len(s)}")


def within_line(label: str, s: pd.Series) -> str:
    s = s.dropna()
    if not len(s):
        return f"  {label}: no data"
    return (f"  {label}: median {fmt_factor(s.median())}, widest {s.idxmax()} {fmt_factor(s.max())}; "
            f"{(s <= 1.0001).sum()} countries a single value, {(s <= 4 / 3 / 0.75).sum()} within x1.78, "
            f"{(s <= 4).sum()} within x4, {(s > 4).sum()} wider than x4 (of {len(s)})")


def summary(river: pd.DataFrame | None, river_in: pd.DataFrame | None, reg: pd.DataFrame,
            exp_c: pd.DataFrame | None, raw: pd.DataFrame | None, border_km: float) -> None:
    print()
    print("=" * 74)
    print("4  SUMMARY: spread in the recorded standards vs the scenario brackets")
    print("=" * 74)
    print("Scenario brackets (src/ema_model.PROTECTION_RANGES):")
    for line in bracket_lines():
        print(line)
    print(f"  windstorm: no data; fixed RP {WIND_DESIGN_RP:g} (default) or RP 25-200 (windstorm_absprot)")
    interior = f"more than {border_km:g} km from foreign land"

    print("\nBETWEEN countries (each country's median standard):")
    if river is not None and "p50" in river:
        print(spread_line("river, JRC by area", river.set_index("country").p50))
    if river_in is not None and "p50" in river_in:
        print(spread_line(f"river, JRC by area, {interior}", river_in.set_index("country").p50))
    if exp_c is not None and len(exp_c):
        for hz in ("river", "coastal"):
            e = exp_c[exp_c.hazard == hz].set_index("country")
            if len(e):
                print(spread_line(f"{hz}, exposed features (model)", e.p50))
                print(spread_line(f"{hz}, exposed value-weighted (model)", e.p50_valuewt))
    if raw is not None and len(raw):
        print(spread_line("river, exposed features, raw pixel", raw.set_index("country").pixel_p50))
    print(spread_line("coastal, COASTPROS regions as used", reg.groupby("country").used.median()))

    print("\nWITHIN countries (p95/p5 of the positive standards in each country):")
    if river is not None and "spread" in river:
        print(within_line("river, JRC by area", river.set_index("country").spread))
    if river_in is not None and "spread" in river_in:
        print(within_line(f"river, JRC by area, {interior}", river_in.set_index("country").spread))
    if raw is not None and len(raw):
        r = raw.set_index("country")
        for name, _, _ in RAW_VARIANTS:
            print(within_line(f"river, exposed, {name.replace('_', ' ')}", r[f"{name}_spread"]))
    elif exp_c is not None and len(exp_c):
        e = exp_c[exp_c.hazard == "river"].set_index("country")
        print(within_line("river, exposed features (model)", e.spread))
    if exp_c is not None and len(exp_c):
        e = exp_c[exp_c.hazard == "coastal"].set_index("country")
        if len(e):
            print(within_line("coastal, exposed features", e.spread))
    mm = reg.groupby("country").used.apply(lambda s: describe(s).get("spread", np.nan))
    print(within_line("coastal, COASTPROS regions as used", mm))

    print("\nBETWEEN LAYERS (COASTPROS regions with both a policy and a modelled standard):")
    b = reg.dropna(subset=["policy/modelled"])
    r = b["policy/modelled"]
    if len(r):
        print(f"  {len(b)} regions in {b.country.nunique()} countries; policy (geometric middle of its "
              f"range) / modelled: median {r.median():.2f}, p25-p75 {r.quantile(.25):.2f}-"
              f"{r.quantile(.75):.2f}, p5-p95 {r.quantile(.05):.2f}-{r.quantile(.95):.2f}")
        for lo, hi, lab in ((0.75, 4 / 3, "x0.75-1.33"), (0.5, 2.0, "x0.5-2"), (0.25, 4.0, "x0.25-4")):
            print(f"  ratio within {lab}: {((r >= lo) & (r <= hi)).mean() * 100:.0f} % of regions")
        print(f"  modelled value inside the policy range: "
              f"{b.modelled_in_policy.astype(float).mean() * 100:.0f} % of regions")
        print(f"  policy below modelled in {(r < 1).mean() * 100:.0f} % of regions, above in "
              f"{(r > 1).mean() * 100:.0f} %")
    rng = reg.dropna(subset=["policy_lo"])
    rng = rng[rng.policy_hi > rng.policy_lo]
    if len(rng):
        f = rng.policy_hi / rng.policy_lo
        print(f"  {len(rng)} regions record a policy RANGE rather than one value: hi/lo median "
              f"{fmt_factor(f.median())}, from {fmt_factor(f.min())} to {fmt_factor(f.max())}")

    if exp_c is not None and len(exp_c):
        print("\nWHAT THE BRACKETS CAN AND CANNOT MOVE (exposed features, all countries pooled):")
        for hz in ("river", "coastal"):
            e = exp_c[exp_c.hazard == hz]
            if not len(e):
                continue
            n = e.n_exposed.sum()
            avg = lambda col: (e[col] * e.n_exposed).sum() / n  # noqa: E731
            print(f"  {hz}: {n:,.0f} exposed features; unprotected {avg('unprot_%'):.1f} % "
                  f"(x-brackets leave them at 0, RP brackets give them a standard); "
                  f"below RP 25 {avg('<25_%'):.1f} %, above RP 200 {avg('>200_%'):.1f} %")


# ----------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--countries", nargs="+", help="ISO3 codes (default: every country with Stage 1 data)")
    ap.add_argument("--assets", nargs="+", help="asset types for section 3 (default: all)")
    ap.add_argument("--skip-assets", action="store_true", help="skip section 3 (reads ~1 GB from S:)")
    ap.add_argument("--skip-raster", action="store_true",
                    help="skip section 1 and the raw pixels of section 3 (reads the 250 MB raster)")
    ap.add_argument("--no-raw", action="store_true",
                    help="section 3 without the raw 500 m pixel under each feature")
    ap.add_argument("--refresh-centroids", action="store_true",
                    help="recompute the cached feature centroids from the exposure files")
    ap.add_argument("--border-km", type=float, default=BORDER_KM,
                    help=f"distance to foreign land below which a pixel or feature counts as "
                         f"near a border (default {BORDER_KM:g})")
    ap.add_argument("--by-asset", action="store_true", help="section 3 also per country x asset type")
    ap.add_argument("--regions", choices=("layers", "all", "none"), default="layers",
                    help="COASTPROS region table: regions with a policy layer (default), all, none")
    ap.add_argument("--workers", type=int, default=8, help="parallel file reads for section 3")
    ap.add_argument("--out", type=Path, help="also write every table as CSV into this folder")
    args = ap.parse_args(argv)
    # Region names carry letters the Windows console code page lacks; print a '?'
    # for them rather than crash.
    sys.stdout.reconfigure(errors="replace")
    warnings.filterwarnings("ignore", category=DeprecationWarning)   # rasterio on numpy 2.5

    cfg = load_config()
    inter = Path(cfg["intermediate_dir"])
    countries = args.countries or sorted({p.name[:3] for p in inter.glob("*_segments.parquet")})
    countries = [c.upper() for c in countries]
    rp_min = {hz: min(cfg["hazards"][hz]["return_periods"]) for hz in ("river", "coastal")}
    bk = args.border_km
    tables: dict[str, pd.DataFrame] = {}

    print(f"Protection standards for {len(countries)} countries: {' '.join(countries)}")
    print(f"  river  : {cfg['protection_standard_path']}")
    print(f"           Stage 1 method: {cfg.get('river_protection', {})}")
    print(f"  coastal: {cfg['hazards']['coastal']['coastpros_path']}")

    raster = river = river_in = None
    if not args.skip_raster:
        t0 = time.time()
        raster = RiverRaster(cfg, countries)
        river, river_in = raster.tables(bk)
        print(f"  raster, country labels and border distances in {time.time() - t0:.0f} s")
        tables["river_jrc_by_country"] = river
        tables["river_jrc_by_country_interior"] = river_in
        show("1a RIVER - JRC raster per country, all pixels (by area, 500 m)", river,
             "with_std_% = share of the country's land with a standard (the rest is no data); "
             "quantiles over pixels with a standard;\nn_values = distinct standards in the country; "
             "mode = most common standard and its share of those pixels.")
        show(f"1b RIVER - JRC raster per country, only pixels more than {bk:g} km from foreign "
             f"land with a standard", river_in,
             "kept_% = share of the country's standard pixels this far from the border; "
             "n_beyond = pixels of 1a outside this table's min-max;\n"
             f"beyond_near_border_% = share of those within {bk:g} km of the border "
             "(100 = every extreme of 1a beyond this range sits at the border).")

    reg = coastpros_regions(cfg)
    reg = reg[reg.country.isin(countries)]
    ctab = coastpros_country_table(reg)
    tables["coastal_coastpros_by_country"], tables["coastal_coastpros_regions"] = ctab, reg
    show("2a COASTAL - COASTPROS-EU per country (by NUTS2 region)", ctab,
         "modelled_* = the MODELLED layer the model reads; used_* = after the model's fallbacks "
         "(policy override, country mean, minimum standard);\npolicy_lo/hi = lowest and highest "
         "recorded POLICY standard; policy/modelled_med = median ratio over regions with both.")
    if args.regions != "none":
        cols = ["country", "nuts2", "name", "policy_text", "policy_lo", "policy_hi", "modelled",
                "policy/modelled", "used", "used_from"]
        rt = reg if args.regions == "all" else reg[reg.policy_lo.notna()]
        rt = rt[cols].assign(policy_text=rt.policy_text.str.slice(0, 32))
        show("2b COASTAL - COASTPROS regions, layer by layer", rt.sort_values(["country", "nuts2"]),
             "policy_text cut to 32 characters; ranges read as policy_lo-policy_hi; "
             "ratio uses the geometric middle of the policy range.")

    exp_c = raw = None
    if not args.skip_assets:
        use_raw = raster if not args.no_raw else None
        feats, counts = load_exposed(cfg, countries, args.assets, args.workers, use_raw,
                                     args.refresh_centroids)
        exp_c = exposed_table(feats, counts, ["hazard", "country"], rp_min)
        tables["exposed_by_country"] = exp_c
        note = ("Exposed features only (intensity > 0 at some return period). unprot_% = standard 0; "
                f"<map_rp_% = positive but below the smallest map RP\n(river {rp_min['river']:g}, "
                f"coastal {rp_min['coastal']:g}): the model treats these as unprotected; "
                "filled_% = river standard taken from a block up to 5 km away;\nquantiles and spread "
                "over positive standards; p50_valuewt = median weighted by exposed value; "
                "unprot_value_% = share of exposed value unprotected.")
        sub = f" ({', '.join(args.assets)})" if args.assets else " (all asset types)"
        for hz in ("river", "coastal"):
            show(f"3  {hz.upper()} - standards applied by the model, per country{sub}",
                 exp_c[exp_c.hazard == hz].drop(columns="hazard"), note if hz == "river" else None)
        if "pixel" in feats:
            raw = raw_table(feats, bk)
            tables["river_model_vs_pixel"] = raw
            show(f"3r RIVER - model value (5 km block + fill) vs raw 500 m pixel, exposed features{sub}",
                 raw[[c for c in raw.columns if not c.endswith(("_spread", "_p50"))]],
                 "Each value column: min | p5-p95 | max of the positive standards. "
                 f"*_interior = only features more than {bk:g} km from foreign land with a standard.\n"
                 f"near_border_% = features within {bk:g} km; pixel_nodata_% = raw pixel has no "
                 "standard (the model takes the block mean or fills it);\n"
                 "pixel!=model_% = raw pixel and model value differ by more than 0.5 yr.")
            show("3r RIVER - p95/p5 spread of the four variants", raw[
                ["country"] + [f"{n}_spread" for n, _, _ in RAW_VARIANTS]
                + [f"{n}_p50" for n, _, _ in RAW_VARIANTS]])
        if args.by_asset:
            exp_a = exposed_table(feats, counts, ["hazard", "country", "asset"], rp_min)
            tables["exposed_by_country_asset"] = exp_a
            for hz in ("river", "coastal"):
                show(f"3b {hz.upper()} - per country and asset type",
                     exp_a[exp_a.hazard == hz].drop(columns="hazard"))
        tot = exposed_table(feats, counts, ["hazard", "asset"], rp_min)
        tables["exposed_by_asset"] = tot
        show("3c All countries pooled, per asset type", tot)

    summary(river, river_in, reg, exp_c, raw, bk)

    if args.out:
        out = args.out if args.out.is_absolute() else PROJECT_ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        for name, t in tables.items():
            t.to_csv(out / f"{name}.csv", index=False)
        print(f"\nTables written to {out}")


if __name__ == "__main__":
    main()
