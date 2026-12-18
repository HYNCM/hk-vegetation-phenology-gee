# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "scipy>=1.10", "pandas>=2.0", "geopandas>=0.14", "shapely>=2.0", "python-dotenv>=1.0", "earthengine-api>=0.1.400"]
# ///
"""Cross-sensor quantile RMA cascade calibration, LOYO-CV, pixelwise invariance, and equal-density ablation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd


def fit_rma_linear(src_vals: np.ndarray, ref_vals: np.ndarray) -> tuple[float, float]:
    """Fit Reduced Major Axis (RMA) linear regression: ref = slope * src + intercept."""
    src = np.asarray(src_vals, dtype=np.float64)
    ref = np.asarray(ref_vals, dtype=np.float64)
    mask = np.isfinite(src) & np.isfinite(ref)
    src, ref = src[mask], ref[mask]
    if len(src) < 3 or np.std(src, ddof=1) < 1e-9 or np.std(ref, ddof=1) < 1e-9:
        return 1.0, 0.0
    r_val = float(np.corrcoef(src, ref)[0, 1])
    sign = 1.0 if r_val >= 0 else -1.0
    slope = sign * float(np.std(ref, ddof=1) / np.std(src, ddof=1))
    intercept = float(np.mean(ref) - slope * np.mean(src))
    return round(slope, 5), round(intercept, 5)


def evaluate_rma_loyo_cv(
    src_vals: np.ndarray,
    ref_vals: np.ndarray,
    years: np.ndarray,
) -> dict[str, float]:
    """Leave-One-Year-Out cross-validation (LOYO-CV) for cross-sensor RMA calibration."""
    src = np.asarray(src_vals, dtype=np.float64)
    ref = np.asarray(ref_vals, dtype=np.float64)
    yrs = np.asarray(years, dtype=np.int64)
    mask = np.isfinite(src) & np.isfinite(ref) & np.isfinite(yrs)
    src, ref, yrs = src[mask], ref[mask], yrs[mask]

    unique_yrs = np.unique(yrs)
    if len(unique_yrs) < 3:
        return {
            "cv_n_years": int(len(unique_yrs)),
            "cv_n_pairs": int(len(ref)),
            "cv_mbe": np.nan,
            "cv_median_bias": np.nan,
            "cv_rmse": np.nan,
            "cv_pearson_r": np.nan,
            "cv_sd_ratio": np.nan,
            "cv_slope_min": np.nan,
            "cv_slope_max": np.nan,
            "cv_slope_sd": np.nan,
        }

    oof_pred = np.full_like(ref, np.nan, dtype=np.float64)
    fold_slopes: list[float] = []
    for yr in unique_yrs:
        tr = yrs != yr
        te = yrs == yr
        if np.sum(tr) < 10:
            continue
        sl, ic = fit_rma_linear(src[tr], ref[tr])
        fold_slopes.append(sl)
        oof_pred[te] = sl * src[te] + ic

    ok = np.isfinite(oof_pred) & np.isfinite(ref)
    if np.sum(ok) < 5:
        return {
            "cv_n_years": int(len(unique_yrs)),
            "cv_n_pairs": int(np.sum(ok)),
            "cv_mbe": np.nan,
            "cv_median_bias": np.nan,
            "cv_rmse": np.nan,
            "cv_pearson_r": np.nan,
            "cv_sd_ratio": np.nan,
            "cv_slope_min": np.nan,
            "cv_slope_max": np.nan,
            "cv_slope_sd": np.nan,
        }

    diff = oof_pred[ok] - ref[ok]
    ref_sd = float(np.std(ref[ok], ddof=1))
    return {
        "cv_n_years": int(len(unique_yrs)),
        "cv_n_pairs": int(np.sum(ok)),
        "cv_mbe": round(float(np.mean(diff)), 5),
        "cv_median_bias": round(float(np.median(diff)), 5),
        "cv_rmse": round(float(np.sqrt(np.mean(diff ** 2))), 5),
        "cv_pearson_r": round(float(np.corrcoef(ref[ok], oof_pred[ok])[0, 1]), 4),
        "cv_sd_ratio": round(float(np.std(oof_pred[ok], ddof=1) / max(ref_sd, 1e-9)), 4),
        "cv_slope_min": round(float(min(fold_slopes)), 5),
        "cv_slope_max": round(float(max(fold_slopes)), 5),
        "cv_slope_sd": round(float(np.std(fold_slopes, ddof=1)) if len(fold_slopes) > 1 else 0.0, 5),
    }


def evaluate_calibration_stages(
    src_vals: np.ndarray,
    ref_vals: np.ndarray,
    pair_name: str,
    overlap_span: str,
    years: Optional[np.ndarray] = None,
    slope_bounds: tuple[float, float] = (0.65, 1.45),
) -> tuple[list[dict], float, float]:
    """Evaluate 4 calibration stages: Raw, Offset-Only, RMA Linear, and LOYO-CV RMA."""
    src = np.asarray(src_vals, dtype=np.float64)
    ref = np.asarray(ref_vals, dtype=np.float64)
    zero_shift = float(np.median(ref - src))
    slope, intercept = fit_rma_linear(src, ref)

    if not (float(slope_bounds[0]) <= slope <= float(slope_bounds[1])):
        raise RuntimeError(f"Abnormal RMA slope for {pair_name}: {slope:.4f} outside {slope_bounds}")

    stages = [
        ("1_Raw", src, 1.0, 0.0),
        ("2_Offset_Only", src + zero_shift, 1.0, zero_shift),
        ("3_RMA_Linear", slope * src + intercept, slope, intercept),
    ]
    rows: list[dict] = []
    ref_sd = float(np.std(ref, ddof=1))
    for st_lbl, pred, sc_v, off_v in stages:
        diff = pred - ref
        r_v = float(np.corrcoef(ref, pred)[0, 1]) if len(ref) >= 3 else np.nan
        rows.append(
            {
                "sensor_pair": pair_name,
                "overlap_period": overlap_span,
                "calibration_stage": st_lbl,
                "n_quantile_pairs": int(len(ref)),
                "mbe_vs_ref": round(float(np.mean(diff)), 5),
                "median_bias_vs_ref": round(float(np.median(diff)), 5),
                "rmse_vs_ref": round(float(np.sqrt(np.mean(diff ** 2))), 5),
                "pearson_r": round(r_v, 4) if np.isfinite(r_v) else np.nan,
                "sd_ratio_pred_to_ref": round(float(np.std(pred, ddof=1) / max(ref_sd, 1e-9)), 4),
                "rma_slope": round(sc_v, 5),
                "rma_intercept": round(off_v, 5),
            }
        )

    if years is not None:
        cv = evaluate_rma_loyo_cv(src, ref, years)
        if np.isfinite(cv["cv_rmse"]):
            rows.append(
                {
                    "sensor_pair": pair_name,
                    "overlap_period": overlap_span,
                    "calibration_stage": "4_LOYO_CV_RMA",
                    "n_quantile_pairs": int(cv["cv_n_pairs"]),
                    "mbe_vs_ref": cv["cv_mbe"],
                    "median_bias_vs_ref": cv["cv_median_bias"],
                    "rmse_vs_ref": cv["cv_rmse"],
                    "pearson_r": cv["cv_pearson_r"],
                    "sd_ratio_pred_to_ref": cv["cv_sd_ratio"],
                    "rma_slope": round(slope, 5),
                    "rma_intercept": round(intercept, 5),
                }
            )
    return rows, slope, intercept


def calibrate_cascade_from_pairs(
    pairs_df: pd.DataFrame,
    cascade_specs: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run direct and bridged RMA cascade calibration across configured sensor pairs."""
    all_rows: list[dict] = []
    params: dict[str, float] = {}

    for spec in cascade_specs:
        pg = spec["pair_group"]
        pkey = spec["param_key"]
        pname = spec["pair_name"]
        span = spec["overlap_period"]
        bridge = spec.get("bridge_via")

        sub = pairs_df.loc[pairs_df["pair_group"] == pg].copy()
        if sub.empty:
            continue
        src_vals = sub["src_val"].to_numpy(dtype=float) if "src_val" in sub.columns else sub["src_evi"].to_numpy(dtype=float)
        ref_vals = sub["ref_val"].to_numpy(dtype=float) if "ref_val" in sub.columns else sub["ref_evi"].to_numpy(dtype=float)
        if bridge:
            b_sc = params[f"{bridge}_scale"]
            b_off = params[f"{bridge}_offset"]
            ref_vals = b_sc * ref_vals + b_off

        yrs = sub["year"].to_numpy() if "year" in sub.columns else None
        rows, sc, off = evaluate_calibration_stages(src_vals, ref_vals, pname, span, years=yrs)
        all_rows.extend(rows)
        params[f"{pkey}_scale"] = sc
        params[f"{pkey}_offset"] = off

    return pd.DataFrame(all_rows), params


def evaluate_pixelwise_scale_invariance(
    src_arr: np.ndarray,
    ref_arr: np.ndarray,
    mask: np.ndarray,
    scale: float,
    offset: float,
) -> pd.DataFrame:
    """Validate 240m/coarse RMA coefficients at fine pixel resolution (including P05/P95 tail bias)."""
    ok = mask & np.isfinite(src_arr) & np.isfinite(ref_arr) & (src_arr > -900.0) & (ref_arr > -900.0)
    v_src = src_arr[ok].astype(np.float64)
    v_ref = ref_arr[ok].astype(np.float64)
    v_cal = float(scale) * v_src + float(offset)
    ref_sd = float(np.std(v_ref, ddof=1))

    rows = []
    for stage, pred in [("Raw", v_src), ("RMA_Calibrated", v_cal)]:
        diff = pred - v_ref
        rows.append(
            {
                "stage": stage,
                "n_pixels": int(np.sum(ok)),
                "mbe_vs_ref": round(float(np.mean(diff)), 5),
                "median_bias_vs_ref": round(float(np.median(diff)), 5),
                "rmse_vs_ref": round(float(np.sqrt(np.mean(diff ** 2))), 5),
                "pearson_r": round(float(np.corrcoef(v_ref, pred)[0, 1]), 4),
                "sd_ratio_pred_to_ref": round(float(np.std(pred, ddof=1) / max(ref_sd, 1e-9)), 4),
                "p05_tail_bias": round(float(np.percentile(pred, 5) - np.percentile(v_ref, 5)), 5),
                "p95_tail_bias": round(float(np.percentile(pred, 95) - np.percentile(v_ref, 95)), 5),
            }
        )
    return pd.DataFrame(rows)


def build_equal_density_ablation(
    fused_cube: np.ndarray,
    ref_cube: np.ndarray,
    nodata_threshold: float = -900.0,
) -> np.ndarray:
    """Retain fused values only where reference sensor has valid observations (equal-density ablation)."""
    ref_valid = np.isfinite(ref_cube) & (ref_cube > float(nodata_threshold))
    return np.where(ref_valid, fused_cube, -9999.0).astype(np.float32)


def _extract_pairs_from_gee(
    roi_geojson: Path,
    scale: float,
    coarsen: int,
    project_id: Optional[str],
    env_file: Optional[Path],
) -> pd.DataFrame:
    """Extract bimonthly 5-quantile pairs from GEE Collection 2 Landsat (5/7/8/9) & S2 B8A."""
    from dotenv import load_dotenv
    import geopandas as gpd
    from shapely import contains_xy

    if env_file and env_file.exists():
        load_dotenv(env_file, override=False)
    elif (Path.cwd() / ".env").exists():
        load_dotenv(Path.cwd() / ".env", override=False)
    pid = (project_id or os.environ.get("GEE_PROJECT_ID", "")).strip()
    if not pid or pid == "your-gcp-project-id":
        raise ValueError("Valid GEE_PROJECT_ID required for --extract-from-gee.")

    import ee

    ee.Initialize(project=pid)
    gdf = gpd.read_file(roi_geojson)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    union_wgs = gdf.geometry.union_all()
    min_lon, min_lat, max_lon, max_lat = [float(v) for v in union_wgs.bounds]
    c = union_wgs.centroid
    zone = max(1, min(60, int(math.floor((float(c.x) + 180.0) / 6.0)) + 1))
    crs_code = f"EPSG:{(32600 if float(c.y) >= 0 else 32700) + zone}"
    utm_gdf = gdf.to_crs(crs_code)
    minx, miny, maxx, maxy = [float(v) for v in utm_gdf.total_bounds]
    eff_scale = float(scale) * int(coarsen)
    x0 = math.floor(minx / eff_scale) * eff_scale
    y0 = math.ceil(maxy / eff_scale) * eff_scale
    w = max(1, int(math.ceil((maxx - x0) / eff_scale)))
    h = max(1, int(math.ceil((y0 - miny) / eff_scale)))
    cols = np.arange(w, dtype=np.float64)
    rows = np.arange(h, dtype=np.float64)
    xg, yg = np.meshgrid(x0 + (cols + 0.5) * eff_scale, y0 - (rows + 0.5) * eff_scale)
    roi_mask = contains_xy(utm_gdf.geometry.union_all(), xg, yg)
    bbox = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])

    def _evi(b, r, n, clr, src):
        ok = b.gt(0).And(b.lt(1)).And(r.gt(0)).And(r.lt(1)).And(n.gt(0)).And(n.lt(1))
        e = n.subtract(r).divide(n.add(r.multiply(6.0)).subtract(b.multiply(7.5)).add(1.0)).multiply(2.5).rename("EVI")
        return ee.Image(e.updateMask(clr.And(ok).And(e.gte(-0.2)).And(e.lte(1.0))).toFloat().copyProperties(src, ["system:time_start"]))

    def _col(mode, ws, we):
        if mode in ("l5", "l7"):
            cid = "LANDSAT/LT05/C02/T1_L2" if mode == "l5" else "LANDSAT/LE07/C02/T1_L2"
            c_ee = ee.ImageCollection(cid).filterBounds(bbox).filterDate(ws, we)
            if mode == "l7":
                c_ee = c_ee.filterDate("1999-01-01", "2022-01-01")
            return c_ee.map(lambda i: _evi(i.select("SR_B1").multiply(2.75e-5).add(-0.2), i.select("SR_B3").multiply(2.75e-5).add(-0.2), i.select("SR_B4").multiply(2.75e-5).add(-0.2), i.select("QA_PIXEL").bitwiseAnd(63).eq(0).And(i.select("QA_RADSAT").eq(0)), i))
        if mode == "oli":
            l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(bbox).filterDate(ws, we)
            l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(bbox).filterDate(ws, we)
            return l8.merge(l9).map(lambda i: _evi(i.select("SR_B2").multiply(2.75e-5).add(-0.2), i.select("SR_B4").multiply(2.75e-5).add(-0.2), i.select("SR_B5").multiply(2.75e-5).add(-0.2), i.select("QA_PIXEL").bitwiseAnd(63).eq(0).And(i.select("QA_RADSAT").eq(0)), i))
        s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(bbox).filterDate(ws, we)
        cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(bbox).filterDate(ws, we)
        return s2.linkCollection(cs, ["cs_cdf"]).map(lambda i: _evi(i.select("B2").divide(1e4), i.select("B4").divide(1e4), i.select("B8A").divide(1e4), i.select("cs_cdf").gte(0.60), i))

    grid_desc = {"dimensions": {"width": w, "height": h}, "affineTransform": {"scaleX": eff_scale, "shearX": 0.0, "translateX": x0, "shearY": 0.0, "scaleY": -eff_scale, "translateY": y0}, "crsCode": crs_code}
    dummy = ee.ImageCollection([ee.Image.constant(0).selfMask().rename("EVI").toFloat()])
    quantiles = [10, 25, 50, 75, 90]
    out_rows = []
    specs = [("l7", "oli", 2013, 2021, "L7_vs_OLI"), ("l5", "l7", 2000, 2011, "L5_vs_L7"), ("s2", "oli", 2019, 2025, "S2_B8A_vs_OLI")]
    for sm, rm, y0_s, y1_s, pg in specs:
        for yr in range(y0_s, y1_s + 1):
            sc_c, rf_c = _col(sm, f"{yr}-01-01", f"{yr + 1}-01-01"), _col(rm, f"{yr}-01-01", f"{yr + 1}-01-01")
            imgs, bnames, wins = [], [], []
            for m1 in (1, 3, 5, 7, 9, 11):
                ws, we = f"{yr}-{m1:02d}-01", (f"{yr + 1}-01-01" if m1 == 11 else f"{yr}-{m1 + 2:02d}-01")
                bs, br = f"M{m1:02d}_src", f"M{m1:02d}_ref"
                imgs.append(sc_c.filterDate(ws, we).merge(dummy).median().select("EVI").unmask(-9999.0).toFloat().rename(bs))
                imgs.append(rf_c.filterDate(ws, we).merge(dummy).median().select("EVI").unmask(-9999.0).toFloat().rename(br))
                bnames.extend([bs, br])
                wins.append((m1, bs, br))
            raw = ee.data.computePixels({"expression": ee.Image.cat(imgs).toFloat(), "fileFormat": "NPY", "grid": grid_desc})
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
            for m1, bs, br in wins:
                a_s, a_r = arr[bs], arr[br]
                ok = roi_mask & (a_s > -900.0) & (a_r > -900.0) & np.isfinite(a_s) & np.isfinite(a_r)
                if int(np.sum(ok)) < 40:
                    continue
                for qp, sv, rv in zip(quantiles, np.percentile(a_s[ok], quantiles), np.percentile(a_r[ok], quantiles)):
                    out_rows.append({"pair_group": pg, "year": yr, "bimonth": f"{yr}-M{m1:02d}", "quantile": qp, "n_common_pixels": int(np.sum(ok)), "src_val": round(float(sv), 5), "ref_val": round(float(rv), 5)})
    return pd.DataFrame(out_rows)


def run_self_test() -> int:
    """Offline deterministic self-test for cascade RMA, LOYO-CV, pixelwise invariance, and equal-density ablation."""
    rng = np.random.default_rng(21)
    quantiles = np.array([10, 25, 50, 75, 90], dtype=float)
    base_q = np.array([0.28, 0.36, 0.45, 0.54, 0.62], dtype=float)

    true_l7 = (1.06, -0.03)
    true_l5 = (1.03, -0.02)
    true_s2 = (0.98, -0.07)

    rows = []
    for yr in range(2013, 2022):
        for m1 in (1, 3, 5, 7, 9, 11):
            ref = base_q + 0.05 * np.sin(m1) + rng.normal(0, 0.004, size=5)
            src = (ref - true_l7[1]) / true_l7[0] + rng.normal(0, 0.004, size=5)
            for qp, sv, rv in zip(quantiles, src, ref):
                rows.append({"pair_group": "L7_vs_OLI", "year": yr, "quantile": int(qp), "src_val": sv, "ref_val": rv})

    for yr in range(2000, 2012):
        for m1 in (1, 3, 5, 7, 9, 11):
            oli_true = base_q + 0.05 * np.sin(m1) + rng.normal(0, 0.004, size=5)
            l7_obs = (oli_true - true_l7[1]) / true_l7[0]
            l5_obs = (oli_true - true_l5[1]) / true_l5[0] + rng.normal(0, 0.004, size=5)
            for qp, sv, rv in zip(quantiles, l5_obs, l7_obs):
                rows.append({"pair_group": "L5_vs_L7", "year": yr, "quantile": int(qp), "src_val": sv, "ref_val": rv})

    for yr in range(2019, 2026):
        for m1 in (1, 3, 5, 7, 9, 11):
            ref = base_q + 0.05 * np.sin(m1) + rng.normal(0, 0.004, size=5)
            src = (ref - true_s2[1]) / true_s2[0] + rng.normal(0, 0.004, size=5)
            for qp, sv, rv in zip(quantiles, src, ref):
                rows.append({"pair_group": "S2_B8A_vs_OLI", "year": yr, "quantile": int(qp), "src_val": sv, "ref_val": rv})

    pairs_df = pd.DataFrame(rows)
    cascade = [
        {"pair_group": "L7_vs_OLI", "param_key": "l7", "pair_name": "Landsat 7 ETM+ -> OLI", "overlap_period": "2013-2021", "bridge_via": None},
        {"pair_group": "L5_vs_L7", "param_key": "l5", "pair_name": "Landsat 5 TM -> OLI (via L7)", "overlap_period": "2000-2011", "bridge_via": "l7"},
        {"pair_group": "S2_B8A_vs_OLI", "param_key": "s2", "pair_name": "Sentinel-2 MSI (B8A) -> OLI", "overlap_period": "2019-2025", "bridge_via": None},
    ]
    summary_df, params = calibrate_cascade_from_pairs(pairs_df, cascade)

    assert abs(params["l7_scale"] - true_l7[0]) < 0.03 and abs(params["l7_offset"] - true_l7[1]) < 0.02
    assert abs(params["l5_scale"] - true_l5[0]) < 0.03 and abs(params["l5_offset"] - true_l5[1]) < 0.02
    assert abs(params["s2_scale"] - true_s2[0]) < 0.03 and abs(params["s2_offset"] - true_s2[1]) < 0.02

    loyo_rows = summary_df.loc[summary_df["calibration_stage"] == "4_LOYO_CV_RMA"]
    assert len(loyo_rows) == 3
    assert np.all((loyo_rows["sd_ratio_pred_to_ref"] >= 0.97) & (loyo_rows["sd_ratio_pred_to_ref"] <= 1.03))

    # Pixelwise scale invariance check
    ref_img = rng.uniform(0.25, 0.70, size=(32, 32)).astype(np.float32)
    src_img = ((ref_img - true_s2[1]) / true_s2[0] + rng.normal(0, 0.005, size=(32, 32))).astype(np.float32)
    px_df = evaluate_pixelwise_scale_invariance(src_img, ref_img, np.ones((32, 32), dtype=bool), params["s2_scale"], params["s2_offset"])
    raw_rmse = float(px_df.loc[px_df["stage"] == "Raw", "rmse_vs_ref"].iloc[0])
    cal_rmse = float(px_df.loc[px_df["stage"] == "RMA_Calibrated", "rmse_vs_ref"].iloc[0])
    assert cal_rmse < raw_rmse * 0.25, f"Expected >75% RMSE drop, got {raw_rmse} -> {cal_rmse}"

    # Equal-density ablation check
    fused_c = np.ones((4, 4, 4), dtype=np.float32) * 0.5
    ref_c = np.ones((4, 4, 4), dtype=np.float32) * 0.5
    ref_c[0:2] = -9999.0
    eq_c = build_equal_density_ablation(fused_c, ref_c)
    assert np.all(eq_c[0:2] < -900.0) and np.allclose(eq_c[2:4], 0.5)

    print(
        json.dumps(
            {
                "status": "PASS",
                "params": params,
                "raw_rmse": raw_rmse,
                "cal_rmse": cal_rmse,
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-sensor RMA cascade calibration and LOYO-CV CLI.")
    parser.add_argument("--pairs-csv", type=Path, default=None, help="Input quantile pairs CSV.")
    parser.add_argument("--cascade-json", type=Path, default=None, help="Cascade config JSON.")
    parser.add_argument("--extract-from-gee", action="store_true", help="Extract quantile pairs from GEE.")
    parser.add_argument("--roi-geojson", type=Path, default=None, help="ROI GeoJSON for GEE extraction.")
    parser.add_argument("--scale", type=float, default=60.0, help="Base pixel scale in meters (default: 60).")
    parser.add_argument("--coarsen", type=int, default=4, help="Coarsen factor for quantile pairing (default: 4).")
    parser.add_argument("--project-id", type=str, default=None, help="Optional GCP Project ID override.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env path.")
    parser.add_argument("--output-pairs-csv", type=Path, default=None, help="Optional extracted pairs CSV.")
    parser.add_argument("--output-summary-csv", type=Path, default=None, help="Output 4-stage summary CSV.")
    parser.add_argument("--output-params-json", type=Path, default=None, help="Output calibrated RMA parameters JSON.")
    parser.add_argument("--execute", action="store_true", help="Execute live GEE extraction (omit for dry-run).")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if args.extract_from_gee:
        if not args.execute:
            print(json.dumps({"status": "DRY_RUN", "message": "Pass --execute to extract quantile pairs from GEE."}))
            return 0
        if not args.roi_geojson:
            print("Error: --roi-geojson is required for --extract-from-gee.", file=sys.stderr)
            return 2
        pairs_df = _extract_pairs_from_gee(args.roi_geojson, args.scale, args.coarsen, args.project_id, args.env_file)
        if args.output_pairs_csv:
            args.output_pairs_csv.parent.mkdir(parents=True, exist_ok=True)
            pairs_df.to_csv(args.output_pairs_csv, index=False, encoding="utf-8-sig")
    elif args.pairs_csv:
        pairs_df = pd.read_csv(args.pairs_csv)
    else:
        print("Error: Provide --pairs-csv or --extract-from-gee.", file=sys.stderr)
        return 2

    if args.cascade_json:
        cascade_specs = json.loads(args.cascade_json.read_text(encoding="utf-8"))
    else:
        cascade_specs = [
            {"pair_group": "L7_vs_OLI", "param_key": "l7", "pair_name": "Landsat 7 ETM+ -> OLI", "overlap_period": "2013-2021", "bridge_via": None},
            {"pair_group": "L5_vs_L7", "param_key": "l5", "pair_name": "Landsat 5 TM -> OLI (via L7)", "overlap_period": "2000-2011", "bridge_via": "l7"},
            {"pair_group": "S2_B8A_vs_OLI", "param_key": "s2", "pair_name": "Sentinel-2 MSI (B8A) -> OLI", "overlap_period": "2019-2025", "bridge_via": None},
        ]

    summary_df, params = calibrate_cascade_from_pairs(pairs_df, cascade_specs)
    if args.output_summary_csv:
        args.output_summary_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(args.output_summary_csv, index=False, encoding="utf-8-sig")
    if args.output_params_json:
        args.output_params_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_params_json.write_text(json.dumps(params, indent=2), encoding="utf-8")

    print(json.dumps({"status": "OK", "summary_rows": int(len(summary_df)), "params": params}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
