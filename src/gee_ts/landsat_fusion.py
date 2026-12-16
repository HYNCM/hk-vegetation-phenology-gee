"""Landsat (5/7/8/9) 与 Sentinel-2 跨代 RMA 校准融合、分片 computePixels、导数物候与地形校正实验模块。"""

from __future__ import annotations

import calendar
import io
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import norm
from shapely import contains_xy

from gee_ts.config import load_settings
from gee_ts.roi import VEG_CLASS_MAP

if TYPE_CHECKING:
    import ee

# 香港统一 60m 仿射投影网格参数（EPSG:32650）
HK_CRS = "EPSG:32650"
HK_SCALE = 60.0
HK_X0 = 174000.0
HK_Y0 = 2497920.0
HK_WIDTH = 1050
HK_HEIGHT = 760

# 默认未校准基准参数（实际运行时由本地重叠期分位数 RMA 动态标定覆盖）
DEFAULT_RMA_CALIB_PARAMS: dict[str, float] = {
    "l5_scale": 1.0,
    "l5_offset": 0.0,
    "l7_scale": 1.0,
    "l7_offset": 0.0,
    "s2_scale": 1.0,
    "s2_offset": 0.0,
}


def fit_rma_linear(src_vals: np.ndarray, ref_vals: np.ndarray) -> tuple[float, float]:
    """基于 Reduced Major Axis (RMA) 正交几何平均回归拟合 ref = slope * src + intercept。

    RMA 对样本振幅标准差进行比例缩放并对齐均值，保留真实季节振幅动态并避免 OLS 衰减偏倚。
    """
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


def _run_ee_with_retry(ee_obj, label: str, max_attempts: int = 5):
    """对 GEE .getInfo() 调用执行带退避等待的限流与超时重试。"""
    import ee

    for attempt in range(max_attempts):
        try:
            return ee_obj.getInfo()
        except ee.EEException as exc:
            msg = str(exc)
            if "Too many concurrent" in msg or "429" in msg or "timed out" in msg.lower():
                wait_sec = 5 * (attempt + 1)
                print(f"    [限流/超时重试] {label} 等待 {wait_sec}s 后重试（第 {attempt + 1}/{max_attempts} 次）...", flush=True)
                time.sleep(wait_sec)
            else:
                raise
    raise RuntimeError(f"{label} 在 {max_attempts} 次重试后仍未能完成 GEE 请求。")


def _compute_evi_from_bands(
    blue: "ee.Image",
    red: "ee.Image",
    nir: "ee.Image",
    clear_mask: "ee.Image",
    time_src: "ee.Image",
    evi_scale: float = 1.0,
    evi_offset: float = 0.0,
) -> "ee.Image":
    """基于原生 C2/L2A 反射率计算 EVI 并施加一阶线性 RMA 校准变换 (scale * EVI + offset)。"""
    import ee

    valid_sr = (
        blue.gt(0.0).And(blue.lt(1.0))
        .And(red.gt(0.0)).And(red.lt(1.0))
        .And(nir.gt(0.0)).And(nir.lt(1.0))
    )
    evi_raw = (
        nir.subtract(red)
        .divide(nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0))
        .multiply(2.5)
    )
    evi = evi_raw.multiply(float(evi_scale)).add(float(evi_offset)).rename("EVI")
    evi = evi.updateMask(clear_mask.And(valid_sr).And(evi.gte(-0.2)).And(evi.lte(1.0)))
    return ee.Image(evi.toFloat().copyProperties(time_src, ["system:time_start"]))


def get_harmonized_oli_evi_collection(
    roi: "ee.Geometry",
    start_date: str,
    end_date: str,
    sensor_mode: str = "fused",
    calib_params: Optional[dict[str, float]] = None,
    cs_threshold: float = 0.60,
    s2_nir_band: str = "B8A",
) -> "ee.ImageCollection":
    """构建以 Landsat 8/9 OLI C2 为基准、经一阶 RMA 校准的跨代 EVI 影像集合。

    说明：不使用针对 Collection 1 / HLS 的外部通带系数，各代传感器均直接计算原生 EVI 后
    应用本地重叠期标定的一阶线性系数 (L5/L7/S2_B8A -> OLI)。
    """
    import ee

    mode = sensor_mode.lower()
    if mode not in {"fused", "landsat", "l5", "l7", "oli", "s2"}:
        raise ValueError(f"不支持的 sensor_mode: {sensor_mode}")

    p = {**DEFAULT_RMA_CALIB_PARAMS, **(calib_params or {})}

    def _landsat_qa_mask(img: ee.Image) -> ee.Image:
        qa = img.select("QA_PIXEL")
        radsat = img.select("QA_RADSAT")
        return qa.bitwiseAnd(63).eq(0).And(radsat.eq(0))

    def _map_l5(img: ee.Image) -> ee.Image:
        clear = _landsat_qa_mask(img)
        blue = img.select("SR_B1").multiply(0.0000275).add(-0.2)
        red = img.select("SR_B3").multiply(0.0000275).add(-0.2)
        nir = img.select("SR_B4").multiply(0.0000275).add(-0.2)
        return _compute_evi_from_bands(
            blue, red, nir, clear, img, evi_scale=p["l5_scale"], evi_offset=p["l5_offset"]
        )

    def _map_l7(img: ee.Image) -> ee.Image:
        clear = _landsat_qa_mask(img)
        blue = img.select("SR_B1").multiply(0.0000275).add(-0.2)
        red = img.select("SR_B3").multiply(0.0000275).add(-0.2)
        nir = img.select("SR_B4").multiply(0.0000275).add(-0.2)
        return _compute_evi_from_bands(
            blue, red, nir, clear, img, evi_scale=p["l7_scale"], evi_offset=p["l7_offset"]
        )

    def _map_oli(img: ee.Image) -> ee.Image:
        clear = _landsat_qa_mask(img)
        blue = img.select("SR_B2").multiply(0.0000275).add(-0.2)
        red = img.select("SR_B4").multiply(0.0000275).add(-0.2)
        nir = img.select("SR_B5").multiply(0.0000275).add(-0.2)
        return _compute_evi_from_bands(blue, red, nir, clear, img, evi_scale=1.0, evi_offset=0.0)

    def _map_s2(img: ee.Image) -> ee.Image:
        clear = img.select("cs_cdf").gte(cs_threshold)
        blue = img.select("B2").divide(10000.0)
        red = img.select("B4").divide(10000.0)
        nir = img.select(s2_nir_band).divide(10000.0)
        return _compute_evi_from_bands(
            blue, red, nir, clear, img, evi_scale=p["s2_scale"], evi_offset=p["s2_offset"]
        )

    cols: list[ee.ImageCollection] = []

    if mode in {"fused", "landsat", "l5"}:
        l5 = (
            ee.ImageCollection("LANDSAT/LT05/C02/T1_L2")
            .filterBounds(roi)
            .filterDate(start_date, end_date)
            .map(_map_l5)
        )
        cols.append(l5)

    if mode in {"fused", "landsat", "l7"}:
        # 严格将 Landsat 7 截断至 2021-12-31，规避 2022 年起轨道漂移引起的太阳高度角畸变
        l7 = (
            ee.ImageCollection("LANDSAT/LE07/C02/T1_L2")
            .filterBounds(roi)
            .filterDate(start_date, end_date)
            .filterDate("1999-01-01", "2022-01-01")
            .map(_map_l7)
        )
        cols.append(l7)

    if mode in {"fused", "landsat", "oli"}:
        l8 = (
            ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
            .filterBounds(roi)
            .filterDate(start_date, end_date)
            .map(_map_oli)
        )
        l9 = (
            ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
            .filterBounds(roi)
            .filterDate(start_date, end_date)
            .map(_map_oli)
        )
        cols.extend([l8, l9])

    if mode in {"fused", "s2"}:
        s2_sr = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi)
            .filterDate(start_date, end_date)
            .filterDate("2019-01-01", "2030-01-01")
        )
        cs_plus = (
            ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
            .filterBounds(roi)
            .filterDate(start_date, end_date)
            .filterDate("2019-01-01", "2030-01-01")
        )
        s2_linked = s2_sr.linkCollection(cs_plus, ["cs_cdf"]).map(_map_s2)
        cols.append(s2_linked)

    merged = cols[0]
    for c in cols[1:]:
        merged = merged.merge(c)
    return merged


def fetch_ee_grid_tiled(
    image: "ee.Image",
    bands: list[str],
    nx: int = 2,
    ny: int = 2,
    max_workers: int = 4,
    scale: float = HK_SCALE,
    width: int = HK_WIDTH,
    height: int = HK_HEIGHT,
) -> dict[str, np.ndarray]:
    """按 ny×nx 子瓦片并发调用 ee.data.computePixels 下载完整栅格数组，规避内存与超时限制。"""
    import ee

    target_img = image.select(bands).toFloat()
    x_splits = np.array_split(np.arange(width), nx)
    y_splits = np.array_split(np.arange(height), ny)

    def _fetch_one(ix: int, iy: int) -> tuple[int, int, np.ndarray]:
        xs, ys = x_splits[ix], y_splits[iy]
        x_off, y_off = int(xs[0]), int(ys[0])
        tw, th = int(len(xs)), int(len(ys))
        tile_grid = {
            "dimensions": {"width": tw, "height": th},
            "affineTransform": {
                "scaleX": float(scale),
                "shearX": 0.0,
                "translateX": HK_X0 + x_off * float(scale),
                "shearY": 0.0,
                "scaleY": -float(scale),
                "translateY": HK_Y0 - y_off * float(scale),
            },
            "crsCode": HK_CRS,
        }
        last_exc: Exception | None = None
        for attempt in range(5):
            try:
                raw_bytes = ee.data.computePixels(
                    {"expression": target_img, "fileFormat": "NPY", "grid": tile_grid}
                )
                arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
                return iy, ix, arr
            except Exception as exc:
                last_exc = exc
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"computePixels 子瓦片 ({iy},{ix}) 下载波段 {bands} 失败：{last_exc}")

    tasks = [(ix, iy) for iy in range(ny) for ix in range(nx)]
    tile_map: dict[tuple[int, int], np.ndarray] = {}
    try:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            for iy, ix, arr in pool.map(lambda p: _fetch_one(p[0], p[1]), tasks):
                tile_map[(iy, ix)] = arr
    except Exception as exc:
        if "User memory limit exceeded" in str(exc) and nx < 4:
            print(f"    [分片降级] {nx}×{ny} 触发内存上限，自动改用 4×2 细瓦片重试 {bands}...", flush=True)
            return fetch_ee_grid_tiled(
                image, bands, nx=4, ny=2, max_workers=max_workers, scale=scale, width=width, height=height
            )
        raise

    rows_merged = [np.hstack([tile_map[(iy, ix)] for ix in range(nx)]) for iy in range(ny)]
    full_arr = np.vstack(rows_merged)

    out: dict[str, np.ndarray] = {}
    if full_arr.dtype.names:
        for b in bands:
            out[b] = full_arr[b].astype(np.float32)
    else:
        out[bands[0]] = full_arr.astype(np.float32)
    return out


def _extract_quantile_pairs_240m(
    bbox: "ee.Geometry",
    lt_240m: np.ndarray,
    src_mode: str,
    ref_mode: str,
    start_year: int,
    end_year: int,
    pair_group: str,
    s2_nir_band: str = "B8A",
) -> pd.DataFrame:
    """利用 240m 对齐网格按年提取双月窗口共有效像元的五分位数 (P10/P25/P50/P75/P90) 配对样本。"""
    import ee

    quantiles = [10, 25, 50, 75, 90]
    dummy = ee.ImageCollection([ee.Image.constant(0).selfMask().rename("EVI").toFloat()])
    rows: list[dict] = []

    for yr in range(start_year, end_year + 1):
        src_col = get_harmonized_oli_evi_collection(
            bbox, f"{yr}-01-01", f"{yr + 1}-01-01", sensor_mode=src_mode, calib_params=None, s2_nir_band=s2_nir_band
        )
        ref_col = get_harmonized_oli_evi_collection(
            bbox, f"{yr}-01-01", f"{yr + 1}-01-01", sensor_mode=ref_mode, calib_params=None
        )
        imgs: list[ee.Image] = []
        bnames: list[str] = []
        wins: list[tuple[int, str, str]] = []
        for m1 in (1, 3, 5, 7, 9, 11):
            ws = f"{yr}-{m1:02d}-01"
            we = f"{yr + 1}-01-01" if m1 == 11 else f"{yr}-{m1 + 2:02d}-01"
            b_src, b_ref = f"M{m1:02d}_src", f"M{m1:02d}_ref"
            imgs.append(src_col.filterDate(ws, we).merge(dummy).median().select("EVI").unmask(-9999.0).toFloat().rename(b_src))
            imgs.append(ref_col.filterDate(ws, we).merge(dummy).median().select("EVI").unmask(-9999.0).toFloat().rename(b_ref))
            bnames.extend([b_src, b_ref])
            wins.append((m1, b_src, b_ref))

        fetched = fetch_ee_grid_tiled(
            ee.Image.cat(imgs), bnames, nx=1, ny=1, max_workers=1, scale=240.0, width=262, height=190
        )
        for m1, b_src, b_ref in wins:
            a_src = fetched[b_src]
            a_ref = fetched[b_ref]
            ok = lt_240m & (a_src > -900.0) & (a_ref > -900.0) & np.isfinite(a_src) & np.isfinite(a_ref)
            n_ok = int(np.sum(ok))
            if n_ok < 80:
                continue
            q_src = np.percentile(a_src[ok], quantiles)
            q_ref = np.percentile(a_ref[ok], quantiles)
            for q_pct, sv, rv in zip(quantiles, q_src, q_ref):
                rows.append(
                    {
                        "pair_group": pair_group,
                        "year": yr,
                        "bimonth": f"{yr}-M{m1:02d}",
                        "quantile": int(q_pct),
                        "n_common_pixels": n_ok,
                        "src_evi": round(float(sv), 5),
                        "ref_evi": round(float(rv), 5),
                    }
                )
        print(f"  -> [{pair_group}] {yr} 年分位数配对提取完成（累计样本 {len(rows)} 条）", flush=True)

    return pd.DataFrame(rows)


def evaluate_rma_loyo_cv(
    src_vals: np.ndarray,
    ref_vals: np.ndarray,
    years: np.ndarray,
) -> dict[str, float]:
    """对跨传感器分位数配对执行按年留一交叉验证（LOYO-CV），评估样本外泛化误差与振幅比稳定性。"""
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


def _evaluate_calib_stages(
    src_vals: np.ndarray,
    ref_vals: np.ndarray,
    pair_name: str,
    overlap_span: str,
    years: Optional[np.ndarray] = None,
) -> tuple[list[dict], float, float]:
    """分别计算 Raw、仅零阶平移、一阶 RMA 拟合及样本外 LOYO-CV 的 MBE、中值偏差、RMSE、r 与标准差比。"""
    src = np.asarray(src_vals, dtype=np.float64)
    ref = np.asarray(ref_vals, dtype=np.float64)
    zero_shift = float(np.median(ref - src))
    slope, intercept = fit_rma_linear(src, ref)

    if not (0.65 <= slope <= 1.45):
        raise RuntimeError(f"跨代 RMA 校准斜率异常（{pair_name}: slope={slope:.4f} 超出 [0.65, 1.45]），触发重新规划检查！")

    stages = [
        ("1_校准前 (Raw)", src, 1.0, 0.0),
        ("2_仅零阶平移 (Offset-Only)", src + zero_shift, 1.0, zero_shift),
        ("3_一阶RMA校准 (Slope+Intercept)", slope * src + intercept, slope, intercept),
    ]
    rows: list[dict] = []
    ref_sd = float(np.std(ref, ddof=1))
    for st_lbl, pred, sc_v, off_v in stages:
        diff = pred - ref
        mbe = float(np.mean(diff))
        med_b = float(np.median(diff))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        r_v = float(np.corrcoef(ref, pred)[0, 1]) if len(ref) >= 3 else np.nan
        sd_ratio = float(np.std(pred, ddof=1) / max(ref_sd, 1e-9))
        rows.append(
            {
                "sensor_pair": pair_name,
                "overlap_period": overlap_span,
                "calibration_stage": st_lbl,
                "n_quantile_pairs": int(len(ref)),
                "mbe_vs_ref": round(mbe, 5),
                "median_bias_vs_ref": round(med_b, 5),
                "rmse_vs_ref": round(rmse, 5),
                "pearson_r": round(r_v, 4) if not np.isnan(r_v) else np.nan,
                "sd_ratio_pred_to_ref": round(sd_ratio, 4),
                "rma_slope": round(sc_v, 5),
                "rma_intercept": round(off_v, 5),
            }
        )

    if years is not None:
        cv = evaluate_rma_loyo_cv(src, ref, years)
        if not np.isnan(cv["cv_rmse"]):
            rows.append(
                {
                    "sensor_pair": pair_name,
                    "overlap_period": overlap_span,
                    "calibration_stage": "4_样本外LOYO交叉验证 (LOYO-CV RMA)",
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


def calibrate_cross_sensor_rma_hk(
    roi: "ee.Geometry",
    static_grid: dict[str, np.ndarray],
    checkpoint_pairs_csv: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """在香港长期稳定植被区执行原生 C2/Sen2Cor 级联一阶 RMA 光谱校准。

    级联标定顺序：
    1) 2013-2021：Landsat 7 ETM+ C2 -> Landsat 8 OLI C2；
    2) 2000-2011：Landsat 5 TM C2 -> 已映射至 OLI 标尺的 Landsat 7 ETM+；
    3) 2019-2025：Sentinel-2 MSI (窄波段 B8A, Sen2Cor) -> Landsat 8/9 OLI C2。
    """
    lt_240m = (static_grid["lt_mask"][:760, :1048].reshape(190, 4, 262, 4).mean(axis=(1, 3)) >= 0.5)
    bbox = roi.bounds()

    if checkpoint_pairs_csv and checkpoint_pairs_csv.exists():
        pairs_df = pd.read_csv(checkpoint_pairs_csv)
    else:
        print("[跨代 RMA 校准 1/3] 提取 2013-2021 重叠期 Landsat 7 ETM+ vs Landsat 8 OLI 五分位数...", flush=True)
        df_l7 = _extract_quantile_pairs_240m(bbox, lt_240m, "l7", "oli", 2013, 2021, "L7_vs_OLI")
        print("[跨代 RMA 校准 2/3] 提取 2000-2011 重叠期 Landsat 5 TM vs Landsat 7 ETM+ 五分位数...", flush=True)
        df_l5 = _extract_quantile_pairs_240m(bbox, lt_240m, "l5", "l7", 2000, 2011, "L5_vs_L7")
        print("[跨代 RMA 校准 3/3] 提取 2019-2025 重叠期 Sentinel-2 (B8A) vs Landsat 8/9 OLI 五分位数...", flush=True)
        df_s2 = _extract_quantile_pairs_240m(bbox, lt_240m, "s2", "oli", 2019, 2025, "S2_B8A_vs_OLI", s2_nir_band="B8A")

        pairs_df = pd.concat([df_l7, df_l5, df_s2], ignore_index=True)
        if checkpoint_pairs_csv and not pairs_df.empty:
            checkpoint_pairs_csv.parent.mkdir(parents=True, exist_ok=True)
            pairs_df.to_csv(checkpoint_pairs_csv, index=False, encoding="utf-8-sig")

    sub_l7 = pairs_df.loc[pairs_df["pair_group"] == "L7_vs_OLI"].copy()
    sub_l5 = pairs_df.loc[pairs_df["pair_group"] == "L5_vs_L7"].copy()
    sub_s2 = pairs_df.loc[pairs_df["pair_group"] == "S2_B8A_vs_OLI"].copy()

    # 1) 标定 L7 -> OLI
    rows_l7, l7_sc, l7_off = _evaluate_calib_stages(
        sub_l7["src_evi"].to_numpy(),
        sub_l7["ref_evi"].to_numpy(),
        "Landsat 7 ETM+ -> OLI",
        "2013-2021",
        years=sub_l7["year"].to_numpy() if "year" in sub_l7.columns else None,
    )
    # 2) 将 2000-2011 的 L7 映射至 OLI 基准，标定 L5 -> OLI
    l7_as_oli = l7_sc * sub_l5["ref_evi"].to_numpy(float) + l7_off
    rows_l5, l5_sc, l5_off = _evaluate_calib_stages(
        sub_l5["src_evi"].to_numpy(),
        l7_as_oli,
        "Landsat 5 TM -> OLI (经L7桥接)",
        "2000-2011",
        years=sub_l5["year"].to_numpy() if "year" in sub_l5.columns else None,
    )
    # 3) 标定 S2 (B8A) -> OLI
    rows_s2, s2_sc, s2_off = _evaluate_calib_stages(
        sub_s2["src_evi"].to_numpy(),
        sub_s2["ref_evi"].to_numpy(),
        "Sentinel-2 MSI (B8A) -> OLI",
        "2019-2025",
        years=sub_s2["year"].to_numpy() if "year" in sub_s2.columns else None,
    )

    summary_df = pd.DataFrame(rows_l7 + rows_l5 + rows_s2)
    calib_params = {
        "l5_scale": l5_sc,
        "l5_offset": l5_off,
        "l7_scale": l7_sc,
        "l7_offset": l7_off,
        "s2_scale": s2_sc,
        "s2_offset": s2_off,
    }
    return summary_df, pairs_df, calib_params


def download_hk_static_grid(
    geojson_path: Path,
    cache_dir: Path,
    existing_cube_npz: Optional[Path] = None,
) -> dict[str, np.ndarray]:
    """加载或分步无裁剪下载香港 60m 五重长期稳定自然植被静态掩膜与地形网格。"""
    import ee
    from gee_ts.roi import _load_hansen_gfc_image

    cache_dir.mkdir(parents=True, exist_ok=True)
    static_npz = cache_dir / "static_grid.npz"
    if static_npz.exists():
        with np.load(static_npz) as zf:
            return {k: zf[k] for k in zf.files}

    # 若已有归档的 60m 立方体，直接复用其静态掩膜、DEM 与投影坐标网格（0 次 GEE 请求）
    static_keys = ["lc", "lt_mask", "elev", "slope", "aspect", "x", "y"]
    if existing_cube_npz is not None and existing_cube_npz.exists():
        with np.load(existing_cube_npz) as zf:
            if all(f"static_{k}" in zf.files for k in static_keys):
                grid = {k: zf[f"static_{k}"] for k in static_keys}
                np.savez_compressed(static_npz, **grid)
                return grid

    cols = np.arange(HK_WIDTH, dtype=np.float64)
    rows = np.arange(HK_HEIGHT, dtype=np.float64)
    x_vec = HK_X0 + (cols + 0.5) * HK_SCALE
    y_vec = HK_Y0 - (rows + 0.5) * HK_SCALE
    x_grid, y_grid = np.meshgrid(x_vec, y_vec)

    hk_gdf = gpd.read_file(geojson_path)
    if hk_gdf.crs is None or hk_gdf.crs.to_epsg() != 4326:
        hk_gdf = hk_gdf.set_crs(epsg=4326) if hk_gdf.crs is None else hk_gdf.to_crs(epsg=4326)
    hk_utm = hk_gdf.to_crs(epsg=32650)
    union_geom = hk_utm.geometry.union_all()
    roi_mask = contains_xy(union_geom, x_grid, y_grid)

    bbox = ee.Geometry.Rectangle([113.80, 22.12, 114.48, 22.58])

    base_npz = cache_dir / "static_base.npz"
    if base_npz.exists():
        with np.load(base_npz) as zf:
            base = {k: zf[k] for k in zf.files}
    else:
        print("  [静态网格 1/3] 正在下载 WorldCover / Hansen / JRC / DEM 基础图层...", flush=True)
        wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").unmask(0).toFloat().rename("lc")
        hansen = _load_hansen_gfc_image()
        jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).toFloat().rename("jrc")
        dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
        base_img = ee.Image.cat(
            [
                wc,
                hansen.select("loss").unmask(0).toFloat().rename("loss"),
                hansen.select("datamask").unmask(1).toFloat().rename("datamask"),
                jrc,
                dem.unmask(-9999.0).toFloat().rename("elev"),
                ee.Terrain.slope(dem).unmask(-9999.0).toFloat().rename("slope"),
                ee.Terrain.aspect(dem).unmask(-9999.0).toFloat().rename("aspect"),
            ]
        )
        base = fetch_ee_grid_tiled(base_img, ["lc", "loss", "datamask", "jrc", "elev", "slope", "aspect"], nx=2, ny=2)
        np.savez_compressed(base_npz, **base)

    early_npz = cache_dir / "static_early_ndvi.npz"
    if early_npz.exists():
        with np.load(early_npz) as zf:
            early_ndvi = zf["early_ndvi"]
    else:
        print("  [静态网格 2/3] 正在下载 2000-2003 早期 Landsat 5/7 生长季基线 NDVI...", flush=True)

        def _l57_ndvi(img: ee.Image) -> ee.Image:
            qa = img.select("QA_PIXEL")
            clear = qa.bitwiseAnd(63).eq(0).And(img.select("QA_RADSAT").eq(0))
            red = img.select("SR_B3").multiply(0.0000275).add(-0.2)
            nir = img.select("SR_B4").multiply(0.0000275).add(-0.2)
            ok = red.gt(0.0).And(red.lt(1.0)).And(nir.gt(0.0)).And(nir.lt(1.0))
            ndvi = nir.subtract(red).divide(nir.add(red).max(1e-5)).rename("NDVI")
            return ee.Image(ndvi.updateMask(clear.And(ok)).toFloat())

        l57 = (
            ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterBounds(bbox)
            .merge(ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").filterBounds(bbox))
            .filter(ee.Filter.calendarRange(5, 10, "month"))
        )
        e02 = l57.filterDate("2000-01-01", "2003-01-01").map(_l57_ndvi).median().unmask(-9999.0).toFloat().rename("e02")
        e03 = l57.filterDate("2000-01-01", "2004-01-01").map(_l57_ndvi).median().unmask(-9999.0).toFloat().rename("e03")
        early_res = fetch_ee_grid_tiled(ee.Image.cat([e02, e03]), ["e02", "e03"], nx=2, ny=2)
        early_ndvi = np.where(early_res["e02"] > -900.0, early_res["e02"], early_res["e03"]).astype(np.float32)
        np.savez_compressed(early_npz, early_ndvi=early_ndvi)

    obs_sum = np.zeros((HK_HEIGHT, HK_WIDTH), dtype=np.float32)
    veg_sum = np.zeros((HK_HEIGHT, HK_WIDTH), dtype=np.float32)
    disturb_sum = np.zeros((HK_HEIGHT, HK_WIDTH), dtype=np.float32)
    dw_col = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(bbox).select("label")

    for yr in range(2016, 2026):
        dw_path = cache_dir / f"dw_{yr}.npy"
        if dw_path.exists():
            dw_arr = np.load(dw_path)
        else:
            print(f"  [静态网格 3/3] 正在下载 {yr} 年 Dynamic World 众数...", flush=True)
            dummy_dw = ee.ImageCollection([ee.Image.constant(0).selfMask().rename("label").toUint8()])
            dw_img = (
                dw_col.filterDate(f"{yr}-01-01", f"{yr + 1}-01-01")
                .merge(dummy_dw)
                .mode()
                .unmask(-1.0)
                .toFloat()
                .rename("dw")
            )
            dw_arr = np.rint(fetch_ee_grid_tiled(dw_img, ["dw"], nx=2, ny=2)["dw"]).astype(np.int16)
            np.save(dw_path, dw_arr)

        has_obs = dw_arr >= 0
        obs_sum += has_obs.astype(np.float32)
        veg_sum += np.isin(dw_arr, [1, 2, 3, 5]).astype(np.float32)
        disturb_sum += np.isin(dw_arr, [6, 7]).astype(np.float32)

    wc_lc = np.rint(base["lc"]).astype(np.int32)
    wc_veg = roi_mask & np.isin(wc_lc, [10, 20, 30, 95])
    no_loss = (np.rint(base["loss"]) == 0) & (np.rint(base["datamask"]) == 1)
    not_water = (base["jrc"] < 20.0) | (wc_lc == 95)
    early_ok = (early_ndvi > -900.0) & ((early_ndvi >= 0.35) | ((wc_lc == 95) & (early_ndvi >= 0.25)))
    dw_ok = (obs_sum >= 5.0) & ((veg_sum / np.maximum(obs_sum, 1.0)) >= 0.85) & (disturb_sum == 0.0)

    lt_bool = wc_veg & no_loss & not_water & early_ok & dw_ok
    static_grid = {
        "lc": np.where(lt_bool, wc_lc, 0).astype(np.float32),
        "lt_mask": lt_bool.astype(np.float32),
        "elev": np.where(roi_mask, base["elev"], -9999.0).astype(np.float32),
        "slope": np.where(roi_mask, base["slope"], -9999.0).astype(np.float32),
        "aspect": np.where(roi_mask, base["aspect"], -9999.0).astype(np.float32),
        "x": x_grid.astype(np.float32),
        "y": y_grid.astype(np.float32),
    }
    np.savez_compressed(static_npz, **static_grid)
    return static_grid


def _build_year_halfmonths(year: int) -> list[dict[str, object]]:
    """生成指定年份 24 个标准半月窗口定义（H01..H24）。"""
    wins: list[dict[str, object]] = []
    idx = 1
    for m in range(1, 13):
        last_day = calendar.monthrange(year, m)[1]
        m_str = f"{m:02d}"
        wins.append(
            {
                "bname": f"H{idx:02d}", "slot": idx - 1, "month": m,
                "start": f"{year}-{m_str}-01", "end": f"{year}-{m_str}-16", "center": f"{year}-{m_str}-08",
            }
        )
        idx += 1
        c2_day = 16 + (last_day - 16) // 2
        wins.append(
            {
                "bname": f"H{idx:02d}", "slot": idx - 1, "month": m,
                "start": f"{year}-{m_str}-16",
                "end": f"{year + 1}-01-01" if m == 12 else f"{year}-{m + 1:02d}-01",
                "center": f"{year}-{m_str}-{c2_day:02d}",
            }
        )
        idx += 1
    return wins


def _download_collection_halfmonths(
    col: "ee.ImageCollection",
    year: int,
    slot_range: tuple[int, int],
    label: str,
    cache_path: Path,
) -> np.ndarray:
    """将任意 EVI ImageCollection 按指定半月槽位下载至本地并缓存为 float32 (24, H, W) 数组。"""
    import ee

    if cache_path.exists():
        with np.load(cache_path) as zf:
            return zf["hm_evi"]

    all_wins = _build_year_halfmonths(year)
    sel_wins = [w for w in all_wins if slot_range[0] <= int(w["slot"]) < slot_range[1]]
    print(f"  [{label}] 正在通过分片 computePixels 拉取 {year} 年 {len(sel_wins)} 期半月 EVI...", flush=True)

    dummy = ee.ImageCollection([ee.Image.constant(0).selfMask().rename("EVI").toFloat()])
    cube = np.full((24, HK_HEIGHT, HK_WIDTH), -9999.0, dtype=np.float32)

    for i in range(0, len(sel_wins), 12):
        sub_wins = sel_wins[i : i + 12]
        band_imgs, band_names = [], []
        for w in sub_wins:
            bn = str(w["bname"])
            band_names.append(bn)
            band_imgs.append(
                col.filterDate(str(w["start"]), str(w["end"]))
                .merge(dummy)
                .median()
                .select("EVI")
                .unmask(-9999.0)
                .toFloat()
                .rename(bn)
            )
        fetched = fetch_ee_grid_tiled(ee.Image.cat(band_imgs), band_names, nx=2, ny=2)
        for w in sub_wins:
            cube[int(w["slot"])] = fetched[str(w["bname"])]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, hm_evi=cube)
    return cube


def download_halfmonth_evi_archive(
    start_year: int,
    end_year: int,
    calib_params: dict[str, float],
    cache_dir: Path,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """下载经一阶 RMA 校准的 1999-2026 年 60m 半月 EVI 栅格，并构建等密度消融轨。

    Returns:
        (fused_hm, landsat_hm, eq_density_hm):
        其中 eq_density_hm 在 2019-2026 年强制仅保留 Pure_Landsat 同期有效的半月栅格，
        用于严格剥离 Sentinel-2 高频采样密度引入的物候期表观偏移。
    """
    import ee

    bbox = ee.Geometry.Rectangle([113.80, 22.12, 114.48, 22.58])
    landsat_hm: dict[int, np.ndarray] = {}
    fused_hm: dict[int, np.ndarray] = {}
    eq_density_hm: dict[int, np.ndarray] = {}

    for yr in range(start_year - 1, end_year + 2):
        slots = (20, 24) if yr == start_year - 1 else ((0, 4) if yr == end_year + 1 else (0, 24))
        yr_wins = [w for w in _build_year_halfmonths(yr) if slots[0] <= int(w["slot"]) < slots[1]]
        ys, ye = str(yr_wins[0]["start"]), str(yr_wins[-1]["end"])

        ls_col = get_harmonized_oli_evi_collection(
            bbox, ys, ye, sensor_mode="landsat", calib_params=calib_params
        )
        landsat_hm[yr] = _download_collection_halfmonths(
            ls_col, yr, slots, "landsat_rma", cache_dir / f"hm_landsat_rma_{yr}.npz"
        )

        if yr < 2019:
            fused_hm[yr] = landsat_hm[yr]
            eq_density_hm[yr] = landsat_hm[yr]
        else:
            fs_col = get_harmonized_oli_evi_collection(
                bbox, ys, ye, sensor_mode="fused", calib_params=calib_params
            )
            fused_hm[yr] = _download_collection_halfmonths(
                fs_col, yr, slots, "fused_rma", cache_dir / f"hm_fused_rma_{yr}.npz"
            )
            # 等密度消融轨：仅在 Landsat 同期也存在有效观测的半月窗保留融合 EVI 值
            ls_valid = landsat_hm[yr] > -900.0
            eq_density_hm[yr] = np.where(ls_valid, fused_hm[yr], -9999.0).astype(np.float32)

    return fused_hm, landsat_hm, eq_density_hm


def fit_cross_year_harmonic_local(
    hm_by_year: dict[int, np.ndarray],
    year: int,
    valid_mask: np.ndarray,
    batch_pixels: int = 20000,
) -> dict[str, np.ndarray]:
    """在本地 NumPy 中对跨年 32 期半月 EVI 执行向量化自适应 2/1 阶谐波回归。"""
    h, w = valid_mask.shape
    out_names = ["constant", "cos1", "sin1", "cos2", "sin2", "fit_R2", "fit_order", "n_win", "n_clear_obs"]
    coefs = {k: np.full((h, w), -9999.0, dtype=np.float32) for k in out_names}

    win_meta = _build_year_halfmonths(year - 1)[20:24] + _build_year_halfmonths(year) + _build_year_halfmonths(year + 1)[0:4]
    stack_32 = np.concatenate(
        [hm_by_year[year - 1][20:24], hm_by_year[year], hm_by_year[year + 1][0:4]], axis=0
    )

    jan1_target = pd.Timestamp(f"{year}-01-01")
    rel_days = np.array(
        [(pd.Timestamp(str(wm["center"])) - jan1_target).days for wm in win_meta], dtype=np.float64
    )
    omega = 2.0 * np.pi * (rel_days / 365.25)
    x2 = np.column_stack(
        [np.ones_like(omega), np.cos(omega), np.sin(omega), np.cos(2.0 * omega), np.sin(2.0 * omega)]
    )
    x1 = x2[:, :3]

    in_yr = np.zeros(32, dtype=bool)
    in_yr[4:28] = True
    months = np.array([int(wm["month"]) for wm in win_meta])
    is_s1 = (months <= 3) | (months >= 11)
    is_s2 = (months >= 4) & (months <= 7)
    is_s3 = (months >= 8) & (months <= 10)

    n_pix = int(np.sum(valid_mask))
    if n_pix == 0:
        return coefs

    y_all = stack_32[:, valid_mask].astype(np.float64)
    c0_v = np.full(n_pix, -9999.0, dtype=np.float32)
    c1_v = np.full(n_pix, -9999.0, dtype=np.float32)
    s1_v = np.full(n_pix, -9999.0, dtype=np.float32)
    c2_v = np.full(n_pix, -9999.0, dtype=np.float32)
    s2_v = np.full(n_pix, -9999.0, dtype=np.float32)
    r2_v = np.full(n_pix, -9999.0, dtype=np.float32)
    ord_v = np.full(n_pix, -9999.0, dtype=np.float32)
    nw_v = np.full(n_pix, -9999.0, dtype=np.float32)
    nc_v = np.full(n_pix, -9999.0, dtype=np.float32)

    reg_eye2 = 1e-7 * np.eye(5, dtype=np.float64)
    reg_eye1 = 1e-7 * np.eye(3, dtype=np.float64)

    for start in range(0, n_pix, batch_pixels):
        end = min(start + batch_pixels, n_pix)
        yb = y_all[:, start:end]
        wb = (yb > -900.0) & np.isfinite(yb)
        wf = wb.astype(np.float64)
        y_clean = np.where(wb, yb, 0.0)

        n_win = np.sum(wf, axis=0)
        n_clr = np.sum(wf[in_yr, :], axis=0)
        n_seas = (
            (np.sum(wf[is_s1, :], axis=0) > 0).astype(int)
            + (np.sum(wf[is_s2, :], axis=0) > 0).astype(int)
            + (np.sum(wf[is_s3, :], axis=0) > 0).astype(int)
        )

        use2 = (n_win >= 10) & (n_seas >= 3)
        use1 = (~use2) & (n_win >= 6) & (n_seas >= 2)
        keep = use2 | use1
        if not np.any(keep):
            continue

        a2 = np.einsum("nk,ni,nj->kij", wf, x2, x2) + reg_eye2
        b2 = np.einsum("nk,nk,ni->ki", wf, y_clean, x2)
        beta2 = np.linalg.solve(a2, b2[..., None])[..., 0]

        a1 = np.einsum("nk,ni,nj->kij", wf, x1, x1) + reg_eye1
        b1 = np.einsum("nk,nk,ni->ki", wf, y_clean, x1)
        beta1 = np.linalg.solve(a1, b1[..., None])[..., 0]

        y_mean = np.sum(wf * y_clean, axis=0) / np.maximum(n_win, 1.0)
        ss_tot = np.sum(wf * (y_clean - y_mean[None, :]) ** 2, axis=0)
        ss_res2 = np.sum(wf * (y_clean - (x2 @ beta2.T)) ** 2, axis=0)
        ss_res1 = np.sum(wf * (y_clean - (x1 @ beta1.T)) ** 2, axis=0)
        r2_2 = np.clip(1.0 - ss_res2 / np.maximum(ss_tot, 1e-8), 0.0, 1.0)
        r2_1 = np.clip(1.0 - ss_res1 / np.maximum(ss_tot, 1e-8), 0.0, 1.0)

        sl = slice(start, end)
        c0_v[sl] = np.where(keep, np.where(use2, beta2[:, 0], beta1[:, 0]), -9999.0).astype(np.float32)
        c1_v[sl] = np.where(keep, np.where(use2, beta2[:, 1], beta1[:, 1]), -9999.0).astype(np.float32)
        s1_v[sl] = np.where(keep, np.where(use2, beta2[:, 2], beta1[:, 2]), -9999.0).astype(np.float32)
        c2_v[sl] = np.where(keep, np.where(use2, beta2[:, 3], 0.0), -9999.0).astype(np.float32)
        s2_v[sl] = np.where(keep, np.where(use2, beta2[:, 4], 0.0), -9999.0).astype(np.float32)
        r2_v[sl] = np.where(keep, np.where(use2, r2_2, r2_1), -9999.0).astype(np.float32)
        ord_v[sl] = np.where(use2, 2.0, np.where(use1, 1.0, -9999.0)).astype(np.float32)
        nw_v[sl] = np.where(keep, n_win, -9999.0).astype(np.float32)
        nc_v[sl] = np.where(keep, n_clr, -9999.0).astype(np.float32)

    for key, vec in [
        ("constant", c0_v), ("cos1", c1_v), ("sin1", s1_v),
        ("cos2", c2_v), ("sin2", s2_v), ("fit_R2", r2_v),
        ("fit_order", ord_v), ("n_win", nw_v), ("n_clear_obs", nc_v),
    ]:
        coefs[key][valid_mask] = vec
    return coefs


def _parabolic_peak_offset(vals: np.ndarray, idx: int, maximize: bool = True) -> float:
    """利用三点抛物线插值计算极值相对 idx 的亚天偏移 (-0.5 ~ +0.5)。"""
    n = len(vals)
    if idx <= 0 or idx >= n - 1:
        return 0.0
    v_l, v_c, v_r = float(vals[idx - 1]), float(vals[idx]), float(vals[idx + 1])
    denom = v_l - 2.0 * v_c + v_r
    cond = (denom < -1e-11) if maximize else (denom > 1e-11)
    if not cond:
        return 0.0
    return float(np.clip(0.5 * (v_l - v_r) / denom, -0.5, 0.5))


def solve_phenology_subdaily_from_coefs(
    coef_dict: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    threshold: float = 0.20,
    min_r2: float = 0.25,
    min_win: int = 6,
) -> dict[str, np.ndarray]:
    """在本地 NumPy 中对跨年逐日网格（DOY -45..410）向量化求解 0.1 天精度物候与解析导数拐点。

    包含：
    - 20% 动态阈值亚天插值：SOS_doy, POS_doy, EOS_doy, LOS_days；
    - 与幅度完全解耦的解析一阶导数极值拐点：SOS_deriv_doy（最大返青速率日）, EOS_deriv_doy（最大衰老速率日）。
    """
    h, w = valid_mask.shape
    out_names = [
        "SOS_doy", "POS_doy", "EOS_doy", "LOS_days",
        "SOS_deriv_doy", "EOS_deriv_doy",
        "Index_max", "Index_amp", "fit_R2", "fit_order", "n_win",
    ]
    res_maps = {name: np.full((h, w), np.nan, dtype=np.float32) for name in out_names}

    c0 = coef_dict["constant"]
    c1 = coef_dict["cos1"]
    s1 = coef_dict["sin1"]
    c2 = coef_dict["cos2"]
    s2 = coef_dict["sin2"]
    r2_map = coef_dict["fit_R2"]
    ord_map = coef_dict["fit_order"]
    win_map = coef_dict["n_win"]

    keep = (
        valid_mask
        & np.isfinite(c0)
        & (c0 > -900.0)
        & (r2_map >= float(min_r2))
        & (win_map >= float(min_win))
    )
    if not np.any(keep):
        return res_maps

    beta = np.column_stack([c0[keep], c1[keep], s1[keep], c2[keep], s2[keep]]).astype(np.float64)
    n_pix = beta.shape[0]

    doys = np.arange(-45.0, 411.0, 1.0, dtype=np.float64)
    d_omega = 2.0 * np.pi / 365.25
    omega = d_omega * (doys - 1.0)
    design = np.column_stack(
        [np.ones_like(omega), np.cos(omega), np.sin(omega), np.cos(2.0 * omega), np.sin(2.0 * omega)]
    )
    d_design = np.column_stack(
        [
            np.zeros_like(omega),
            -d_omega * np.sin(omega),
            d_omega * np.cos(omega),
            -2.0 * d_omega * np.sin(2.0 * omega),
            2.0 * d_omega * np.cos(2.0 * omega),
        ]
    )

    curves = np.clip(beta @ design.T, -0.2, 1.0)
    d_curves = beta @ d_design.T

    core_mask = (doys >= 20.0) & (doys <= 355.0)
    core_idx = np.where(core_mask)[0]
    pos_idx = core_idx[np.argmax(curves[:, core_idx], axis=1)]

    sos_arr = np.full(n_pix, np.nan, dtype=np.float32)
    pos_arr = np.full(n_pix, np.nan, dtype=np.float32)
    eos_arr = np.full(n_pix, np.nan, dtype=np.float32)
    los_arr = np.full(n_pix, np.nan, dtype=np.float32)
    sos_d_arr = np.full(n_pix, np.nan, dtype=np.float32)
    eos_d_arr = np.full(n_pix, np.nan, dtype=np.float32)
    max_arr = np.full(n_pix, np.nan, dtype=np.float32)
    amp_arr = np.full(n_pix, np.nan, dtype=np.float32)

    for i in range(n_pix):
        y = curves[i]
        dy = d_curves[i]
        p = int(pos_idx[i])

        delta_p = _parabolic_peak_offset(y, p, maximize=True)
        p_doy = float(doys[p] + delta_p)
        y_max = float(y[p] - 0.25 * (y[p - 1] - y[p + 1]) * delta_p) if (0 < p < len(doys) - 1) else float(y[p])

        min_l_idx = int(np.argmin(y[: p + 1]))
        y_min_l = float(y[min_l_idx])
        min_r_idx = p + int(np.argmin(y[p:]))
        y_min_r = float(y[min_r_idx])

        amp = y_max - 0.5 * (y_min_l + y_min_r)
        if amp < 0.025 or (y_max - y_min_l) < 0.02 or (y_max - y_min_r) < 0.02:
            continue

        thr_l = y_min_l + threshold * (y_max - y_min_l)
        thr_r = y_min_r + threshold * (y_max - y_min_r)

        cands_up = np.where(y[min_l_idx : p + 1] >= thr_l)[0]
        if len(cands_up) == 0:
            continue
        k_up = min_l_idx + int(cands_up[0])
        if k_up > min_l_idx and (y[k_up] - y[k_up - 1]) > 1e-9:
            frac = (thr_l - y[k_up - 1]) / (y[k_up] - y[k_up - 1])
            sos_doy = float(doys[k_up - 1] + np.clip(frac, 0.0, 1.0))
        else:
            sos_doy = float(doys[k_up])

        cands_dn = np.where(y[p : min_r_idx + 1] <= thr_r)[0]
        if len(cands_dn) == 0:
            continue
        k_dn = p + int(cands_dn[0])
        if k_dn > p and (y[k_dn - 1] - y[k_dn]) > 1e-9:
            frac = (y[k_dn - 1] - thr_r) / (y[k_dn - 1] - y[k_dn])
            eos_doy = float(doys[k_dn - 1] + np.clip(frac, 0.0, 1.0))
        else:
            eos_doy = float(doys[k_dn])

        los_d = eos_doy - sos_doy
        if los_d < 30.0 or los_d > 350.0:
            continue

        # 解析导数拐点：上升段最大增速位置与下降段最大衰减速率位置
        up_dy = dy[min_l_idx : p + 1]
        dn_dy = dy[p : min_r_idx + 1]
        k_sd = min_l_idx + int(np.argmax(up_dy))
        k_ed = p + int(np.argmin(dn_dy))
        sos_deriv = float(doys[k_sd] + _parabolic_peak_offset(dy, k_sd, maximize=True))
        eos_deriv = float(doys[k_ed] + _parabolic_peak_offset(dy, k_ed, maximize=False))

        sos_arr[i] = round(sos_doy, 2)
        pos_arr[i] = round(p_doy, 2)
        eos_arr[i] = round(eos_doy, 2)
        los_arr[i] = round(los_d, 2)
        sos_d_arr[i] = round(sos_deriv, 2)
        eos_d_arr[i] = round(eos_deriv, 2)
        max_arr[i] = round(y_max, 5)
        amp_arr[i] = round(amp, 5)

    res_maps["SOS_doy"][keep] = sos_arr
    res_maps["POS_doy"][keep] = pos_arr
    res_maps["EOS_doy"][keep] = eos_arr
    res_maps["LOS_days"][keep] = los_arr
    res_maps["SOS_deriv_doy"][keep] = sos_d_arr
    res_maps["EOS_deriv_doy"][keep] = eos_d_arr
    res_maps["Index_max"][keep] = max_arr
    res_maps["Index_amp"][keep] = amp_arr
    res_maps["fit_R2"][keep] = r2_map[keep]
    res_maps["fit_order"][keep] = ord_map[keep]
    res_maps["n_win"][keep] = win_map[keep]
    return res_maps


def compute_pixelwise_sen_mk_cube(
    years: np.ndarray,
    cube: np.ndarray,
    min_valid_years: int = 18,
    batch_pixels: int = 12000,
) -> tuple[np.ndarray, np.ndarray]:
    """对 (T, H, W) 年度像元立方体执行全向量化逐像元 Theil-Sen 斜率与 Mann-Kendall 检验。"""
    yrs = np.asarray(years, dtype=np.float64)
    t_len, h, w = cube.shape
    slope_map = np.full((h, w), np.nan, dtype=np.float32)
    pval_map = np.full((h, w), np.nan, dtype=np.float32)

    valid_cnt = np.sum(np.isfinite(cube), axis=0)
    active = valid_cnt >= min_valid_years
    if not np.any(active):
        return slope_map, pval_map

    y_mat = cube[:, active].astype(np.float64)
    n_active = y_mat.shape[1]
    sen_vec = np.full(n_active, np.nan, dtype=np.float32)
    p_vec = np.full(n_active, np.nan, dtype=np.float32)

    i_idx, j_idx = np.triu_indices(t_len, k=1)
    dt = (yrs[j_idx] - yrs[i_idx])[:, None]

    for start in range(0, n_active, batch_pixels):
        end = min(start + batch_pixels, n_active)
        yb = y_mat[:, start:end]
        dy = yb[j_idx, :] - yb[i_idx, :]
        pair_slopes = dy / dt
        sen_vec[start:end] = np.nanmedian(pair_slopes, axis=0).astype(np.float32)

        s_stat = np.nansum(np.sign(dy), axis=0)
        n_eff = np.sum(np.isfinite(yb), axis=0).astype(np.float64)
        var_s = n_eff * (n_eff - 1.0) * (2.0 * n_eff + 5.0) / 18.0
        z_stat = np.zeros_like(s_stat, dtype=np.float64)
        pos_s = s_stat > 0
        neg_s = s_stat < 0
        z_stat[pos_s] = (s_stat[pos_s] - 1.0) / np.sqrt(var_s[pos_s])
        z_stat[neg_s] = (s_stat[neg_s] + 1.0) / np.sqrt(var_s[neg_s])
        p_vec[start:end] = (2.0 * norm.sf(np.abs(z_stat))).astype(np.float32)

    slope_map[active] = sen_vec
    pval_map[active] = p_vec
    return slope_map, pval_map


def summarize_pheno_grid_by_veg_type(
    pheno_maps: dict[str, np.ndarray],
    lc_grid: np.ndarray,
    lt_mask_grid: np.ndarray,
    year: int,
    sensor_track: str,
    veg_class_map: dict[int, str],
) -> list[dict]:
    """根据静态土地覆盖类别汇总年度物候参数，施加严格完整年双质控门槛。

    完整年门槛（排除 2012 年等严重缺测异常年）：
    qc_retention_pct >= 75.0 且 order2_fit_pct >= 50.0。
    """
    lt_bool = lt_mask_grid > 0.5
    total_stable = int(np.sum(lt_bool))
    valid_sos = np.isfinite(pheno_maps["SOS_doy"]) & lt_bool
    metrics = [
        "SOS_doy", "POS_doy", "EOS_doy", "LOS_days",
        "SOS_deriv_doy", "EOS_deriv_doy",
        "Index_max", "Index_amp", "fit_R2", "n_win",
    ]

    groups: list[tuple[str, np.ndarray, int]] = [("all_veg", valid_sos, total_stable)]
    lc_int = np.rint(lc_grid).astype(int)
    for code, vname in veg_class_map.items():
        type_total = int(np.sum(lt_bool & (lc_int == code)))
        groups.append((vname, valid_sos & (lc_int == code), type_total))

    rows: list[dict] = []
    for vname, gmask, type_total in groups:
        cnt = int(np.sum(gmask))
        if cnt == 0:
            continue
        ret_pct = round(cnt / type_total * 100.0, 2) if type_total > 0 else 0.0
        ord_vals = pheno_maps["fit_order"][gmask]
        ord2_pct = round(float(np.mean(ord_vals >= 1.5) * 100.0), 1) if len(ord_vals) > 0 else 0.0
        is_complete = bool((ret_pct >= 75.0) and (ord2_pct >= 50.0))

        row = {
            "year": int(year),
            "sensor_track": sensor_track,
            "veg_type": vname,
            "valid_pixels": cnt,
            "total_stable_pixels": type_total,
            "qc_retention_pct": ret_pct,
            "order2_fit_pct": ord2_pct,
            "is_complete_year": is_complete,
        }
        for m in metrics:
            vals = pheno_maps[m][gmask]
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                row[f"{m}_median"] = np.nan
                row[f"{m}_mean"] = np.nan
                row[f"{m}_p25"] = np.nan
                row[f"{m}_p75"] = np.nan
            else:
                row[f"{m}_median"] = round(float(np.median(vals)), 4)
                row[f"{m}_mean"] = round(float(np.mean(vals)), 4)
                row[f"{m}_p25"] = round(float(np.percentile(vals, 25)), 4)
                row[f"{m}_p75"] = round(float(np.percentile(vals, 75)), 4)
        rows.append(row)
    return rows


def build_regional_16d_df_from_halfmonth_grids(
    fused_hm_by_year: dict[int, np.ndarray],
    static_grid: dict[str, np.ndarray],
    start_year: int = 2000,
    end_year: int = 2025,
    output_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """直接基于本地已下载的 26 年主轨 60m 半月 EVI 栅格聚合生成区域时序，免除重复 GEE 请求。"""
    lt_bool = static_grid["lt_mask"] > 0.5
    lc_int = np.rint(static_grid["lc"]).astype(int)
    veg_masks = {"all_veg": lt_bool}
    for code, vname in VEG_CLASS_MAP.items():
        veg_masks[vname] = lt_bool & (lc_int == code)

    records: list[dict] = []
    for yr in range(start_year, end_year + 1):
        hm_cube = fused_hm_by_year[yr]
        wins = _build_year_halfmonths(yr)
        for w in wins:
            slot = int(w["slot"])
            img = hm_cube[slot]
            valid_img = (img > -900.0) & np.isfinite(img)
            cdt = pd.to_datetime(str(w["center"]))
            for vname, vm in veg_masks.items():
                sel = vm & valid_img
                cnt = int(np.sum(sel))
                if cnt < 20:
                    continue
                records.append(
                    {
                        "date": cdt,
                        "year": int(yr),
                        "doy": int(cdt.day_of_year),
                        "period_start": str(w["start"]),
                        "period_end": str(w["end"]),
                        "image_count": 1,
                        "veg_type": vname,
                        "evi": round(float(np.mean(img[sel])), 5),
                        "valid_pixels": cnt,
                    }
                )

    df = pd.DataFrame(records).sort_values(["veg_type", "date"]).reset_index(drop=True) if records else pd.DataFrame()
    if output_csv and not df.empty:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return df


def extract_modis_26yr_validation(
    roi: "ee.Geometry",
    static_grid: dict[str, np.ndarray],
    start_year: int = 2000,
    end_year: int = 2025,
    checkpoint_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """基于 240m 对齐 computePixels 网格极速提取 2000-2025 单一传感器 MODIS 独立基准。"""
    import ee

    records: list[dict] = []
    done_years: set[int] = set()
    if checkpoint_csv and checkpoint_csv.exists():
        prev = pd.read_csv(checkpoint_csv)
        if not prev.empty:
            records.extend(prev.to_dict(orient="records"))
            done_years = set(prev["year"].dropna().astype(int).unique().tolist())
            print(f"[MODIS 26年基准] 检测到缓存年份：{sorted(done_years)}，将跳过。", flush=True)

    lt_240m = (static_grid["lt_mask"][:760, :1048].reshape(190, 4, 262, 4).mean(axis=(1, 3)) >= 0.5)
    bbox = roi.bounds()

    def _mask_mod13(img: ee.Image) -> ee.Image:
        qa_ok = img.select("SummaryQA").lte(1)
        evi = img.select("EVI").multiply(0.0001).rename("EVI")
        return ee.Image(
            evi.updateMask(qa_ok.And(evi.gte(-0.2)).And(evi.lte(1.0)))
            .toFloat()
            .copyProperties(img, ["system:time_start"])
        )

    dummy_evi = ee.ImageCollection([ee.Image.constant(0).selfMask().rename("EVI").toFloat()])
    dummy_mcd = ee.ImageCollection(
        [ee.Image.constant([0, 0, 0, 0]).selfMask().rename(["Greenup_1", "Peak_1", "Dormancy_1", "EVI_Amplitude_1"]).toFloat()]
    )

    for yr in range(start_year, end_year + 1):
        if yr in done_years:
            continue
        print(f"[MODIS 26年基准] 正在拉取 {yr} 年 MOD13Q1 + MCD12Q2 (240m 网格)...", flush=True)

        m13_col = (
            ee.ImageCollection("MODIS/061/MOD13Q1")
            .filterBounds(bbox)
            .filterDate(f"{yr}-01-01", f"{yr + 1}-01-01")
            .map(_mask_mod13)
        )
        m13_p90_img = m13_col.merge(dummy_evi).reduce(ee.Reducer.percentile([90])).unmask(-9999.0).toFloat().rename("m13_p90")
        m13_sum_img = (
            m13_col.filterDate(f"{yr}-05-01", f"{yr}-10-01")
            .merge(dummy_evi)
            .median()
            .select("EVI")
            .unmask(-9999.0)
            .toFloat()
            .rename("m13_sum")
        )
        mcd_img = (
            ee.ImageCollection("MODIS/061/MCD12Q2")
            .filterBounds(bbox)
            .filterDate(f"{yr}-01-01", f"{yr + 1}-01-01")
            .select(["Greenup_1", "Peak_1", "Dormancy_1", "EVI_Amplitude_1"])
            .map(lambda img: img.toFloat())
            .merge(dummy_mcd)
            .mosaic()
            .unmask(-9999.0)
            .toFloat()
        )
        stack = ee.Image.cat([m13_p90_img, m13_sum_img, mcd_img])
        fetched = fetch_ee_grid_tiled(
            stack,
            bands=["m13_p90", "m13_sum", "Greenup_1", "Peak_1", "Dormancy_1", "EVI_Amplitude_1"],
            nx=1,
            ny=1,
            max_workers=1,
            scale=240.0,
            width=262,
            height=190,
        )

        def _med(arr: np.ndarray) -> float:
            v = arr[lt_240m & (arr > -900.0) & np.isfinite(arr)]
            return float(np.median(v)) if len(v) > 0 else np.nan

        m13_p90 = _med(fetched["m13_p90"])
        m13_sum = _med(fetched["m13_sum"])
        days_jan1 = (datetime(yr, 1, 1) - datetime(1970, 1, 1)).days
        g_raw = _med(fetched["Greenup_1"])
        p_raw = _med(fetched["Peak_1"])
        d_raw = _med(fetched["Dormancy_1"])
        a_raw = _med(fetched["EVI_Amplitude_1"])

        records.append(
            {
                "year": yr,
                "mod13q1_p90_evi": round(m13_p90, 5) if not np.isnan(m13_p90) else np.nan,
                "mod13q1_summer_evi": round(m13_sum, 5) if not np.isnan(m13_sum) else np.nan,
                "mcd12q2_greenup_doy": round(g_raw - days_jan1 + 1.0, 2) if not np.isnan(g_raw) else np.nan,
                "mcd12q2_peak_doy": round(p_raw - days_jan1 + 1.0, 2) if not np.isnan(p_raw) else np.nan,
                "mcd12q2_dormancy_doy": round(d_raw - days_jan1 + 1.0, 2) if not np.isnan(d_raw) else np.nan,
                "mcd12q2_evi_amp": round(a_raw * 0.0001, 5) if not np.isnan(a_raw) else np.nan,
            }
        )
        if checkpoint_csv and records:
            checkpoint_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).sort_values("year").to_csv(checkpoint_csv, index=False, encoding="utf-8-sig")

    return pd.DataFrame(records).sort_values("year").reset_index(drop=True) if records else pd.DataFrame()


def run_steep_slope_scsc_experiment(
    static_grid: dict[str, np.ndarray],
    cache_dir: Path,
    start_year: int = 2019,
    end_year: int = 2024,
    checkpoint_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """开展纯林地陡坡南北坡经验分波段 SCS+C 地形辐射校正对照实验（2019-2024 OLI）。

    流程：
    1) 仅在冬季（12-2 月，太阳高度角最低、南/北坡几何阴影对比最锐利且物候均一）提取陡坡纯林地
       （slope>=10°, lc==10）的空间平均 cos(i) 与 SR_B2/B4/B5，线性回归各波段经验参数 C_λ = b_λ / m_λ；
    2) 在 2018-11 至 2025-02 逐景应用经动态 C_λ 标定的 SCS+C 校正因子计算 EVI_scsc 与 EVI_raw；
    3) 统一采用跨年 32 期半月谐波 + 0.1 天亚天求解器，对比陡坡南坡与北坡的差异消减比例。
    """
    import ee

    if checkpoint_csv and checkpoint_csv.exists():
        prev = pd.read_csv(checkpoint_csv)
        if not prev.empty:
            print(f"[陡坡 SCS+C 对照] 直接加载已有缓存：{checkpoint_csv}", flush=True)
            return prev

    bbox = ee.Geometry.Rectangle([113.80, 22.12, 114.48, 22.58])
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    slope_deg = ee.Terrain.slope(dem)
    slope_rad = slope_deg.multiply(math.pi / 180.0)
    aspect_rad = ee.Terrain.aspect(dem).multiply(math.pi / 180.0)

    def _add_cos_i_and_sr(img: ee.Image) -> ee.Image:
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(63).eq(0).And(img.select("QA_RADSAT").eq(0))
        b2 = img.select("SR_B2").multiply(0.0000275).add(-0.2)
        b4 = img.select("SR_B4").multiply(0.0000275).add(-0.2)
        b5 = img.select("SR_B5").multiply(0.0000275).add(-0.2)
        ok = b2.gt(0.0).And(b2.lt(1.0)).And(b4.gt(0.0)).And(b4.lt(1.0)).And(b5.gt(0.0)).And(b5.lt(1.0))

        sz_rad = ee.Number(90.0).subtract(ee.Number(img.get("SUN_ELEVATION"))).multiply(math.pi / 180.0)
        sa_rad = ee.Number(img.get("SUN_AZIMUTH")).multiply(math.pi / 180.0)
        cos_i = (
            slope_rad.cos()
            .multiply(sz_rad.cos())
            .add(slope_rad.sin().multiply(sz_rad.sin()).multiply(aspect_rad.subtract(sa_rad).cos()))
        ).clamp(0.15, 1.0).rename("cos_i")

        return ee.Image(
            ee.Image.cat([cos_i, b2.rename("B2"), b4.rename("B4"), b5.rename("B5")])
            .updateMask(clear.And(ok))
            .toFloat()
            .copyProperties(img, ["system:time_start", "SUN_ELEVATION", "SUN_AZIMUTH"])
        )

    oli_all = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(bbox)
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(bbox))
        .filterDate(f"{start_year - 1}-11-01", f"{end_year + 1}-03-01")
    )

    # 1. 冬季同季空间回归各波段经验 C_λ，彻底避免跨季物候绿度变化污染回归斜率
    print("[陡坡 SCS+C 对照 1/2] 基于冬季低太阳高度角样本空间回归分波段经验 C_λ...", flush=True)
    winter_sr_col = oli_all.filter(ee.Filter.calendarRange(12, 2, "month")).map(_add_cos_i_and_sr)
    winter_med = winter_sr_col.median().unmask(-9999.0).toFloat()
    w_grid = fetch_ee_grid_tiled(winter_med, ["cos_i", "B2", "B4", "B5"], nx=2, ny=2)

    lt_bool = static_grid["lt_mask"] > 0.5
    lc_int = np.rint(static_grid["lc"]).astype(int)
    steep_forest = lt_bool & (lc_int == 10) & (static_grid["slope"] >= 10.0)
    ok_fit = steep_forest & (w_grid["cos_i"] > 0.15) & (w_grid["B2"] > 0.0) & (w_grid["B4"] > 0.0) & (w_grid["B5"] > 0.0)

    c_params: dict[str, float] = {}
    x_ci = w_grid["cos_i"][ok_fit].astype(np.float64)
    for bname in ("B2", "B4", "B5"):
        y_b = w_grid[bname][ok_fit].astype(np.float64)
        slope_b, inter_b = np.polyfit(x_ci, y_b, 1)
        if slope_b > 1e-4:
            c_val = float(np.clip(inter_b / slope_b, 0.1, 3.0))
        else:
            # 若斜率极弱或非正（如密闭深林无阴影截距正响应），令 C 较大使校正退化为温和或无过校正
            c_val = 100.0
        c_params[bname] = round(c_val, 4)
        print(f"    -> 波段 {bname}: slope={slope_b:+.5f}, intercept={inter_b:+.5f}, C_λ={c_params[bname]}", flush=True)

    # 2. 构建校正后 EVI_scsc 与未校正 EVI_raw 集合并提取 2018-2025 半月网格
    def _build_scsc_evi(img: ee.Image) -> ee.Image:
        base = _add_cos_i_and_sr(img)
        sz_rad = ee.Number(90.0).subtract(ee.Number(img.get("SUN_ELEVATION"))).multiply(math.pi / 180.0)
        cos_sc = slope_rad.cos().multiply(sz_rad.cos())
        cos_i = base.select("cos_i")
        is_slope = slope_deg.gte(5.0)

        def _corr_band(bname: str) -> ee.Image:
            c_l = c_params[bname]
            if c_l >= 50.0:
                return base.select(bname)
            fac = cos_sc.add(c_l).divide(cos_i.add(c_l)).clamp(0.35, 2.2)
            eff_fac = ee.Image.constant(1.0).where(is_slope, fac)
            return base.select(bname).multiply(eff_fac)

        b2c = _corr_band("B2")
        b4c = _corr_band("B4")
        b5c = _corr_band("B5")
        evi = (
            b5c.subtract(b4c)
            .divide(b5c.add(b4c.multiply(6.0)).subtract(b2c.multiply(7.5)).add(1.0))
            .multiply(2.5)
            .rename("EVI")
        )
        return ee.Image(
            evi.updateMask(evi.gte(-0.2).And(evi.lte(1.0)))
            .toFloat()
            .copyProperties(img, ["system:time_start"])
        )

    def _build_raw_oli_evi(img: ee.Image) -> ee.Image:
        base = _add_cos_i_and_sr(img)
        b2, b4, b5 = base.select("B2"), base.select("B4"), base.select("B5")
        evi = (
            b5.subtract(b4)
            .divide(b5.add(b4.multiply(6.0)).subtract(b2.multiply(7.5)).add(1.0))
            .multiply(2.5)
            .rename("EVI")
        )
        return ee.Image(
            evi.updateMask(evi.gte(-0.2).And(evi.lte(1.0)))
            .toFloat()
            .copyProperties(img, ["system:time_start"])
        )

    print(f"[陡坡 SCS+C 对照 2/2] 提取 {start_year}-{end_year} OLI 校正前后半月 EVI...", flush=True)
    hm_raw: dict[int, np.ndarray] = {}
    hm_scsc: dict[int, np.ndarray] = {}
    for yr in range(start_year - 1, end_year + 2):
        slots = (20, 24) if yr == start_year - 1 else ((0, 4) if yr == end_year + 1 else (0, 24))
        yr_wins = [w for w in _build_year_halfmonths(yr) if slots[0] <= int(w["slot"]) < slots[1]]
        ys, ye = str(yr_wins[0]["start"]), str(yr_wins[-1]["end"])
        sub_raw = oli_all.filterDate(ys, ye).map(_build_raw_oli_evi)
        sub_scsc = oli_all.filterDate(ys, ye).map(_build_scsc_evi)
        hm_raw[yr] = _download_collection_halfmonths(
            sub_raw, yr, slots, "oli_raw_topo", cache_dir / f"hm_topo_raw_{yr}.npz"
        )
        hm_scsc[yr] = _download_collection_halfmonths(
            sub_scsc, yr, slots, "oli_scsc_topo", cache_dir / f"hm_topo_scsc_{yr}.npz"
        )

    aspect = static_grid["aspect"]
    steep_south = steep_forest & (aspect >= 135.0) & (aspect <= 225.0)
    steep_north = steep_forest & ((aspect >= 315.0) | (aspect <= 45.0))

    rows: list[dict] = []
    # 先计算 Raw 与 SCS+C 共同有效像元交集，确保两组地形对照严格配对同源
    common_valid_by_label: dict[str, dict[str, np.ndarray]] = {}
    for label, hm_dict in [("未校正 (Raw OLI)", hm_raw), ("经验分波段 SCS+C 校正", hm_scsc)]:
        yr_list = list(range(start_year, end_year + 1))
        sos_c, eos_c, sd_c, ed_c = [], [], [], []
        win_evis, sum_evis = [], []
        for yr in yr_list:
            coefs = fit_cross_year_harmonic_local(hm_dict, yr, steep_forest)
            pm = solve_phenology_subdaily_from_coefs(coefs, steep_forest)
            sos_c.append(pm["SOS_doy"])
            eos_c.append(pm["EOS_doy"])
            sd_c.append(pm["SOS_deriv_doy"])
            ed_c.append(pm["EOS_deriv_doy"])
            # 冬季 (12月+1~2月) 与夏季 (6~8月) 原始半月均值
            w_arr = np.concatenate([hm_dict[yr - 1][22:24], hm_dict[yr][0:4]], axis=0)
            s_arr = hm_dict[yr][10:16]
            w_arr = np.where(w_arr > -900.0, w_arr, np.nan)
            s_arr = np.where(s_arr > -900.0, s_arr, np.nan)
            win_evis.append(np.nanmedian(w_arr, axis=0))
            sum_evis.append(np.nanmedian(s_arr, axis=0))

        common_valid_by_label[label] = {
            "sos_m": np.nanmean(np.stack(sos_c), axis=0),
            "eos_m": np.nanmean(np.stack(eos_c), axis=0),
            "sd_m": np.nanmean(np.stack(sd_c), axis=0),
            "ed_m": np.nanmean(np.stack(ed_c), axis=0),
            "win_m": np.nanmean(np.stack(win_evis), axis=0),
            "sum_m": np.nanmean(np.stack(sum_evis), axis=0),
        }

    ok_paired = np.ones_like(steep_forest, dtype=bool)
    for maps in common_valid_by_label.values():
        ok_paired &= np.isfinite(maps["sos_m"]) & np.isfinite(maps["eos_m"])

    for label, maps in common_valid_by_label.items():
        for zcode, zlabel, zmask in [
            ("steep_south", "陡坡阳坡林地 (南坡 >=10°)", steep_south),
            ("steep_north", "陡坡阴坡林地 (北坡 >=10°)", steep_north),
        ]:
            ok = zmask & ok_paired
            rows.append(
                {
                    "correction": label,
                    "zone_code": zcode,
                    "zone_label": zlabel,
                    "n_pixels_60m": int(np.sum(ok)),
                    "winter_EVI_median": round(float(np.nanmedian(maps["win_m"][ok])), 5),
                    "summer_EVI_median": round(float(np.nanmedian(maps["sum_m"][ok])), 5),
                    "SOS_doy_median": round(float(np.nanmedian(maps["sos_m"][ok])), 2),
                    "EOS_doy_median": round(float(np.nanmedian(maps["eos_m"][ok])), 2),
                    "SOS_deriv_doy_median": round(float(np.nanmedian(maps["sd_m"][ok])), 2),
                    "EOS_deriv_doy_median": round(float(np.nanmedian(maps["ed_m"][ok])), 2),
                    "c_blue_red_nir": f"{c_params['B2']}/{c_params['B4']}/{c_params['B5']}",
                }
            )

    df_out = pd.DataFrame(rows)
    if checkpoint_csv and not df_out.empty:
        checkpoint_csv.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(checkpoint_csv, index=False, encoding="utf-8-sig")
    return df_out
