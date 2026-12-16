"""60 m 像元级跨传感器 RMA 尺度不变性敏感性验证脚本（2021–2024 Sentinel-2 B8A vs Landsat 8/9 OLI）。

在全部 196,986 个 60 m 稳定自然植被像元上直接逐像元检验 240 m 分位数标定 RMA 变换
(EVI_cal = 0.98231 * EVI_S2 - 0.07216) 在生长旺季 (May–Sep)、干季冬季 (Nov–Feb) 与全年合成中的
像元级一致性、RMSE 降幅、SD 比与尾部分位数误差 (P05 / P95)。
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gee_ts.config import init_gee
from gee_ts.landsat_fusion import (
    download_hk_static_grid,
    fetch_ee_grid_tiled,
    get_harmonized_oli_evi_collection,
)
from gee_ts.roi import load_roi_geometry


def main() -> None:
    import ee

    init_gee()
    roi = load_roi_geometry(ROOT / "data" / "hong_kong.geojson")
    bbox = roi.bounds()
    static_grid = download_hk_static_grid(
        ROOT / "data" / "hong_kong.geojson",
        cache_dir=ROOT / "data" / "_tmp_60m_rma_cache",
        existing_cube_npz=ROOT / "data" / "hk_phenology_60m_2000_2025_cube.npz",
    )
    lt_mask = static_grid["lt_mask"] > 0.5

    # 读取 01 表中标定的 S2 -> OLI 一阶 RMA 参数
    s2_scale, s2_offset = 0.98231, -0.07216
    calib_csv = ROOT / "outputs" / "hk_phenology" / "01_longterm_mask_and_sensor_harmonization.csv"
    if calib_csv.exists():
        df01 = pd.read_csv(calib_csv)
        row = df01[(df01["item"].astype(str).str.contains("Sentinel-2")) & (df01["calibration_stage"].astype(str).str.contains("RMA"))]
        if not row.empty:
            s2_scale = float(row["rma_slope"].iloc[0])
            s2_offset = float(row["rma_intercept"].iloc[0])

    oli_col = get_harmonized_oli_evi_collection(bbox, "2021-01-01", "2025-01-01", sensor_mode="oli", calib_params=None)
    s2_raw_col = get_harmonized_oli_evi_collection(bbox, "2021-01-01", "2025-01-01", sensor_mode="s2", calib_params={"s2_scale": 1.0, "s2_offset": 0.0})

    seasons = [
        ("Annual_2021_2024", 1, 12),
        ("Peak_MaySep_2021_2024", 5, 9),
        ("Dry_NovFeb_2021_2024", 11, 2),
    ]

    rows: list[dict] = []
    for s_lbl, m_start, m_end in seasons:
        if m_start <= m_end:
            filt = ee.Filter.calendarRange(m_start, m_end, "month")
        else:
            filt = ee.Filter.Or(ee.Filter.calendarRange(m_start, 12, "month"), ee.Filter.calendarRange(1, m_end, "month"))

        oli_img = oli_col.filter(filt).median().select("EVI").unmask(-9999.0).toFloat().rename("OLI")
        s2_img = s2_raw_col.filter(filt).median().select("EVI").unmask(-9999.0).toFloat().rename("S2_raw")
        fetched = fetch_ee_grid_tiled(ee.Image.cat([oli_img, s2_img]), ["OLI", "S2_raw"], nx=2, ny=2, max_workers=4, scale=60.0)

        a_oli = fetched["OLI"]
        a_s2_raw = fetched["S2_raw"]
        ok = lt_mask & (a_oli > -900.0) & (a_s2_raw > -900.0) & np.isfinite(a_oli) & np.isfinite(a_s2_raw)
        v_oli = a_oli[ok].astype(np.float64)
        v_s2_raw = a_s2_raw[ok].astype(np.float64)
        v_s2_cal = s2_scale * v_s2_raw + s2_offset

        oli_sd = float(np.std(v_oli, ddof=1))
        for st_lbl, pred in [("Raw_S2_L2A", v_s2_raw), ("RMA_Calibrated_60m", v_s2_cal)]:
            diff = pred - v_oli
            p05_err = float(np.percentile(pred, 5) - np.percentile(v_oli, 5))
            p95_err = float(np.percentile(pred, 95) - np.percentile(v_oli, 95))
            rows.append(
                {
                    "season": s_lbl,
                    "stage": st_lbl,
                    "n_pixels_60m": int(np.sum(ok)),
                    "mbe_vs_oli": round(float(np.mean(diff)), 5),
                    "median_bias_vs_oli": round(float(np.median(diff)), 5),
                    "rmse_vs_oli": round(float(np.sqrt(np.mean(diff ** 2))), 5),
                    "pearson_r": round(float(np.corrcoef(v_oli, pred)[0, 1]), 4),
                    "sd_ratio_pred_to_oli": round(float(np.std(pred, ddof=1) / max(oli_sd, 1e-9)), 4),
                    "p05_tail_bias": round(p05_err, 5),
                    "p95_tail_bias": round(p95_err, 5),
                }
            )

    out_df = pd.DataFrame(rows)
    out_csv = ROOT / "outputs" / "hk_phenology" / "01d_60m_pixelwise_rma_validation.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("\n=== 60 m Pixel-by-Pixel RMA Validation (S2 B8A vs OLI) ===")
    print(out_df.to_string(index=False))

    # 清理临时 60m 缓存
    import shutil
    tmp_dir = ROOT / "data" / "_tmp_60m_rma_cache"
    if tmp_dir.is_dir():
        shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    main()
