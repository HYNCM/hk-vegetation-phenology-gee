"""轻量级定向 GEE 诊断脚本（仅 240 m 网格，不改动 60 m 物候立方体）：
1. 提取 240 m 跨传感器分位数配对样本并执行按年留一交叉验证（LOYO-CV），输出 01b_rma_loyo_cv_validation.csv；
2. 诊断 2024 vs 2025 年 Sentinel-2A/2B/2C 与 Landsat 8/9 OLI 的 EVI 及反射率分星差异，输出 01c_2025_s2c_spacecraft_diagnosis.csv。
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
    _extract_quantile_pairs_240m,
    download_hk_static_grid,
    evaluate_rma_loyo_cv,
    fit_rma_linear,
    fetch_ee_grid_tiled,
)
from gee_ts.roi import load_roi_geometry


def run_loyo_cv_diagnostics(
    roi,
    static_grid: dict[str, np.ndarray],
    pairs_csv: Path,
    out_csv: Path,
) -> pd.DataFrame:
    """提取或加载 240 m 分位数配对样本，计算三组跨传感器 RMA 按年留一交叉验证指标。"""
    lt_240m = static_grid["lt_mask"][:760, :1048].reshape(190, 4, 262, 4).mean(axis=(1, 3)) >= 0.5
    bbox = roi.bounds()

    if pairs_csv.exists():
        pairs_df = pd.read_csv(pairs_csv)
    else:
        print("[LOYO-CV 1/3] 提取 2013-2021 L7 vs OLI 五分位数配对...")
        df_l7 = _extract_quantile_pairs_240m(bbox, lt_240m, "l7", "oli", 2013, 2021, "L7_vs_OLI")
        print("[LOYO-CV 2/3] 提取 2000-2011 L5 vs L7 五分位数配对...")
        df_l5 = _extract_quantile_pairs_240m(bbox, lt_240m, "l5", "l7", 2000, 2011, "L5_vs_L7")
        print("[LOYO-CV 3/3] 提取 2019-2025 S2 (B8A) vs OLI 五分位数配对...")
        df_s2 = _extract_quantile_pairs_240m(bbox, lt_240m, "s2", "oli", 2019, 2025, "S2_B8A_vs_OLI", s2_nir_band="B8A")
        pairs_df = pd.concat([df_l7, df_l5, df_s2], ignore_index=True)
        pairs_csv.parent.mkdir(parents=True, exist_ok=True)
        pairs_df.to_csv(pairs_csv, index=False, encoding="utf-8-sig")

    sub_l7 = pairs_df.loc[pairs_df["pair_group"] == "L7_vs_OLI"].copy()
    sub_l5 = pairs_df.loc[pairs_df["pair_group"] == "L5_vs_L7"].copy()
    sub_s2 = pairs_df.loc[pairs_df["pair_group"] == "S2_B8A_vs_OLI"].copy()

    l7_sc, l7_off = fit_rma_linear(sub_l7["src_evi"].to_numpy(), sub_l7["ref_evi"].to_numpy())
    l7_as_oli = l7_sc * sub_l5["ref_evi"].to_numpy(float) + l7_off

    specs = [
        ("Landsat 7 ETM+ -> OLI", "2013-2021", sub_l7["src_evi"].to_numpy(), sub_l7["ref_evi"].to_numpy(), sub_l7["year"].to_numpy()),
        ("Landsat 5 TM -> OLI (via L7)", "2000-2011", sub_l5["src_evi"].to_numpy(), l7_as_oli, sub_l5["year"].to_numpy()),
        ("Sentinel-2 MSI (B8A) -> OLI", "2019-2025", sub_s2["src_evi"].to_numpy(), sub_s2["ref_evi"].to_numpy(), sub_s2["year"].to_numpy()),
    ]
    rows: list[dict] = []
    for name, span, src, ref, yrs in specs:
        cv = evaluate_rma_loyo_cv(src, ref, yrs)
        rows.append({"sensor_pair": name, "overlap_period": span, **cv})

    out_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("\n=== RMA Out-of-Sample LOYO-CV Validation ===")
    print(out_df.to_string(index=False))
    return out_df


def run_2025_spacecraft_diagnosis(
    roi,
    static_grid: dict[str, np.ndarray],
    out_csv: Path,
) -> pd.DataFrame:
    """分星诊断 2024 vs 2025 生长季 (May-Sep) 与全年 S2A/S2B/S2C vs L8/L9 OLI 反射率与 EVI 差异。"""
    import ee

    lt_240m = static_grid["lt_mask"][:760, :1048].reshape(190, 4, 262, 4).mean(axis=(1, 3)) >= 0.5
    bbox = roi.bounds()
    dummy = ee.ImageCollection([ee.Image.constant([0, 0, 0, 0]).selfMask().rename(["EVI", "B", "R", "N"]).toFloat()])

    def _map_oli(img: ee.Image) -> ee.Image:
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(63).eq(0).And(img.select("QA_RADSAT").eq(0))
        b = img.select("SR_B2").multiply(0.0000275).add(-0.2)
        r = img.select("SR_B4").multiply(0.0000275).add(-0.2)
        n = img.select("SR_B5").multiply(0.0000275).add(-0.2)
        ok = b.gt(0).And(b.lt(1)).And(r.gt(0)).And(r.lt(1)).And(n.gt(0)).And(n.lt(1))
        evi = n.subtract(r).divide(n.add(r.multiply(6.0)).subtract(b.multiply(7.5)).add(1.0)).multiply(2.5)
        return ee.Image(
            ee.Image.cat([evi.rename("EVI"), b.rename("B"), r.rename("R"), n.rename("N")])
            .updateMask(clear.And(ok).And(evi.gte(-0.2)).And(evi.lte(1.0)))
            .toFloat()
            .copyProperties(img, ["system:time_start"])
        )

    def _map_s2(img: ee.Image) -> ee.Image:
        clear = img.select("cs_cdf").gte(0.60)
        b = img.select("B2").divide(10000.0)
        r = img.select("B4").divide(10000.0)
        n = img.select("B8A").divide(10000.0)
        ok = b.gt(0).And(b.lt(1)).And(r.gt(0)).And(r.lt(1)).And(n.gt(0)).And(n.lt(1))
        evi = n.subtract(r).divide(n.add(r.multiply(6.0)).subtract(b.multiply(7.5)).add(1.0)).multiply(2.5)
        return ee.Image(
            ee.Image.cat([evi.rename("EVI"), b.rename("B"), r.rename("R"), n.rename("N")])
            .updateMask(clear.And(ok).And(evi.gte(-0.2)).And(evi.lte(1.0)))
            .toFloat()
            .copyProperties(img, ["system:time_start"])
        )

    rows: list[dict] = []
    for yr in (2024, 2025):
        for win_lbl, ws, we in [("Annual", f"{yr}-01-01", f"{yr + 1}-01-01"), ("Peak_MaySep", f"{yr}-05-01", f"{yr}-10-01")]:
            l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(bbox).filterDate(ws, we).map(_map_oli)
            l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(bbox).filterDate(ws, we).map(_map_oli)
            s2_sr = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(bbox).filterDate(ws, we)
            cs_plus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(bbox).filterDate(ws, we)
            s2_all = s2_sr.linkCollection(cs_plus, ["cs_cdf"])

            sensors = [
                ("Landsat-8 OLI", l8),
                ("Landsat-9 OLI-2", l9),
                ("Sentinel-2A", s2_all.filter(ee.Filter.eq("SPACECRAFT_NAME", "Sentinel-2A")).map(_map_s2)),
                ("Sentinel-2B", s2_all.filter(ee.Filter.eq("SPACECRAFT_NAME", "Sentinel-2B")).map(_map_s2)),
                ("Sentinel-2C", s2_all.filter(ee.Filter.eq("SPACECRAFT_NAME", "Sentinel-2C")).map(_map_s2)),
            ]
            for s_name, col in sensors:
                n_scenes = int(col.size().getInfo())
                if n_scenes == 0:
                    rows.append({"year": yr, "window": win_lbl, "spacecraft": s_name, "n_scenes": 0})
                    continue
                med_img = col.merge(dummy).median().unmask(-9999.0).toFloat()
                fetched = fetch_ee_grid_tiled(
                    med_img, ["EVI", "B", "R", "N"], nx=1, ny=1, max_workers=1, scale=240.0, width=262, height=190
                )
                ok = lt_240m & (fetched["EVI"] > -900.0) & np.isfinite(fetched["EVI"])
                n_px = int(np.sum(ok))
                raw_evi = float(np.median(fetched["EVI"][ok])) if n_px > 0 else np.nan
                cal_evi = (0.98231 * raw_evi - 0.07216) if ("Sentinel-2" in s_name and not np.isnan(raw_evi)) else raw_evi
                rows.append(
                    {
                        "year": yr,
                        "window": win_lbl,
                        "spacecraft": s_name,
                        "n_scenes": n_scenes,
                        "n_valid_pixels_240m": n_px,
                        "raw_evi_median": round(raw_evi, 5) if not np.isnan(raw_evi) else np.nan,
                        "rma_cal_evi_median": round(cal_evi, 5) if not np.isnan(cal_evi) else np.nan,
                        "blue_median": round(float(np.median(fetched["B"][ok])), 5) if n_px > 0 else np.nan,
                        "red_median": round(float(np.median(fetched["R"][ok])), 5) if n_px > 0 else np.nan,
                        "nir_median": round(float(np.median(fetched["N"][ok])), 5) if n_px > 0 else np.nan,
                    }
                )

    df_out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("\n=== 2024 vs 2025 Spacecraft Diagnosis ===")
    print(df_out.to_string(index=False))
    return df_out


def main() -> None:
    init_gee()
    roi = load_roi_geometry(ROOT / "data" / "hong_kong.geojson")
    static_grid = download_hk_static_grid(
        ROOT / "data" / "hong_kong.geojson",
        cache_dir=ROOT / "data" / "_tmp_v4_cache",
        existing_cube_npz=ROOT / "data" / "hk_phenology_60m_2000_2025_cube.npz",
    )
    run_loyo_cv_diagnostics(
        roi,
        static_grid,
        ROOT / "data" / "sensor_rma_quantile_pairs_240m.csv",
        ROOT / "outputs" / "hk_phenology" / "01b_rma_loyo_cv_validation.csv",
    )
    run_2025_spacecraft_diagnosis(
        roi,
        static_grid,
        ROOT / "outputs" / "hk_phenology" / "01c_2025_s2c_spacecraft_diagnosis.csv",
    )


if __name__ == "__main__":
    main()
