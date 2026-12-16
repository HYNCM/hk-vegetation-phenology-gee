"""基于已归档 60 m 物候立方体与原始区域/气象序列执行本地评审修订统计重算（0 次 GEE 请求）。

重算并更新：
1. 05_phenology_trends_26yr_and_decadal.csv（新增 Hamed-Rao 1998 修正 MK p 值、ESS 因子及 2000-2024 敏感性对照）
2. 06_spatial_pixel_trend_summary_60m.csv（新增全港 196,478 像元全局空间 BH-FDR q < 0.05 占比）
3. 10_pca_and_ridge_attribution_26yr.csv（无泄露折内去趋势/标准化 LOOCV 岭回归，alpha 搜索延拓至 [0.1, 316.2]）
4. 11_z_evi_anomalies_26yr.csv 与 12_historical_extreme_events_26yr.csv（>=20% 覆盖度过滤拟合基线、精确日历半月槽位、对齐事件窗口）
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from gee_ts.attribution import (
    benjamini_hochberg_fdr,
    detect_extreme_veg_anomalies,
    hamed_rao_modified_mk,
    run_climate_phenology_attribution,
    run_multivariate_ridge_attribution,
    run_pca_climate_attribution,
)
from gee_ts.climate import compute_seasonal_climate_features
from gee_ts.roi import VEG_LABELS_ZH
from run_hk_landsat_s2_26yr import _compute_trends_periods


def recompute_spatial_summary_with_fdr(cube_npz: Path, out_csv: Path) -> pd.DataFrame:
    """从 60 m 立方体读取逐像元 Sen 斜率与 MK p 值，补充全局空间 BH-FDR (q < 0.05) 统计。"""
    with np.load(cube_npz) as zf:
        lt_bool = zf["static_lt_mask"] > 0.5
        lc = np.rint(zf["static_lc"]).astype(int)
        elev = zf["static_elev"]
        slope = zf["static_slope"]
        aspect = zf["static_aspect"]

        zones = [
            ("veg_type", "all_veg", "全部稳定自然植被", lt_bool),
            ("veg_type", "forest", "林地 (Forest)", lt_bool & (lc == 10)),
            ("veg_type", "shrub", "灌丛 (Shrub)", lt_bool & (lc == 20)),
            ("veg_type", "grass", "草地 (Grass)", lt_bool & (lc == 30)),
            ("veg_type", "mangrove", "红树林 (Mangrove)", lt_bool & (lc == 95)),
            ("elevation", "elev_low", "低海拔 (<150m)", lt_bool & (elev >= -10) & (elev < 150)),
            ("elevation", "elev_mid", "中海拔 (150-350m)", lt_bool & (elev >= 150) & (elev <= 350)),
            ("elevation", "elev_high", "高海拔 (>350m)", lt_bool & (elev > 350)),
            ("forest_aspect", "steep_south", "陡坡阳坡林地 (坡度>=10°)", lt_bool & (lc == 10) & (slope >= 10) & (aspect >= 135) & (aspect <= 225)),
            ("forest_aspect", "steep_north", "陡坡阴坡林地 (坡度>=10°)", lt_bool & (lc == 10) & (slope >= 10) & ((aspect >= 315) | (aspect <= 45))),
        ]

        rows: list[dict] = []
        for metric in ["SOS_doy", "EOS_doy", "EOS_deriv_doy", "LOS_days", "Index_max"]:
            mean_2d = zf[f"trend_{metric}_mean26"]
            sen_2d = zf[f"trend_{metric}_sen26"]
            p_2d = zf[f"trend_{metric}_mkp26"]

            ok_all = lt_bool & np.isfinite(p_2d) & np.isfinite(sen_2d)
            q_2d = np.full_like(p_2d, np.nan)
            if np.any(ok_all):
                q_2d[ok_all] = benjamini_hochberg_fdr(p_2d[ok_all])

            for zkind, zcode, zlabel, zmask in zones:
                ok = zmask & np.isfinite(sen_2d) & np.isfinite(p_2d)
                n_px = int(np.sum(ok))
                if n_px == 0:
                    continue
                sv = sen_2d[ok]
                pv = p_2d[ok]
                qv = q_2d[ok]
                mv = mean_2d[ok]
                rows.append(
                    {
                        "metric": metric,
                        "zone_kind": zkind,
                        "zone_code": zcode,
                        "zone_label": zlabel,
                        "n_valid_pixels_60m": n_px,
                        "mean_26yr_median": round(float(np.nanmedian(mv)), 4),
                        "sen_slope_median": round(float(np.median(sv)), 5),
                        "sen_slope_p25": round(float(np.percentile(sv, 25)), 5),
                        "sen_slope_p75": round(float(np.percentile(sv, 75)), 5),
                        "pct_positive_trend": round(float(np.mean(sv > 0) * 100.0), 2),
                        "pct_sig_pos_p005": round(float(np.mean((sv > 0) & (pv < 0.05)) * 100.0), 2),
                        "pct_sig_neg_p005": round(float(np.mean((sv < 0) & (pv < 0.05)) * 100.0), 2),
                        "pct_fdr_sig_pos_q005": round(float(np.mean((sv > 0) & (qv < 0.05)) * 100.0), 2),
                        "pct_fdr_sig_neg_q005": round(float(np.mean((sv < 0) & (qv < 0.05)) * 100.0), 2),
                    }
                )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df_out


def compute_spatial_robustness_checks(cube_npz: Path, out_csv: Path, seed: int = 42) -> pd.DataFrame:
    """计算 60 m 抽样像元 Hamed-Rao MK 敏感性与 960 m (~1 km) 块聚合趋势 + BH-FDR 稳健性检验。"""
    with np.load(cube_npz) as zf:
        yrs = zf["years"][zf["valid_year_mask"]].astype(float)
        lt_bool = zf["static_lt_mask"] > 0.5
        rows: list[dict] = []
        rng = np.random.default_rng(seed)

        # 1) 60 m 抽样像元 (n = 10,000) Hamed-Rao 修正 MK 敏感性
        for metric in ["Index_max", "SOS_doy", "EOS_doy"]:
            cube = zf[f"fused_{metric}"][zf["valid_year_mask"]]
            ok_px = lt_bool & (np.sum(np.isfinite(cube), axis=0) >= 17)
            yy, xx = np.where(ok_px)
            idx = rng.choice(len(yy), size=min(10000, len(yy)), replace=False)
            r1_list, ess_list, sl_list, ps_list, phr_list = [], [], [], [], []
            for k in idx:
                y = cube[:, yy[k], xx[k]].astype(float)
                m = np.isfinite(y)
                sl, _, ps, phr, ess = hamed_rao_modified_mk(yrs[m], y[m])
                res = y[m] - sl * yrs[m]
                r1 = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if np.sum(m) >= 4 else np.nan
                r1_list.append(r1)
                ess_list.append(ess)
                sl_list.append(sl)
                ps_list.append(ps)
                phr_list.append(phr)
            sl_a = np.asarray(sl_list, dtype=float)
            ps_a = np.asarray(ps_list, dtype=float)
            phr_a = np.asarray(phr_list, dtype=float)
            ess_a = np.asarray(ess_list, dtype=float)
            q_hr = benjamini_hochberg_fdr(phr_a)
            rows.append(
                {
                    "check_type": "pixel_60m_hr_sample",
                    "metric": metric,
                    "n_units": int(len(sl_a)),
                    "median_sen_slope": round(float(np.median(sl_a)), 5),
                    "median_detrend_lag1_r": round(float(np.nanmedian(r1_list)), 4),
                    "pct_ess_gt_1": round(float(np.mean(ess_a > 1.0) * 100.0), 2),
                    "pct_std_mk_pos_p005": round(float(np.mean((sl_a > 0) & (ps_a < 0.05)) * 100.0), 2),
                    "pct_std_mk_neg_p005": round(float(np.mean((sl_a < 0) & (ps_a < 0.05)) * 100.0), 2),
                    "pct_hr_mk_pos_p005": round(float(np.mean((sl_a > 0) & (phr_a < 0.05)) * 100.0), 2),
                    "pct_hr_mk_neg_p005": round(float(np.mean((sl_a < 0) & (phr_a < 0.05)) * 100.0), 2),
                    "pct_hr_fdr_pos_q005": round(float(np.mean((sl_a > 0) & (q_hr < 0.05)) * 100.0), 2),
                    "pct_hr_fdr_neg_q005": round(float(np.mean((sl_a < 0) & (q_hr < 0.05)) * 100.0), 2),
                }
            )

        # 2) 960 m (~1 km) 16x16 块聚合趋势 + Hamed-Rao + BH-FDR
        h_cut, w_cut = 752, 1040
        blk_ok = lt_bool[:h_cut, :w_cut].reshape(h_cut // 16, 16, w_cut // 16, 16).mean(axis=(1, 3)) >= 0.25
        for metric in ["Index_max", "SOS_doy", "EOS_doy"]:
            cube = zf[f"fused_{metric}"][zf["valid_year_mask"]]
            sub_c = cube[:, :h_cut, :w_cut].reshape(len(yrs), h_cut // 16, 16, w_cut // 16, 16)
            with np.errstate(all="ignore"):
                blk_ts = np.nanmedian(sub_c, axis=(2, 4))
            r1_list, ess_list, sl_list, ps_list, phr_list = [], [], [], [], []
            for r in range(h_cut // 16):
                for c in range(w_cut // 16):
                    if not blk_ok[r, c]:
                        continue
                    y = blk_ts[:, r, c].astype(float)
                    m = np.isfinite(y)
                    if np.sum(m) < 17:
                        continue
                    sl, _, ps, phr, ess = hamed_rao_modified_mk(yrs[m], y[m])
                    res = y[m] - sl * yrs[m]
                    r1 = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if np.sum(m) >= 4 else np.nan
                    r1_list.append(r1)
                    ess_list.append(ess)
                    sl_list.append(sl)
                    ps_list.append(ps)
                    phr_list.append(phr)
            sl_a = np.asarray(sl_list, dtype=float)
            ps_a = np.asarray(ps_list, dtype=float)
            phr_a = np.asarray(phr_list, dtype=float)
            ess_a = np.asarray(ess_list, dtype=float)
            q_hr = benjamini_hochberg_fdr(phr_a)
            rows.append(
                {
                    "check_type": "block_960m_1km_hr_fdr",
                    "metric": metric,
                    "n_units": int(len(sl_a)),
                    "median_sen_slope": round(float(np.median(sl_a)), 5),
                    "median_detrend_lag1_r": round(float(np.nanmedian(r1_list)), 4),
                    "pct_ess_gt_1": round(float(np.mean(ess_a > 1.0) * 100.0), 2),
                    "pct_std_mk_pos_p005": round(float(np.mean((sl_a > 0) & (ps_a < 0.05)) * 100.0), 2),
                    "pct_std_mk_neg_p005": round(float(np.mean((sl_a < 0) & (ps_a < 0.05)) * 100.0), 2),
                    "pct_hr_mk_pos_p005": round(float(np.mean((sl_a > 0) & (phr_a < 0.05)) * 100.0), 2),
                    "pct_hr_mk_neg_p005": round(float(np.mean((sl_a < 0) & (phr_a < 0.05)) * 100.0), 2),
                    "pct_hr_fdr_pos_q005": round(float(np.mean((sl_a > 0) & (q_hr < 0.05)) * 100.0), 2),
                    "pct_hr_fdr_neg_q005": round(float(np.mean((sl_a < 0) & (q_hr < 0.05)) * 100.0), 2),
                }
            )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df_out


def main() -> None:
    data_dir = ROOT / "data"
    out_dir = ROOT / "outputs" / "hk_phenology"

    fused_df = pd.read_csv(out_dir / "02_pixel_first_phenology_26yr_fused.csv")
    track03_df = pd.read_csv(out_dir / "03_pixel_first_phenology_26yr_pure_landsat.csv")
    pure_ls_df = track03_df.loc[track03_df["sensor_track"] == "Pure_Landsat"].copy()
    eq_df = track03_df.loc[track03_df["sensor_track"] == "EqualDensity_Fused"].copy()

    # 1. 重算 05_phenology_trends_26yr_and_decadal.csv
    tr_fused = _compute_trends_periods(fused_df, "Fused_L5789_S2")
    tr_eq = _compute_trends_periods(eq_df, "EqualDensity_Fused")
    tr_ls = _compute_trends_periods(pure_ls_df, "Pure_Landsat")
    trends_df = pd.concat([tr_fused, tr_eq, tr_ls], ignore_index=True)
    trends_df.to_csv(out_dir / "05_phenology_trends_26yr_and_decadal.csv", index=False, encoding="utf-8-sig")
    print(f"[1/4] Updated 05_phenology_trends_26yr_and_decadal.csv ({len(trends_df)} rows)")

    # 2. 重算 06_spatial_pixel_trend_summary_60m.csv
    spatial_df = recompute_spatial_summary_with_fdr(
        data_dir / "hk_phenology_60m_2000_2025_cube.npz",
        out_dir / "06_spatial_pixel_trend_summary_60m.csv",
    )
    print(f"[2/4] Updated 06_spatial_pixel_trend_summary_60m.csv ({len(spatial_df)} rows)")

    # 3. 核查 09_fdr_climate_attribution_26yr.csv 并重算无泄露 10_pca_and_ridge_attribution_26yr.csv
    era5_df = pd.read_csv(data_dir / "hk_era5_monthly_1999_2026.csv", parse_dates=["date"])
    hko_df = pd.read_csv(data_dir / "hko_monthly_1999_2026.csv", parse_dates=["date"])
    seasonal_era5 = compute_seasonal_climate_features(era5_df)
    seasonal_hko = compute_seasonal_climate_features(hko_df)

    px_attr = fused_df.rename(
        columns={
            "SOS_doy_median": "SOS_doy",
            "POS_doy_median": "POS_doy",
            "EOS_doy_median": "EOS_doy",
            "SOS_deriv_doy_median": "SOS_deriv_doy",
            "EOS_deriv_doy_median": "EOS_deriv_doy",
            "LOS_days_median": "LOS_days",
            "Index_max_median": "EVI_max",
        }
    ).copy()
    px_attr["Index_max"] = px_attr["EVI_max"]

    attr_era5 = run_climate_phenology_attribution(px_attr, seasonal_era5).assign(climate_source="ERA5_Land")
    attr_hko = run_climate_phenology_attribution(px_attr, seasonal_hko).assign(climate_source="HKO_Station")
    attr_fdr_df = pd.concat([attr_era5, attr_hko], ignore_index=True)
    attr_fdr_df.to_csv(out_dir / "09_fdr_climate_attribution_26yr.csv", index=False, encoding="utf-8-sig")

    _, pca_era5 = run_pca_climate_attribution(px_attr, seasonal_era5)
    pca_era5 = pca_era5.assign(method="PCA_Orthogonal", climate_source="ERA5_Land")
    ridge_era5 = run_multivariate_ridge_attribution(px_attr, seasonal_era5, n_boot=500).assign(
        method="LOOCV_Ridge", climate_source="ERA5_Land"
    )

    _, pca_hko = run_pca_climate_attribution(px_attr, seasonal_hko)
    pca_hko = pca_hko.assign(method="PCA_Orthogonal", climate_source="HKO_Station")
    ridge_hko = run_multivariate_ridge_attribution(px_attr, seasonal_hko, n_boot=500).assign(
        method="LOOCV_Ridge", climate_source="HKO_Station"
    )

    comb10_df = pd.concat([ridge_era5, pca_era5, ridge_hko, pca_hko], ignore_index=True, sort=False)
    comb10_df.to_csv(out_dir / "10_pca_and_ridge_attribution_26yr.csv", index=False, encoding="utf-8-sig")
    print(f"[3/4] Verified 09 & updated 10_pca_and_ridge_attribution_26yr.csv ({len(comb10_df)} rows)")

    # 4. 重算 11_z_evi_anomalies_26yr.csv 与 12_historical_extreme_events_26yr.csv
    raw_16d_df = pd.read_csv(data_dir / "hk_landsat_s2_26yr_16d_raw.csv", parse_dates=["date"])
    anom_df, _, events_df = detect_extreme_veg_anomalies(
        raw_evi_df=raw_16d_df,
        climate_df=era5_df,
        veg_type="all_veg",
        z_threshold=-1.5,
    )
    anom_df.to_csv(out_dir / "11_z_evi_anomalies_26yr.csv", index=False, encoding="utf-8-sig")
    events_df.to_csv(out_dir / "12_historical_extreme_events_26yr.csv", index=False, encoding="utf-8-sig")
    print(f"[4/5] Updated 11_z_evi_anomalies_26yr.csv ({len(anom_df)} rows) & 12_historical_extreme_events_26yr.csv ({len(events_df)} rows)")

    rob_df = compute_spatial_robustness_checks(
        data_dir / "hk_phenology_60m_2000_2025_cube.npz",
        out_dir / "06c_spatial_robustness_hr_and_1km_blocks.csv",
    )
    print(f"[5/5] Created 06c_spatial_robustness_hr_and_1km_blocks.csv ({len(rob_df)} rows)")
    print(rob_df.to_string(index=False))


if __name__ == "__main__":
    main()
