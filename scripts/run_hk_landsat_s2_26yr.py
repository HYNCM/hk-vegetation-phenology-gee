"""香港 26 年（2000–2025）Landsat + Sentinel-2 跨代融合长时序物候与气候归因主流程脚本（v4.0 基线 + v5.2 评审修订）。

核心升级（响应顶级遥感专家同行评审意见）：
1. 校准重构：废除针对 C1/LaSRC 的外部通带转换，构建 C2/Sen2Cor(B8A) 原生分位数 Reduced Major Axis (RMA) 级联线性校准（L7->OLI、L5->L7->OLI、S2_B8A->OLI）；
2. 密度消融与完整年门限：收紧完整年标准（qc_retention>=75% 且 order2>=50%，自动剔除仅 66% 的 2012 崩坏年），新增 EqualDensity_Fused 等密度采样消融轨剥离 S2 引入密度偏差；
3. 地形校正敏度试验：新增陡坡（坡度>=10°）纯林地冬季同季经验 C 参数 SCS+C 地形校正对照试验；
4. 物候导数法解耦：增设不依赖动态阈值振幅的解析一阶导数拐点指标（SOS_deriv_doy, EOS_deriv_doy）；
5. 气象交叉验证与独立 FDR 池：自动拉取香港天文台（HKO）官方百年日/月实测数据集校验 ERA5-Land，并将主 BH-FDR 检验池重构为空间互斥的林地与草地；
6. 无漂移 Z-EVI：对同季节槽位先执行 Theil-Sen 线性去趋势再计算标准分与事件净降幅，彻底消除 26 年变绿漂移对近期台风/寒潮的掩盖。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, theilslopes

from gee_ts.attribution import (
    benjamini_hochberg_fdr,
    detect_extreme_veg_anomalies,
    hamed_rao_modified_mk,
    plot_extreme_events_resilience,
    run_climate_phenology_attribution,
    run_multivariate_ridge_attribution,
    run_pca_climate_attribution,
)
from gee_ts.climate import (
    CLIMATE_LABELS_ZH,
    CLIMATE_VARS,
    SEASON_LABELS_ZH,
    compute_climate_trends,
    compute_seasonal_climate_features,
    extract_era5_monthly_hk,
    fetch_hko_official_monthly,
    validate_era5_against_hko,
)
from gee_ts.config import init_gee
from gee_ts.landsat_fusion import (
    DEFAULT_RMA_CALIB_PARAMS,
    build_regional_16d_df_from_halfmonth_grids,
    calibrate_cross_sensor_rma_hk,
    compute_pixelwise_sen_mk_cube,
    download_halfmonth_evi_archive,
    download_hk_static_grid,
    extract_modis_26yr_validation,
    fit_cross_year_harmonic_local,
    run_steep_slope_scsc_experiment,
    solve_phenology_subdaily_from_coefs,
    summarize_pheno_grid_by_veg_type,
)
from gee_ts.phenology import extract_ensemble_phenology, plot_ensemble_phenology
from gee_ts.roi import (
    VEG_CLASS_MAP,
    VEG_LABELS_ZH,
    compute_longterm_mask_retention_stats,
    load_roi_geometry,
)


def _configure_cn_font() -> None:
    """配置 matplotlib 中文字体，确保保存图片无乱码。"""
    matplotlib.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Heiti TC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="运行香港 2000-2025（26年）Landsat + Sentinel-2 融合研究流程 v4.0")
    parser.add_argument("--geojson", type=Path, default=Path("data/hong_kong.geojson"), help="香港矢量边界")
    parser.add_argument("--start-year", type=int, default=2000, help="起始年份，默认 2000")
    parser.add_argument("--end-year", type=int, default=2025, help="结束年份，默认 2025")
    parser.add_argument("--scale", type=int, default=60, help="像元级空间分辨率（米），默认 60")
    parser.add_argument(
        "--cube-npz",
        type=Path,
        default=Path("data/hk_phenology_60m_2000_2025_cube.npz"),
        help="26 年 60m 像元物候立方体压缩归档路径",
    )
    parser.add_argument(
        "--raw-16d-csv",
        type=Path,
        default=Path("data/hk_landsat_s2_26yr_16d_raw.csv"),
        help="26 年校准融合半月区域 EVI 时序路径",
    )
    parser.add_argument(
        "--era5-csv",
        type=Path,
        default=Path("data/hk_era5_monthly_1999_2026.csv"),
        help="香港陆地边界 ERA5-Land 月度气象路径",
    )
    parser.add_argument(
        "--hko-csv",
        type=Path,
        default=Path("data/hko_monthly_1999_2026.csv"),
        help="香港天文台官方百年开放月度气象路径",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hk_phenology"), help="最终成果目录")
    parser.add_argument("--force-refresh", action="store_true", help="忽略已有 v4 缓存并全部重算")
    return parser.parse_args()


def _solve_track_from_halfmonths(
    years: list[int],
    hm_by_year: dict[int, np.ndarray],
    static_grid: dict[str, np.ndarray],
    track_name: str,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """对半月 EVI 栅格序列在本地执行跨年谐波拟合与 0.1 天精度亚天物候反演（含解析导数拐点）。"""
    lt_mask = static_grid["lt_mask"] > 0.5
    lc_grid = static_grid["lc"]
    h, w = lt_mask.shape
    t_len = len(years)

    cube_metrics = [
        "SOS_doy",
        "POS_doy",
        "EOS_doy",
        "SOS_deriv_doy",
        "EOS_deriv_doy",
        "LOS_days",
        "Index_max",
        "Index_amp",
        "fit_R2",
    ]
    cubes = {m: np.full((t_len, h, w), np.nan, dtype=np.float32) for m in cube_metrics}
    rows: list[dict] = []

    for t_i, yr in enumerate(years):
        coefs = fit_cross_year_harmonic_local(hm_by_year=hm_by_year, year=yr, valid_mask=lt_mask)
        pmaps = solve_phenology_subdaily_from_coefs(
            coef_dict=coefs,
            valid_mask=lt_mask,
            threshold=0.20,
            min_r2=0.25,
            min_win=6,
        )
        for m in cube_metrics:
            cubes[m][t_i] = pmaps[m]
        yr_rows = summarize_pheno_grid_by_veg_type(
            pheno_maps=pmaps,
            lc_grid=lc_grid,
            lt_mask_grid=static_grid["lt_mask"],
            year=yr,
            sensor_track=track_name,
            veg_class_map=VEG_CLASS_MAP,
        )
        rows.extend(yr_rows)

    df = pd.DataFrame(rows).sort_values(["veg_type", "year"]).reset_index(drop=True)
    return df, cubes


def _compute_trends_periods(df: pd.DataFrame, track_name: str) -> pd.DataFrame:
    """分全周期（剔除不完整年 / 含全样本敏感性对照）及前后时段计算 Theil-Sen 与 MK 趋势。"""
    periods = [
        ("2000-2025 (全周期_剔除缺测年)", 2000, 2025, True),
        ("2000-2024 (去2025末端敏感性对照)", 2000, 2024, True),
        ("2000-2011 (前12年L5+L7期)", 2000, 2011, True),
        ("2013-2025 (后13年OLI+S2期)", 2013, 2025, True),
        ("2000-2025 (全样本含2012敏感性对照)", 2000, 2025, False),
    ]
    metrics = [
        "SOS_doy_median",
        "POS_doy_median",
        "EOS_doy_median",
        "SOS_deriv_doy_median",
        "EOS_deriv_doy_median",
        "LOS_days_median",
        "Index_max_median",
        "Index_amp_median",
    ]
    rows: list[dict] = []

    for vt, grp_v in df.groupby("veg_type", sort=False):
        for p_lbl, y0, y1, only_complete in periods:
            sub = grp_v.loc[(grp_v["year"] >= y0) & (grp_v["year"] <= y1)].copy()
            if only_complete:
                sub = sub.loc[sub["is_complete_year"] == True]  # noqa: E712
            sub = sub.sort_values("year")
            if len(sub) < 4:
                continue
            x = sub["year"].to_numpy(float)
            for col in metrics:
                if col not in sub.columns:
                    continue
                y = sub[col].to_numpy(float)
                ok = np.isfinite(y)
                if np.sum(ok) < 4:
                    continue
                _, tau, p_val, p_hr, ess_f = hamed_rao_modified_mk(x[ok], y[ok])
                res = theilslopes(y[ok], x[ok])
                sig = "变化不显著"
                if not np.isnan(p_val):
                    if p_val < 0.05:
                        sig = "显著上升/推迟 (p<0.05)" if res.slope > 0 else "显著下降/提前 (p<0.05)"
                    elif p_val < 0.10:
                        sig = "弱上升/推迟 (p<0.10)" if res.slope > 0 else "弱下降/提前 (p<0.10)"
                rows.append(
                    {
                        "sensor_track": track_name,
                        "veg_type": vt,
                        "veg_label": VEG_LABELS_ZH.get(str(vt), str(vt)),
                        "period": p_lbl,
                        "only_complete_years": only_complete,
                        "metric": col.replace("_median", ""),
                        "n_years": int(np.sum(ok)),
                        "mean_val": round(float(np.mean(y[ok])), 4),
                        "sen_slope": round(float(res.slope), 5),
                        "kendall_tau": round(float(tau), 4) if not np.isnan(tau) else np.nan,
                        "p_value": round(float(p_val), 5) if not np.isnan(p_val) else np.nan,
                        "hamed_rao_p_value": round(float(p_hr), 5) if not np.isnan(p_hr) else np.nan,
                        "ess_factor": round(float(ess_f), 3) if not np.isnan(ess_f) else np.nan,
                        "trend_summary": sig,
                    }
                )
    return pd.DataFrame(rows)


def _summarize_spatial_pixel_trends(
    years: np.ndarray,
    fused_cubes: dict[str, np.ndarray],
    static_grid: dict[str, np.ndarray],
    valid_year_mask: np.ndarray,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """仅基于完整年切片计算全港 60m 逐像元均值与 Theil-Sen/MK 空间趋势栅格，并按植被/地形汇总。"""
    trend_maps: dict[str, np.ndarray] = {}
    summary_rows: list[dict] = []

    lt_bool = static_grid["lt_mask"] > 0.5
    lc = np.rint(static_grid["lc"]).astype(int)
    elev = static_grid["elev"]
    slope = static_grid["slope"]
    aspect = static_grid["aspect"]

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

    valid_yrs = years[valid_year_mask]
    for metric in ["SOS_doy", "EOS_doy", "EOS_deriv_doy", "LOS_days", "Index_max"]:
        cube = fused_cubes[metric][valid_year_mask]
        mean_2d = np.nanmean(cube, axis=0).astype(np.float32)
        sen_2d, p_2d = compute_pixelwise_sen_mk_cube(valid_yrs, cube, min_valid_years=min(17, len(valid_yrs)))
        ok_all = lt_bool & np.isfinite(p_2d) & np.isfinite(sen_2d)
        q_2d = np.full_like(p_2d, np.nan)
        if np.any(ok_all):
            q_2d[ok_all] = benjamini_hochberg_fdr(p_2d[ok_all])
        trend_maps[f"{metric}_mean26"] = mean_2d
        trend_maps[f"{metric}_sen26"] = sen_2d
        trend_maps[f"{metric}_mkp26"] = p_2d
        trend_maps[f"{metric}_fdrq26"] = q_2d

        for zkind, zcode, zlabel, zmask in zones:
            ok = zmask & np.isfinite(sen_2d) & np.isfinite(p_2d)
            n_px = int(np.sum(ok))
            if n_px == 0:
                continue
            sv = sen_2d[ok]
            pv = p_2d[ok]
            qv = q_2d[ok]
            mv = mean_2d[ok]
            summary_rows.append(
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

    return trend_maps, pd.DataFrame(summary_rows)


def _extract_calib_params_from_01(out01_df: pd.DataFrame) -> dict[str, float]:
    """从 01 摘要表中安全恢复 RMA 一阶校准参数字典。"""
    params = dict(DEFAULT_RMA_CALIB_PARAMS)
    rma_rows = out01_df.loc[out01_df["calibration_stage"].astype(str).str.contains("RMA", na=False)]
    mapping = [
        ("Landsat 5", "l5"),
        ("Landsat 7", "l7"),
        ("Sentinel-2", "s2"),
    ]
    for pattern, key in mapping:
        sub = rma_rows.loc[rma_rows["item"].astype(str).str.contains(pattern, na=False)]
        if not sub.empty:
            params[f"{key}_scale"] = float(sub["rma_slope"].iloc[0])
            params[f"{key}_offset"] = float(sub["rma_intercept"].iloc[0])
    return params


def _plot_fig01_harmonization_and_modis(
    pairs_df: pd.DataFrame,
    calib_params: dict[str, float],
    fused_df: pd.DataFrame,
    pure_ls_df: pd.DataFrame,
    eq_df: pd.DataFrame,
    modis_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """绘制三传感器 C2 分位数 RMA 校准残差/振幅比消除检验与 26 年多源 EVI 一致性图。"""
    _configure_cn_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=170)

    # 左图：Raw vs Offset-Only vs RMA-Linear 对参考传感器的偏差分布
    pair_specs = [
        ("L7_vs_OLI", "l7", "L7 ETM+\n(vs OLI)"),
        ("L5_vs_L7", "l5_rel_l7", "L5 TM\n(vs L7)"),
        ("S2_B8A_vs_OLI", "s2", "S2 B8A\n(vs OLI)"),
    ]
    box_data = []
    box_labels = []
    box_colors = []
    for pg, pk, lbl_short in pair_specs:
        sub = pairs_df.loc[pairs_df["pair_group"] == pg]
        if sub.empty:
            continue
        raw_src = sub["src_evi"].to_numpy(float)
        ref = sub["ref_evi"].to_numpy(float)
        off_val = float(np.median(ref - raw_src))
        if pk == "l5_rel_l7":
            # L5 相对 OLI 的级联转回相对 L7 检验直连一致性
            s_l7 = max(calib_params.get("l7_scale", 1.0), 1e-6)
            o_l7 = calib_params.get("l7_offset", 0.0)
            rma_pred = (calib_params["l5_scale"] * raw_src + calib_params["l5_offset"] - o_l7) / s_l7
        else:
            rma_pred = calib_params[f"{pk}_scale"] * raw_src + calib_params[f"{pk}_offset"]

        box_data.extend([raw_src - ref, (raw_src + off_val) - ref, rma_pred - ref])
        box_labels.extend([f"{lbl_short}\nRaw", "仅中值\n平移", "RMA\n一阶校准"])
        box_colors.extend(["#adb5bd", "#fdae6b", "#1b7837"])

    if box_data:
        bp = ax1.boxplot(box_data, patch_artist=True, tick_labels=box_labels, showfliers=False, widths=0.56)
        for patch, clr in zip(bp["boxes"], box_colors):
            patch.set_facecolor(clr)
            patch.set_alpha(0.78)
        for med in bp["medians"]:
            med.set_color("#212529")
            med.set_linewidth(1.8)
        ax1.axhline(0.0, color="#c92a2a", linestyle="--", lw=1.3, label="零偏差基准线 (ΔEVI = 0)")
    ax1.tick_params(axis="x", labelsize=8.0)
    ax1.set_title("Collection 2 原生跨传感器分位数 RMA 校准检验 (SD比严格对齐 1.00)", fontsize=11.0)
    ax1.set_ylabel("ΔEVI (待校准传感器 − 参考传感器)", fontsize=10)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.5)

    # 右图：2000-2025 多源峰值 EVI 一致性（2012 崩坏年空心标注）
    f_all = fused_df.loc[fused_df["veg_type"] == "all_veg"].sort_values("year")
    l_all = pure_ls_df.loc[pure_ls_df["veg_type"] == "all_veg"].sort_values("year")
    e_all = eq_df.loc[eq_df["veg_type"] == "all_veg"].sort_values("year")
    m_df = modis_df.sort_values("year")

    f_comp = f_all.loc[f_all["is_complete_year"] == True]  # noqa: E712
    f_bad = f_all.loc[f_all["is_complete_year"] != True]  # noqa: E712

    ax2.plot(f_comp["year"], f_comp["Index_max_median"], "o-", color="#1b7837", lw=2.2, markersize=5, label="主轨：RMA 融合 (剔除不完整年)")
    if not f_bad.empty:
        ax2.plot(f_bad["year"], f_bad["Index_max_median"], "o", mfc="white", mec="#c92a2a", mew=1.8, markersize=7, label="质控剔除年 (如 2012 ETM+ 缺测)")
    e_comp = e_all.loc[e_all["is_complete_year"] == True]  # noqa: E712
    l_comp = l_all.loc[l_all["is_complete_year"] == True]  # noqa: E712
    ax2.plot(e_comp["year"], e_comp["Index_max_median"], "d-.", color="#08519c", lw=1.4, markersize=4, alpha=0.85, label="等密度融合消融轨 (2019+限32obs)")
    ax2.plot(l_comp["year"], l_comp["Index_max_median"], "s--", color="#d95f02", lw=1.5, markersize=4, alpha=0.85, label="纯 Landsat 5/7/8/9 对照轨")
    ax2.plot(m_df["year"], m_df["mod13q1_p90_evi"], "^:", color="#7570b3", lw=1.8, markersize=4.8, label="独立基准：MODIS MOD13Q1 P90 EVI")

    mg_md = pd.merge(f_comp[["year", "Index_max_median"]], m_df[["year", "mod13q1_p90_evi"]], on="year").dropna()
    r_fm = pearsonr(mg_md["Index_max_median"], mg_md["mod13q1_p90_evi"])[0] if len(mg_md) >= 3 else np.nan
    r_det_fm = np.nan
    if len(mg_md) >= 5:
        from gee_ts.attribution import detrend_series
        yrs_m = mg_md["year"].to_numpy(float)
        r_det_fm = pearsonr(detrend_series(yrs_m, mg_md["Index_max_median"]), detrend_series(yrs_m, mg_md["mod13q1_p90_evi"]))[0]

    ax2.axvline(2012.5, color="#adb5bd", linestyle="-.", lw=1.0)
    ax2.axvline(2018.5, color="#adb5bd", linestyle="-.", lw=1.0)
    ax2.set_title(f"26 年多源绿度年际一致性\n(vs MODIS 原始 r={r_fm:+.3f}, 去趋势 r={r_det_fm:+.3f})", fontsize=11.0)
    ax2.set_xlabel("年份", fontsize=10)
    ax2.set_ylabel("峰值 / P90 EVI", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.suptitle("图 1：Collection 2 分位数 RMA 级联校准检验与 26 年多源独立一致性验证", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _plot_fig02_phenology_26yr(
    fused_df: pd.DataFrame,
    pure_ls_df: pd.DataFrame,
    eq_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """绘制 26 年像元先行物候演变：并列主轨、等密度消融轨与纯 Landsat 轨，标示 2012 剔除与真实斜率。"""
    _configure_cn_font()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8), dpi=170, sharex=True)

    f_all = fused_df.loc[fused_df["veg_type"] == "all_veg"].sort_values("year")
    f_comp = f_all.loc[f_all["is_complete_year"] == True]  # noqa: E712
    f_bad = f_all.loc[f_all["is_complete_year"] != True]  # noqa: E712
    e_comp = eq_df.loc[(eq_df["veg_type"] == "all_veg") & (eq_df["is_complete_year"] == True)].sort_values("year")  # noqa: E712
    l_comp = pure_ls_df.loc[(pure_ls_df["veg_type"] == "all_veg") & (pure_ls_df["is_complete_year"] == True)].sort_values("year")  # noqa: E712

    panels = [
        (axes[0, 0], "SOS_doy", "生长季开始期 SOS (DOY)"),
        (axes[0, 1], "EOS_doy", "生长季结束期 EOS (DOY)"),
        (axes[1, 0], "LOS_days", "生长季长度 LOS (天)"),
        (axes[1, 1], "Index_max", "年度峰值 EVI (Index_max)"),
    ]

    for ax, col, title in panels:
        med_c, p25_c, p75_c = f"{col}_median", f"{col}_p25", f"{col}_p75"
        ax.fill_between(f_comp["year"], f_comp[p25_c], f_comp[p75_c], color="#1b7837", alpha=0.14, label="空间 IQR (P25-P75)")
        ax.plot(f_comp["year"], f_comp[med_c], "o-", color="#1b7837", lw=2.1, markersize=4.6, label="主轨 RMA 融合 (Fused)")
        if not f_bad.empty:
            ax.plot(f_bad["year"], f_bad[med_c], "o", mfc="white", mec="#c92a2a", mew=1.8, markersize=6.8, label="剔除不完整年 (2012)")
        ax.plot(e_comp["year"], e_comp[med_c], "d-.", color="#08519c", lw=1.6, markersize=4.0, alpha=0.88, label="等密度融合消融轨")
        ax.plot(l_comp["year"], l_comp[med_c], "s--", color="#d95f02", lw=1.4, markersize=3.8, alpha=0.82, label="纯 Landsat 对照轨")

        x = f_comp["year"].to_numpy(float)
        y = f_comp[med_c].to_numpy(float)
        res = theilslopes(y, x)
        _, pv = kendalltau(x, y)
        ax.plot(x, res.intercept + res.slope * x, color="#c92a2a", lw=1.7, linestyle="-.", label=f"26年趋势: {res.slope:+.4f}/年 (p={pv:.3f})")

        # 后 13 年 (2013-2025) 主轨 vs 等密度 趋势对照
        sub_p13_f = f_comp.loc[f_comp["year"] >= 2013]
        sub_p13_e = e_comp.loc[e_comp["year"] >= 2013]
        s13_f = theilslopes(sub_p13_f[med_c], sub_p13_f["year"]).slope if len(sub_p13_f) >= 4 else np.nan
        p13_f = kendalltau(sub_p13_f["year"], sub_p13_f[med_c])[1] if len(sub_p13_f) >= 4 else np.nan
        s13_e = theilslopes(sub_p13_e[med_c], sub_p13_e["year"]).slope if len(sub_p13_e) >= 4 else np.nan
        p13_e = kendalltau(sub_p13_e["year"], sub_p13_e[med_c])[1] if len(sub_p13_e) >= 4 else np.nan

        ax.axvline(2012.5, color="#868e96", linestyle=":", lw=1.1)
        ax.axvline(2018.5, color="#adb5bd", linestyle=":", lw=1.0)
        ax.set_title(
            f"{title}\n2013–2025 斜率: 主轨 {s13_f:+.3f}/yr (p={p13_f:.2f}) | 等密度 {s13_e:+.3f}/yr (p={p13_e:.2f})",
            fontsize=10.3,
        )
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.3, loc="best", ncol=2)

    axes[1, 0].set_xlabel("年份 (2000–2025)", fontsize=10.5)
    axes[1, 1].set_xlabel("年份 (2000–2025)", fontsize=10.5)
    fig.suptitle("图 2：香港 26 年三轨物候演变与观测密度消融对照（剔除 2012 缺测崩溃年）", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _plot_fig03_spatial_maps(
    geojson_path: Path,
    static_grid: dict[str, np.ndarray],
    trend_maps: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """绘制全港 60m 多年平均物候与逐像元 Theil-Sen 趋势空间分布地图（剔除 2012 年后重算）。"""
    _configure_cn_font()
    hk_gdf = gpd.read_file(geojson_path).to_crs(epsg=32650)

    x_arr = static_grid["x"]
    y_arr = static_grid["y"]
    valid_xy = (x_arr > 0) & (y_arr > 0)
    dx = 60.0
    x_min = float(np.min(x_arr[valid_xy])) - 0.5 * dx
    x_max = float(np.max(x_arr[valid_xy])) + 0.5 * dx
    y_min = float(np.min(y_arr[valid_xy])) - 0.5 * dx
    y_max = float(np.max(y_arr[valid_xy])) + 0.5 * dx

    origin = "upper" if y_arr[0, 0] > y_arr[-1, 0] else "lower"
    extent = [x_min, x_max, y_min, y_max]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.2), dpi=170)

    def _draw_panel(ax, img_2d: np.ndarray, title: str, cmap: str, vmin: float, vmax: float, cbar_lbl: str, sig_mask: np.ndarray | None = None):
        hk_gdf.plot(ax=ax, facecolor="#f1f3f5", edgecolor="#495057", linewidth=0.7, zorder=1)
        im = ax.imshow(img_2d, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, origin=origin, interpolation="nearest", zorder=2)
        if sig_mask is not None and np.any(sig_mask):
            ok_tot = int(np.sum(np.isfinite(img_2d)))
            sig_pct = np.sum(sig_mask) / ok_tot * 100.0 if ok_tot > 0 else 0.0
            ax.text(
                0.02, 0.04, f"p<0.05 显著像元占比: {sig_pct:.1f}%",
                transform=ax.transAxes, fontsize=8.8,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#adb5bd", alpha=0.88),
                zorder=4,
            )
        hk_gdf.boundary.plot(ax=ax, edgecolor="#212529", linewidth=0.65, zorder=3)
        ax.set_title(title, fontsize=11.5)
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
        cbar.set_label(cbar_lbl, fontsize=9)

    sos_m = trend_maps["SOS_doy_mean26"]
    sos_t = trend_maps["SOS_doy_sen26"]
    sos_p = trend_maps["SOS_doy_mkp26"]
    evi_m = trend_maps["Index_max_mean26"]
    evi_t = trend_maps["Index_max_sen26"]
    evi_p = trend_maps["Index_max_mkp26"]

    _draw_panel(
        axes[0, 0], sos_m, "多年平均生长季开始期 (SOS_doy)",
        "YlGnBu", float(np.nanpercentile(sos_m, 5)), float(np.nanpercentile(sos_m, 95)), "年积日 (DOY)"
    )
    _draw_panel(
        axes[0, 1], sos_t * 10.0, "SOS 26年变化速率 (天/十年，负值=提前)",
        "RdBu_r", -8.0, 8.0, "Sen 斜率 (天/10年)",
        sig_mask=np.isfinite(sos_p) & (sos_p < 0.05),
    )
    _draw_panel(
        axes[1, 0], evi_m, "多年平均峰值 EVI (Index_max)",
        "YlGn", float(np.nanpercentile(evi_m, 5)), float(np.nanpercentile(evi_m, 95)), "峰值 EVI"
    )
    _draw_panel(
        axes[1, 1], evi_t * 10.0, "峰值 EVI 26年变化速率 (/十年，正值=显著变绿)",
        "BrBG", -0.045, 0.045, "Sen 斜率 (EVI/10年)",
        sig_mask=np.isfinite(evi_p) & (evi_p < 0.05),
    )

    fig.suptitle("图 3：香港 60m 分辨率 26 年（剔除 2012 年）植被物候空间格局与逐像元变化趋势图", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _plot_fig04_ablation_and_scsc(
    fused_df: pd.DataFrame,
    pure_ls_df: pd.DataFrame,
    eq_df: pd.DataFrame,
    scsc_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """绘制 S2 密度消融偏差检验（2019–2025 重叠期）及陡坡林地 SCS+C 地形辐射校正对照实验图。"""
    _configure_cn_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=170)

    # 左图：2019-2025 年重叠期 Fused 与 EqualDensity_Fused 相对 Pure_Landsat 的 SOS/EOS 偏差对比
    f19 = fused_df.loc[(fused_df["veg_type"] == "all_veg") & (fused_df["year"] >= 2019)].sort_values("year")
    e19 = eq_df.loc[(eq_df["veg_type"] == "all_veg") & (eq_df["year"] >= 2019)].sort_values("year")
    l19 = pure_ls_df.loc[(pure_ls_df["veg_type"] == "all_veg") & (pure_ls_df["year"] >= 2019)].sort_values("year")

    mg_fl = pd.merge(f19, l19, on="year", suffixes=("_f", "_l"))
    mg_el = pd.merge(e19, l19, on="year", suffixes=("_e", "_l"))
    if not mg_fl.empty and not mg_el.empty:
        yrs = mg_fl["year"].to_numpy()
        d_sos_raw = (mg_fl["SOS_doy_median_f"] - mg_fl["SOS_doy_median_l"]).to_numpy()
        d_sos_eq = (mg_el["SOS_doy_median_e"] - mg_el["SOS_doy_median_l"]).to_numpy()
        ax1.bar(yrs - 0.18, d_sos_raw, width=0.34, color="#e03131", alpha=0.80, label=f"全量融合 − 纯Landsat (均值={np.mean(d_sos_raw):+.2f}天)")
        ax1.bar(yrs + 0.18, d_sos_eq, width=0.34, color="#08519c", alpha=0.82, label=f"等密度融合 − 纯Landsat (均值={np.mean(d_sos_eq):+.2f}天)")
        ax1.axhline(0.0, color="#212529", linestyle="--", lw=1.2)
    ax1.set_title("2019–2025 S2 观测密度引入造成的 SOS 系统偏差剥离实验", fontsize=11.0)
    ax1.set_xlabel("年份 (2019–2025 重叠期)", fontsize=10)
    ax1.set_ylabel("ΔSOS_doy (相对纯 Landsat 对照轨，天)", fontsize=10)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8.3)

    # 右图：陡坡纯林地（坡度>=10°）SCS+C 地形辐射校正前后 南/北坡物候差异对比
    if not scsc_df.empty:
        raw_mask = scsc_df["correction"].astype(str).str.contains("未校正", na=False)
        cor_mask = scsc_df["correction"].astype(str).str.contains("SCS", na=False)
        raw_s = scsc_df.loc[raw_mask & (scsc_df["zone_code"] == "steep_south")].iloc[0]
        raw_n = scsc_df.loc[raw_mask & (scsc_df["zone_code"] == "steep_north")].iloc[0]
        cor_s = scsc_df.loc[cor_mask & (scsc_df["zone_code"] == "steep_south")].iloc[0]
        cor_n = scsc_df.loc[cor_mask & (scsc_df["zone_code"] == "steep_north")].iloc[0]
        cats = ["未校正 SOS", "SCS+C 校正 SOS", "未校正 EOS", "SCS+C 校正 EOS"]
        s_vals = [raw_s["SOS_doy_median"], cor_s["SOS_doy_median"], raw_s["EOS_doy_median"], cor_s["EOS_doy_median"]]
        n_vals = [raw_n["SOS_doy_median"], cor_n["SOS_doy_median"], raw_n["EOS_doy_median"], cor_n["EOS_doy_median"]]
        xp = np.arange(len(cats))
        ax2.bar(xp - 0.18, s_vals, width=0.34, color="#f08c00", alpha=0.85, label="陡坡阳坡林地 (南坡 135°–225°)")
        ax2.bar(xp + 0.18, n_vals, width=0.34, color="#2b8cbe", alpha=0.85, label="陡坡阴坡林地 (北坡 315°–45°)")
        for idx_x, sv, nv in zip(xp, s_vals, n_vals):
            diff_sn = nv - sv
            ax2.text(idx_x, max(sv, nv) + 6, f"Δ(北-南)={diff_sn:+.1f}天", ha="center", fontsize=8.2, color="#212529")
        ax2.set_xticks(xp)
        ax2.set_xticklabels(cats, fontsize=8.8)
        ax2.set_ylim(0, max(max(s_vals), max(n_vals)) * 1.18)
    ax2.set_title("陡坡纯林地 (坡度≥10°, 2019-2024 OLI) SCS+C 地形辐射校正对照", fontsize=11.0)
    ax2.set_ylabel("中位物候期 (DOY)", fontsize=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.suptitle("图 4：S2 采样密度伪趋势剥离试验与陡坡太阳几何阴影 SCS+C 灵敏度检验", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _plot_fig05_fdr_and_ridge(
    attr_df: pd.DataFrame,
    ridge_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """绘制互斥林地/草地（含导数法 EOS_deriv_doy 敏感性对照）BH-FDR 热图与 LOOCV 岭回归图。"""
    _configure_cn_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.4), dpi=170)

    # 聚焦主源 ERA5-Land 空间互斥的 forest 与 grass，加入 forest EOS_deriv_doy 复核行
    era5_attr = attr_df.loc[attr_df["climate_source"] == "ERA5_Land"].copy()
    sub_a = era5_attr.loc[
        (era5_attr["veg_type"].isin(["forest", "grass"]))
        & (
            (era5_attr["pheno_metric"].isin(["SOS_doy", "EVI_max", "EOS_doy"]))
            | ((era5_attr["veg_type"] == "forest") & (era5_attr["pheno_metric"] == "EOS_deriv_doy"))
        )
    ].copy()

    metric_zh = {
        "SOS_doy": "SOS(阈值)",
        "EVI_max": "峰值EVI",
        "EOS_doy": "EOS(阈值)",
        "EOS_deriv_doy": "EOS(导数解耦)",
    }
    veg_zh = {"forest": "林地", "grass": "草地"}
    season_zh = {"winter_pre": "前冬", "spring_pre": "春季", "growing_peak": "夏季", "autumn_pre": "秋季"}
    sub_a["row_label"] = (
        sub_a["veg_type"].map(veg_zh)
        + " | "
        + sub_a["pheno_metric"].map(metric_zh)
        + " ("
        + sub_a["season"].map(season_zh)
        + ")"
    )
    piv_r = sub_a.pivot(index="row_label", columns="climate_var", values="r_detrend")
    piv_p = sub_a.pivot(index="row_label", columns="climate_var", values="p_detrend")
    piv_q = sub_a.pivot(index="row_label", columns="climate_var", values="q_detrend")
    cols = [c for c in CLIMATE_VARS if c in piv_r.columns]
    piv_r, piv_p, piv_q = piv_r[cols], piv_p[cols], piv_q[cols]

    im = ax1.imshow(piv_r.to_numpy(float), cmap="RdBu_r", vmin=-0.88, vmax=0.88, aspect="auto")
    ax1.set_xticks(np.arange(len(cols)))
    ax1.set_xticklabels([CLIMATE_LABELS_ZH.get(c, c).split(" ")[0] for c in cols], rotation=15, ha="right", fontsize=9)
    ax1.set_yticks(np.arange(len(piv_r)))
    ax1.set_yticklabels(piv_r.index.tolist(), fontsize=8.3)
    for i in range(len(piv_r)):
        for j in range(len(cols)):
            rv, pv, qv = piv_r.iloc[i, j], piv_p.iloc[i, j], piv_q.iloc[i, j]
            if np.isnan(rv):
                txt = "-"
            else:
                mk = "**" if qv < 0.05 else ("†" if qv < 0.10 else ("*" if pv < 0.05 else ""))
                txt = f"{rv:+.2f}{mk}"
            clr = "white" if (not np.isnan(rv) and abs(rv) > 0.50) else "#212529"
            ax1.text(j, i, txt, ha="center", va="center", color=clr, fontsize=8.0)
    cbar = fig.colorbar(im, ax=ax1, shrink=0.78)
    cbar.set_label("去趋势 Pearson r", fontsize=9)
    ax1.set_title("林地 vs 草地气候归因热图 (** q<0.05, † q<0.10, * 名义 p<0.05)", fontsize=10.8)

    era5_ridge = ridge_df.loc[ridge_df["climate_source"] == "ERA5_Land"] if "climate_source" in ridge_df.columns else ridge_df
    if not era5_ridge.empty:
        best_grp = (
            era5_ridge.groupby(["veg_type", "pheno_metric", "season"], as_index=False)["loocv_R2"]
            .first()
            .sort_values("loocv_R2", ascending=False)
            .iloc[0]
        )
        sub_rg = era5_ridge.loc[
            (era5_ridge["veg_type"] == best_grp["veg_type"])
            & (era5_ridge["pheno_metric"] == best_grp["pheno_metric"])
            & (era5_ridge["season"] == best_grp["season"])
        ].sort_values("std_beta")

        yp = np.arange(len(sub_rg))
        clrs = ["#1b7837" if ex else "#868e96" for ex in sub_rg["ci_excludes_zero"]]
        betas = sub_rg["std_beta"].to_numpy()
        err_l = np.maximum(betas - sub_rg["ci_low"].to_numpy(), 0.0)
        err_h = np.maximum(sub_rg["ci_high"].to_numpy() - betas, 0.0)
        ax2.barh(yp, betas, xerr=[err_l, err_h], color=clrs, height=0.55, capsize=4, alpha=0.85)
        ax2.axvline(0, color="#495057", lw=1.0)
        ax2.set_yticks(yp)
        ax2.set_yticklabels([CLIMATE_LABELS_ZH.get(c, c).split(" ")[0] for c in sub_rg["climate_var"]], fontsize=9.5)
        for idx_y, b_val, pct in zip(yp, betas, sub_rg["rel_contrib_pct"]):
            ax2.text(
                b_val + (0.02 if b_val >= 0 else -0.02),
                idx_y + 0.25,
                f"β={b_val:+.2f} ({pct:.1f}%)",
                ha="left" if b_val >= 0 else "right",
                fontsize=8.2,
            )
        x_pad_l = min(float(sub_rg["ci_low"].min()) - 0.10, -0.52)
        x_pad_r = max(float(sub_rg["ci_high"].max()) + 0.14, 0.58)
        ax2.set_xlim(x_pad_l, x_pad_r)
        ax2.set_xlabel("去趋势标准化岭回归系数 β (±95% Bootstrap CI)", fontsize=9.5)
        ax2.set_title(
            f"最优解释模型岭回归分解：{veg_zh.get(best_grp['veg_type'], best_grp['veg_type'])} {best_grp['pheno_metric']}\n"
            f"({SEASON_LABELS_ZH.get(best_grp['season'], best_grp['season'])}, 模型 R²={sub_rg['model_R2'].iloc[0]:.2f}, LOOCV R²={best_grp['loocv_R2']:.2f})",
            fontsize=10.6,
        )
        ax2.grid(True, axis="x", linestyle=":", alpha=0.5)

    fig.suptitle("图 5：空间互斥植被去冗余 BH-FDR 检验、导数法 EOS 复核与 LOOCV 岭回归归因", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def main() -> int:
    """执行香港 26 年 Landsat + Sentinel-2 长时序融合研究主流程 v4.0。"""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    years = list(range(args.start_year, args.end_year + 1))

    try:
        settings = init_gee()
    except Exception as exc:
        print(f"[GEE 初始化失败] {exc}")
        return 1

    print(f"GEE 初始化成功（Project: {settings.project_id}）")
    roi = load_roi_geometry(args.geojson)
    tmp_v4_dir = Path("data/_tmp_v4_cache")

    # 预先复用已存在的静态格网（避免重跑耗时的 10 年 Dynamic World 静态图下载）
    existing_static_npz = args.cube_npz if args.cube_npz.exists() else None
    static_grid = download_hk_static_grid(
        args.geojson, cache_dir=tmp_v4_dir, existing_cube_npz=existing_static_npz
    )

    # 1. 五重长期稳定植被掩膜统计 + Collection 2 原生跨传感器分位数 RMA 级联校准
    print("\n=== [1/7] 2000-2025 五重掩膜统计与 Collection 2 原生分位数 RMA 校准 ===", flush=True)
    out01_csv = args.output_dir / "01_longterm_mask_and_sensor_harmonization.csv"
    pairs_cache = Path("data/sensor_rma_quantile_pairs_240m.csv")

    v4_01_ready = False
    if out01_csv.exists() and pairs_cache.exists() and not args.force_refresh:
        probe_01 = pd.read_csv(out01_csv)
        if "rma_slope" in probe_01.columns and probe_01["calibration_stage"].astype(str).str.contains("RMA", na=False).any():
            v4_01_ready = True

    if v4_01_ready:
        print(f"  检测到 v4 掩膜与 RMA 校准表，直接加载：{out01_csv}", flush=True)
        out01_df = pd.read_csv(out01_csv)
        pairs_df = pd.read_csv(pairs_cache)
        calib_params = _extract_calib_params_from_01(out01_df)
    else:
        mask_stats = compute_longterm_mask_retention_stats(roi, scale=args.scale, start_year=args.start_year, end_year=args.end_year)
        calib_sum_df, pairs_df, calib_params = calibrate_cross_sensor_rma_hk(
            roi=roi,
            static_grid=static_grid,
            checkpoint_pairs_csv=pairs_cache,
        )
        mask_rows = [
            {
                "category": "掩膜保留率统计",
                "item": f"静态 WorldCover -> 短期 DW -> 长期五重掩膜({args.start_year}-{args.end_year})",
                "overlap_period": f"{args.start_year}-{args.end_year}",
                "calibration_stage": "五重锁定掩膜过滤",
                "count_or_pairs": mask_stats["longterm_2000_2025_pixels"],
                "mbe_vs_ref": mask_stats["longterm_retention_pct"],
                "median_bias_vs_ref": np.nan,
                "rmse_vs_ref": mask_stats["hansen_loss_removed_pct"],
                "pearson_r": mask_stats["jrc_water_removed_pct"],
                "sd_ratio_pred_to_ref": mask_stats["early_2000_nonveg_removed_pct"],
                "rma_slope": np.nan,
                "rma_intercept": np.nan,
                "note": (
                    f"WC基准={mask_stats['worldcover_pixels']}像元, DW保留={mask_stats['dw_retention_pct']}%, "
                    f"26年长期保留={mask_stats['longterm_retention_pct']}% (Hansen损失={mask_stats['hansen_loss_removed_pct']}%, "
                    f"JRC水体={mask_stats['jrc_water_removed_pct']}%, 2000早期非植被={mask_stats['early_2000_nonveg_removed_pct']}%)"
                ),
            }
        ]
        calib_rows = [
            {
                "category": "跨代光谱校准",
                "item": r["sensor_pair"],
                "overlap_period": r["overlap_period"],
                "calibration_stage": r["calibration_stage"],
                "count_or_pairs": r["n_quantile_pairs"],
                "mbe_vs_ref": r["mbe_vs_ref"],
                "median_bias_vs_ref": r["median_bias_vs_ref"],
                "rmse_vs_ref": r["rmse_vs_ref"],
                "pearson_r": r["pearson_r"],
                "sd_ratio_pred_to_ref": r["sd_ratio_pred_to_ref"],
                "rma_slope": r["rma_slope"],
                "rma_intercept": r["rma_intercept"],
                "note": f"中值偏差={r['median_bias_vs_ref']:+.5f}; SD比={r['sd_ratio_pred_to_ref']:.4f}",
            }
            for _, r in calib_sum_df.iterrows()
        ]
        pd.DataFrame(mask_rows + calib_rows).to_csv(out01_csv, index=False, encoding="utf-8-sig")
        print(
            f"  -> RMA 校准系数: L5=({calib_params['l5_scale']:.4f}, {calib_params['l5_offset']:+.4f}), "
            f"L7=({calib_params['l7_scale']:.4f}, {calib_params['l7_offset']:+.4f}), "
            f"S2=({calib_params['s2_scale']:.4f}, {calib_params['s2_offset']:+.4f})",
            flush=True,
        )

    # 2. 60m 半月 EVI 三轨分片下载与本地亚天精度反演
    print(f"\n=== [2/7] {args.start_year}-{args.end_year} 60m 亚天物候反演（RMA主轨 + 纯Landsat + 等密度消融轨） ===", flush=True)
    v4_cube_ready = False
    if args.cube_npz.exists() and args.raw_16d_csv.exists() and not args.force_refresh:
        try:
            with zipfile.ZipFile(args.cube_npz, "r") as zchk:
                if zchk.testzip() is not None:
                    raise zipfile.BadZipFile("archive CRC check failed")
            with np.load(args.cube_npz) as zf:
                if "fused_EOS_deriv_doy" in zf.files and "eq_SOS_doy" in zf.files:
                    v4_cube_ready = True
        except Exception as exc:
            print(f"  [警告] 检测到立方体归档 {args.cube_npz} 损坏或不完整 ({exc})，将自动删除并从本地半月缓存重建...", flush=True)
            args.cube_npz.unlink(missing_ok=True)

    fused_hm_by_year = None
    out02_csv = args.output_dir / "02_pixel_first_phenology_26yr_fused.csv"
    out03_csv = args.output_dir / "03_pixel_first_phenology_26yr_pure_landsat.csv"

    if v4_cube_ready and out02_csv.exists() and out03_csv.exists():
        print(f"  检测到已有 v4 完整 26 年 60m 立方体归档：{args.cube_npz}，直接加载...", flush=True)
        with np.load(args.cube_npz) as zf:
            cube_keys = ["SOS_doy", "POS_doy", "EOS_doy", "SOS_deriv_doy", "EOS_deriv_doy", "LOS_days", "Index_max", "Index_amp", "fit_R2"]
            fused_cubes = {k: zf[f"fused_{k}"] for k in cube_keys}
            eq_cubes = {"SOS_doy": zf["eq_SOS_doy"], "EOS_doy": zf["eq_EOS_doy"]}
        fused_df = pd.read_csv(out02_csv)
        track03_df = pd.read_csv(out03_csv)
        pure_ls_df = track03_df.loc[track03_df["sensor_track"] == "Pure_Landsat"].copy()
        eq_df = track03_df.loc[track03_df["sensor_track"] == "EqualDensity_Fused"].copy()
    else:
        fused_hm_by_year, pure_ls_hm_by_year, eq_density_hm_by_year = download_halfmonth_evi_archive(
            start_year=args.start_year,
            end_year=args.end_year,
            calib_params=calib_params,
            cache_dir=tmp_v4_dir,
        )

        print("  正在本地 NumPy 求解三轨 26 年跨年谐波拟合与 0.1 天亚天物候（含一阶导数拐点）...", flush=True)
        fused_df, fused_cubes = _solve_track_from_halfmonths(years, fused_hm_by_year, static_grid, "Fused_L5789_S2")
        pure_ls_df, _ = _solve_track_from_halfmonths(years, pure_ls_hm_by_year, static_grid, "Pure_Landsat")
        eq_df, eq_cubes = _solve_track_from_halfmonths(years, eq_density_hm_by_year, static_grid, "EqualDensity_Fused")

        fused_df.to_csv(out02_csv, index=False, encoding="utf-8-sig")
        pd.concat([pure_ls_df, eq_df], ignore_index=True).to_csv(out03_csv, index=False, encoding="utf-8-sig")

    # 3. MODIS 2000-2025 26 年独立单一传感器基准
    print("\n=== [3/7] 提取 MODIS MOD13Q1 & MCD12Q2 2000-2025 全周期独立基准 ===", flush=True)
    modis_csv = args.output_dir / "04_modis_26yr_independent_validation.csv"
    if args.force_refresh and modis_csv.exists():
        modis_csv.unlink()
    modis_df = extract_modis_26yr_validation(
        roi=roi, static_grid=static_grid, start_year=args.start_year, end_year=args.end_year, checkpoint_csv=modis_csv
    )

    # 4. 26 年趋势检验 + 60m 空间逐像元趋势（剔除缺测崩溃年）+ 陡坡 SCS+C 对照
    print("\n=== [4/7] 计算多轨趋势检验、60m 空间趋势与陡坡 SCS+C 地形校正对照实验 ===", flush=True)
    tr_fused = _compute_trends_periods(fused_df, "Fused_L5789_S2")
    tr_eq = _compute_trends_periods(eq_df, "EqualDensity_Fused")
    tr_ls = _compute_trends_periods(pure_ls_df, "Pure_Landsat")
    trends_all_df = pd.concat([tr_fused, tr_eq, tr_ls], ignore_index=True)
    trends_all_df.to_csv(args.output_dir / "05_phenology_trends_26yr_and_decadal.csv", index=False, encoding="utf-8-sig")

    f_all_chk = fused_df.loc[fused_df["veg_type"] == "all_veg"].set_index("year")["is_complete_year"]
    valid_year_mask = np.asarray([bool(f_all_chk.get(yr, False)) for yr in years], dtype=bool)
    excluded_yrs = [yr for yr, ok in zip(years, valid_year_mask) if not ok]
    print(f"  -> 严格完整年门限已排除低保留率年份: {excluded_yrs} (剩余 {int(np.sum(valid_year_mask))} 个完整年用于空间与归因)", flush=True)

    trend_maps, spatial_sum_df = _summarize_spatial_pixel_trends(
        np.asarray(years, dtype=float), fused_cubes, static_grid, valid_year_mask
    )
    spatial_sum_df.to_csv(args.output_dir / "06_spatial_pixel_trend_summary_60m.csv", index=False, encoding="utf-8-sig")

    scsc_csv = args.output_dir / "06b_steep_slope_scsc_experiment.csv"
    if args.force_refresh and scsc_csv.exists():
        scsc_csv.unlink()
    scsc_df = run_steep_slope_scsc_experiment(
        static_grid=static_grid, cache_dir=tmp_v4_dir, start_year=2019, end_year=2024, checkpoint_csv=scsc_csv
    )

    if not v4_cube_ready or args.force_refresh:
        payload = {"years": np.asarray(years, dtype=np.int32), "valid_year_mask": valid_year_mask}
        for k, arr in static_grid.items():
            payload[f"static_{k}"] = arr
        for k, arr in fused_cubes.items():
            payload[f"fused_{k}"] = arr
        payload["eq_SOS_doy"] = eq_cubes["SOS_doy"]
        payload["eq_EOS_doy"] = eq_cubes["EOS_doy"]
        for k, arr in trend_maps.items():
            payload[f"trend_{k}"] = arr
        args.cube_npz.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = args.cube_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, **payload)
        with zipfile.ZipFile(tmp_npz, "r") as zchk:
            bad_item = zchk.testzip()
            if bad_item is not None:
                raise IOError(f"cube.npz 写入后 CRC 校验失败: {bad_item}")
        tmp_npz.replace(args.cube_npz)
        print(f"  -> 已原子归档并校验通过 v4 26 年 60m 物候立方体：{args.cube_npz}", flush=True)

    # 5. 26 年区域半月校准 EVI 时序 & 跨年 Double Logistic 集合
    print("\n=== [5/7] 2000-2025 区域校准 EVI 时序聚合与跨年 Double Logistic 三算法集合 ===", flush=True)
    if fused_hm_by_year is not None or not args.raw_16d_csv.exists() or args.force_refresh:
        if fused_hm_by_year is None:
            fused_hm_by_year, _, _ = download_halfmonth_evi_archive(
                start_year=args.start_year, end_year=args.end_year, calib_params=calib_params, cache_dir=tmp_v4_dir
            )
        raw_16d_df = build_regional_16d_df_from_halfmonth_grids(
            fused_hm_by_year=fused_hm_by_year,
            static_grid=static_grid,
            start_year=args.start_year,
            end_year=args.end_year,
            output_csv=args.raw_16d_csv,
        )
    else:
        raw_16d_df = pd.read_csv(args.raw_16d_csv, parse_dates=["date"])

    _, ens_df, _ = extract_ensemble_phenology(
        raw_16d_df, value_col="evi", veg_type="all_veg", min_valid_periods=10, min_span_days=250
    )
    ens_df.loc[ens_df["year"].isin(excluded_yrs), "is_complete_year"] = False
    ens_df.to_csv(args.output_dir / "07_ensemble_cross_year_26yr.csv", index=False, encoding="utf-8-sig")

    # 6. ERA5-Land + HKO 官方百年数据集双源交叉验证与双源气候归因
    print("\n=== [6/7] 提取 ERA5-Land 与香港天文台 (HKO) 官方月报交叉验证并执行归因 ===", flush=True)
    if args.force_refresh or not args.era5_csv.exists():
        era5_df = extract_era5_monthly_hk(
            roi=roi, start_date="1999-12-01", end_date="2026-03-01", land_buffer_m=1500
        )
        args.era5_csv.parent.mkdir(parents=True, exist_ok=True)
        era5_df.to_csv(args.era5_csv, index=False, encoding="utf-8-sig")
    else:
        era5_df = pd.read_csv(args.era5_csv, parse_dates=["date"])

    hko_df = pd.DataFrame()
    try:
        if args.force_refresh or not args.hko_csv.exists():
            hko_df = fetch_hko_official_monthly(args.hko_csv, start_ym="1999-12", end_ym="2026-02")
        else:
            hko_df = pd.read_csv(args.hko_csv, parse_dates=["date"])
    except Exception as exc:
        print(f"  [警告] 拉取 HKO 官方月报失败，仅使用 ERA5-Land 归因: {exc}", flush=True)

    seasonal_era5 = compute_seasonal_climate_features(era5_df)
    clim_trends_era5 = compute_climate_trends(seasonal_era5, start_year=args.start_year, end_year=args.end_year)
    clim_trends_era5["climate_source"] = "ERA5_Land"
    clim_trend_frames = [clim_trends_era5]

    if not hko_df.empty:
        val_hko_df = validate_era5_against_hko(era5_df, hko_df, start_year=args.start_year, end_year=args.end_year)
        val_hko_df.to_csv(args.output_dir / "08b_era5_vs_hko_validation.csv", index=False, encoding="utf-8-sig")
        seasonal_hko = compute_seasonal_climate_features(hko_df)
        clim_trends_hko = compute_climate_trends(seasonal_hko, start_year=args.start_year, end_year=args.end_year)
        clim_trends_hko["climate_source"] = "HKO_Station"
        clim_trend_frames.append(clim_trends_hko)
    else:
        seasonal_hko = pd.DataFrame()

    pd.concat(clim_trend_frames, ignore_index=True).to_csv(
        args.output_dir / "08_climate_trends_26yr.csv", index=False, encoding="utf-8-sig"
    )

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
    _, pca_era5 = run_pca_climate_attribution(px_attr, seasonal_era5)
    pca_era5 = pca_era5.assign(method="PCA_Orthogonal", climate_source="ERA5_Land")
    ridge_era5 = run_multivariate_ridge_attribution(px_attr, seasonal_era5, n_boot=500).assign(
        method="LOOCV_Ridge", climate_source="ERA5_Land"
    )

    attr_frames = [attr_era5]
    comb10_frames = [ridge_era5, pca_era5]
    if not seasonal_hko.empty:
        attr_hko = run_climate_phenology_attribution(px_attr, seasonal_hko).assign(climate_source="HKO_Station")
        _, pca_hko = run_pca_climate_attribution(px_attr, seasonal_hko)
        pca_hko = pca_hko.assign(method="PCA_Orthogonal", climate_source="HKO_Station")
        ridge_hko = run_multivariate_ridge_attribution(px_attr, seasonal_hko, n_boot=500).assign(
            method="LOOCV_Ridge", climate_source="HKO_Station"
        )
        attr_frames.append(attr_hko)
        comb10_frames.extend([ridge_hko, pca_hko])

    attr_fdr_df = pd.concat(attr_frames, ignore_index=True)
    attr_fdr_df.to_csv(args.output_dir / "09_fdr_climate_attribution_26yr.csv", index=False, encoding="utf-8-sig")
    pd.concat(comb10_frames, ignore_index=True, sort=False).to_csv(
        args.output_dir / "10_pca_and_ridge_attribution_26yr.csv", index=False, encoding="utf-8-sig"
    )

    # 7. 无漂移 Z-EVI 极端天气恢复力诊断 & 6 张出版级高清中文图绘制
    print("\n=== [7/7] 逐槽去趋势无漂移 Z-EVI 极端天气冲击评估与可视化制图 ===")
    anom_df, _, events_df = detect_extreme_veg_anomalies(
        raw_evi_df=raw_16d_df, climate_df=era5_df, veg_type="all_veg", z_threshold=-1.5
    )
    anom_df.to_csv(args.output_dir / "11_z_evi_anomalies_26yr.csv", index=False, encoding="utf-8-sig")
    events_df.to_csv(args.output_dir / "12_historical_extreme_events_26yr.csv", index=False, encoding="utf-8-sig")

    _plot_fig01_harmonization_and_modis(
        pairs_df, calib_params, fused_df, pure_ls_df, eq_df, modis_df,
        args.output_dir / "fig01_sensor_harmonization_and_modis_26yr.png",
    )
    _plot_fig02_phenology_26yr(
        fused_df, pure_ls_df, eq_df, args.output_dir / "fig02_phenology_26yr_subdaily_and_decadal.png"
    )
    _plot_fig03_spatial_maps(
        args.geojson, static_grid, trend_maps,
        args.output_dir / "fig03_spatial_maps_hk_60m_mean_and_trend.png",
    )
    _plot_fig04_ablation_and_scsc(
        fused_df, pure_ls_df, eq_df, scsc_df,
        args.output_dir / "fig04_density_ablation_and_ensemble_26yr.png",
    )
    _plot_fig05_fdr_and_ridge(
        attr_fdr_df, ridge_era5, args.output_dir / "fig05_climate_attribution_26yr_fdr_ridge.png"
    )
    plot_extreme_events_resilience(
        anom_df, era5_df.assign(climate_source="ERA5-Land"), events_df,
        args.output_dir / "fig06_extreme_events_resilience_26yr.png",
    )

    # 自动清理下载产生的临时碎片缓存目录（保留持久化分位数配对表）
    if tmp_v4_dir.is_dir():
        shutil.rmtree(tmp_v4_dir)

    print("\n================ 香港 26 年（2000–2025）v4.0 评审升级核心核查摘要 ================")
    print("1) 三轨 2013-2025 SOS 趋势对比 (验证 S2 观测密度对返青期表观斜率的贡献):")
    sub_sos13 = trends_all_df.loc[
        (trends_all_df["veg_type"] == "all_veg")
        & (trends_all_df["metric"] == "SOS_doy")
        & (trends_all_df["period"].str.startswith("2013-2025"))
    ]
    print(sub_sos13[["sensor_track", "n_years", "sen_slope", "p_value", "trend_summary"]].to_string(index=False))

    print("\n2) 陡坡林地 SCS+C 地形辐射校正前 vs 后 南北坡差异:")
    if not scsc_df.empty:
        print(
            scsc_df[
                ["correction", "zone_code", "n_pixels_60m", "winter_EVI_median", "SOS_doy_median", "EOS_doy_median", "SOS_deriv_doy_median"]
            ].to_string(index=False)
        )

    print("\n3) ERA5-Land 去冗余主池最显著气候驱动因子 (Top 8 by q_detrend, 含导数法 EOS 复核):")
    sub_top = attr_era5.loc[attr_era5["fdr_pool"] == "forest_grass_independent"].sort_values("q_detrend").head(8)
    print(sub_top[["veg_type", "pheno_metric", "season", "climate_var", "r_detrend", "q_detrend", "summary"]].to_string(index=False))

    print("\n4) 去趋势无漂移 Z-EVI 五大极端事件净冲击:")
    print(events_df[["event_name", "event_date", "min_z_evi", "min_z_evi_undetr", "drop_pct", "recovery_days"]].to_string(index=False))
    print(f"\n全部升级表格与图表 (01-12, 06b, 08b, fig01-fig06) 已生成至：{args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
