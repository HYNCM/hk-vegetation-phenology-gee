"""香港植被物候气候驱动归因、去趋势偏相关与极端天气恢复力诊断模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm, pearsonr, spearmanr, t as student_t, theilslopes

from gee_ts.climate import CLIMATE_LABELS_ZH, CLIMATE_VARS, SEASON_LABELS_ZH
from gee_ts.roi import VEG_LABELS_ZH


def _configure_cn_font() -> None:
    """配置 matplotlib 中文字体，避免中文字符显示为方块。"""
    matplotlib.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Heiti TC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def detrend_series(years: np.ndarray, values: np.ndarray) -> np.ndarray:
    """对时间序列执行线性去趋势，返回残差数组以消除单调共变造成的伪相关。"""
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    valid = (~np.isnan(x)) & (~np.isnan(y))
    out = np.full_like(y, np.nan, dtype=float)
    if valid.sum() < 2:
        return out
    if np.ptp(x[valid]) < 1e-12:
        out[valid] = y[valid] - np.mean(y[valid])
        return out
    slope, intercept = np.polyfit(x[valid], y[valid], 1)
    out[valid] = y[valid] - (slope * x[valid] + intercept)
    return out


def partial_corr_first_order(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    extra_df_loss: int = 0,
) -> tuple[float, float]:
    """计算控制协变量 z 后 x 与 y 的一阶偏相关系数及双侧 t 检验 p 值。

    当 x、y、z 已预先进行线性去趋势时，应传入 extra_df_loss=1（有效自由度 df = n - 4）。
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    za = np.asarray(z, dtype=float)
    mask = (~np.isnan(xa)) & (~np.isnan(ya)) & (~np.isnan(za))
    n = int(mask.sum())
    df = n - 3 - int(extra_df_loss)
    if df < 1:
        return np.nan, np.nan

    xv, yv, zv = xa[mask], ya[mask], za[mask]
    if np.ptp(xv) < 1e-12 or np.ptp(yv) < 1e-12:
        return np.nan, np.nan

    if np.ptp(zv) < 1e-12:
        rx = xv - np.mean(xv)
        ry = yv - np.mean(yv)
    else:
        bx = np.polyfit(zv, xv, 1)
        by = np.polyfit(zv, yv, 1)
        rx = xv - (bx[0] * zv + bx[1])
        ry = yv - (by[0] * zv + by[1])

    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan, np.nan

    r = float(np.corrcoef(rx, ry)[0, 1])
    r = float(np.clip(r, -1.0, 1.0))
    if abs(r) >= 1.0 - 1e-12:
        return r, 0.0

    t_stat = abs(r) * np.sqrt(df / (1.0 - r * r))
    p_val = float(2.0 * student_t.sf(t_stat, df=df))
    return r, p_val


def benjamini_hochberg_fdr(p_values: np.ndarray | list[float]) -> np.ndarray:
    """执行 Benjamini-Hochberg 错误发现率（FDR）多重假设检验校正。"""
    p_arr = np.asarray(p_values, dtype=float)
    q_arr = np.full_like(p_arr, np.nan, dtype=float)
    valid_mask = ~np.isnan(p_arr)
    m = int(valid_mask.sum())
    if m == 0:
        return q_arr

    valid_p = p_arr[valid_mask]
    order = np.argsort(valid_p)
    ranks = np.arange(1, m + 1, dtype=float)
    sorted_q = valid_p[order] * m / ranks
    # 从大到小累进取最小值以保证校正后 q 值单调非递减
    monotone_q = np.minimum.accumulate(sorted_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)

    unsorted_q = np.empty_like(monotone_q)
    unsorted_q[order] = monotone_q
    q_arr[valid_mask] = unsorted_q
    return q_arr


def hamed_rao_modified_mk(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """执行 Hamed & Rao (1998) 自相关修正 Mann-Kendall 检验与 Theil-Sen 斜率估计。

    Returns:
        (sen_slope, kendall_tau, p_std, p_hamed_rao, ess_factor)
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    n = len(ya)
    if n < 4:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    order = np.argsort(xa)
    xa, ya = xa[order], ya[order]

    ts = theilslopes(ya, xa)
    tau, p_std = kendalltau(xa, ya)

    s_stat = 0.0
    for i in range(n - 1):
        s_stat += float(np.sum(np.sign(ya[i + 1 :] - ya[i])))
    var_s = n * (n - 1.0) * (2.0 * n + 5.0) / 18.0

    resid = ya - ts.slope * xa
    ranks = pd.Series(resid).rank().to_numpy(dtype=float)
    r_mean = float(np.mean(ranks))
    denom = float(np.sum((ranks - r_mean) ** 2))
    n_ns = 1.0
    if denom > 1e-12:
        thr = 1.96 / np.sqrt(n)
        for k in range(1, n - 1):
            rho_k = float(np.sum((ranks[:-k] - r_mean) * (ranks[k:] - r_mean)) / denom)
            if abs(rho_k) > thr:
                n_ns += (2.0 / (n * (n - 1.0) * (n - 2.0))) * (n - k) * (n - k - 1.0) * (n - k - 2.0) * rho_k

    if n_ns <= 1.0 + 1e-12:
        p_hr = float(p_std)
    else:
        var_s_mod = var_s * n_ns
        if s_stat > 0:
            z_mod = (s_stat - 1.0) / np.sqrt(var_s_mod)
        elif s_stat < 0:
            z_mod = (s_stat + 1.0) / np.sqrt(var_s_mod)
        else:
            z_mod = 0.0
        p_hr = float(2.0 * norm.sf(abs(z_mod)))
    return float(ts.slope), float(tau), float(p_std), p_hr, float(max(n_ns, 1.0))


def _pearson_with_df(x: np.ndarray, y: np.ndarray, df_loss: int = 2) -> tuple[float, float]:
    """计算 Pearson 相关系数并在指定自由度损失 df_loss 下执行双侧 t 检验。"""
    mask = (~np.isnan(x)) & (~np.isnan(y))
    n = int(mask.sum())
    df = n - df_loss
    if df < 1 or np.ptp(x[mask]) < 1e-12 or np.ptp(y[mask]) < 1e-12:
        return np.nan, np.nan
    r = float(np.corrcoef(x[mask], y[mask])[0, 1])
    r = float(np.clip(r, -1.0, 1.0))
    if abs(r) >= 1.0 - 1e-12:
        return r, 0.0
    t_stat = abs(r) * np.sqrt(df / (1.0 - r * r))
    return r, float(2.0 * student_t.sf(t_stat, df=df))


def run_climate_phenology_attribution(
    annual_pheno_df: pd.DataFrame,
    seasonal_climate_df: pd.DataFrame,
    target_specs: Optional[list[dict]] = None,
) -> pd.DataFrame:
    """对年度物候指标与 ERA5-Land 季节气候特征执行相关、去趋势相关与一阶偏相关归因。"""
    if annual_pheno_df.empty or seasonal_climate_df.empty:
        return pd.DataFrame()

    if target_specs is None:
        # 主独立 FDR 检验池仅采用空间互斥的林地与草地（all_veg 与导数法作为独立参考池）
        target_specs = [
            {"veg_type": "forest", "metric": "SOS_doy", "seasons": ["winter_pre", "spring_pre"], "fdr_pool": "forest_grass_independent"},
            {"veg_type": "forest", "metric": "EVI_max", "seasons": ["spring_pre", "growing_peak"], "fdr_pool": "forest_grass_independent"},
            {"veg_type": "forest", "metric": "EOS_doy", "seasons": ["growing_peak", "autumn_pre"], "fdr_pool": "forest_grass_independent"},
            {"veg_type": "grass", "metric": "SOS_doy", "seasons": ["winter_pre", "spring_pre"], "fdr_pool": "forest_grass_independent"},
            {"veg_type": "grass", "metric": "EVI_max", "seasons": ["spring_pre", "growing_peak"], "fdr_pool": "forest_grass_independent"},
            {"veg_type": "grass", "metric": "EOS_doy", "seasons": ["growing_peak", "autumn_pre"], "fdr_pool": "forest_grass_independent"},
            {"veg_type": "all_veg", "metric": "SOS_doy", "seasons": ["winter_pre", "spring_pre"], "fdr_pool": "all_veg_reference"},
            {"veg_type": "all_veg", "metric": "EVI_max", "seasons": ["spring_pre", "growing_peak"], "fdr_pool": "all_veg_reference"},
            {"veg_type": "all_veg", "metric": "EOS_doy", "seasons": ["growing_peak", "autumn_pre"], "fdr_pool": "all_veg_reference"},
            {"veg_type": "forest", "metric": "EOS_deriv_doy", "seasons": ["growing_peak", "autumn_pre"], "fdr_pool": "deriv_sensitivity"},
            {"veg_type": "grass", "metric": "EOS_deriv_doy", "seasons": ["growing_peak", "autumn_pre"], "fdr_pool": "deriv_sensitivity"},
            {"veg_type": "all_veg", "metric": "EOS_deriv_doy", "seasons": ["growing_peak", "autumn_pre"], "fdr_pool": "deriv_sensitivity"},
        ]

    complete_pheno = annual_pheno_df.loc[annual_pheno_df["is_complete_year"] == True].copy()  # noqa: E712
    records: list[dict] = []

    for spec in target_specs:
        veg_t = spec["veg_type"]
        metric = spec["metric"]
        fdr_pool = spec.get("fdr_pool", "forest_grass_independent")
        if metric not in complete_pheno.columns:
            continue

        sub_ph = complete_pheno.loc[complete_pheno["veg_type"] == veg_t, ["year", metric]].dropna()
        if sub_ph.empty:
            continue

        for season in spec["seasons"]:
            sub_cl = seasonal_climate_df.loc[seasonal_climate_df["season"] == season]
            merged = pd.merge(sub_ph, sub_cl, on="year", how="inner").sort_values("year")
            if len(merged) < 4:
                continue

            yrs = merged["year"].to_numpy(dtype=float)
            y_raw = merged[metric].to_numpy(dtype=float)
            if np.isnan(y_raw).any() or np.ptp(y_raw) < 1e-12:
                continue
            y_det = detrend_series(yrs, y_raw)

            for c_var in CLIMATE_VARS:
                if c_var not in merged.columns:
                    continue
                x_raw = merged[c_var].to_numpy(dtype=float)
                if np.isnan(x_raw).any() or np.ptp(x_raw) < 1e-12:
                    continue

                r_raw, p_raw = pearsonr(x_raw, y_raw)
                sp_rho, sp_p = spearmanr(x_raw, y_raw)

                x_det = detrend_series(yrs, x_raw)
                # 去趋势消耗 1 个自由度：去趋势 Pearson 检验有效自由度为 n - 3
                r_det, p_det = _pearson_with_df(x_det, y_det, df_loss=3)

                # 去趋势后一阶偏相关：再消耗 1 个控制变量自由度（df = n - 4）
                ctrl_var = "precip_mm" if c_var == "temp_c" else "temp_c"
                if ctrl_var in merged.columns and not np.isnan(merged[ctrl_var].to_numpy(dtype=float)).any():
                    z_det = detrend_series(yrs, merged[ctrl_var].to_numpy(dtype=float))
                    pr, pp = partial_corr_first_order(x_det, y_det, z_det, extra_df_loss=1)
                else:
                    pr, pp = np.nan, np.nan

                records.append(
                    {
                        "fdr_pool": fdr_pool,
                        "veg_type": veg_t,
                        "veg_label": VEG_LABELS_ZH.get(veg_t, veg_t),
                        "pheno_metric": metric,
                        "season": season,
                        "season_desc": SEASON_LABELS_ZH.get(season, season),
                        "climate_var": c_var,
                        "climate_desc": CLIMATE_LABELS_ZH.get(c_var, c_var),
                        "control_var": ctrl_var,
                        "n_years": int(len(merged)),
                        "r_raw": round(float(r_raw), 4),
                        "p_raw": round(float(p_raw), 5),
                        "spearman_rho": round(float(sp_rho), 4),
                        "spearman_p": round(float(sp_p), 5),
                        "r_detrend": round(float(r_det), 4) if not np.isnan(r_det) else np.nan,
                        "p_detrend": round(float(p_det), 5) if not np.isnan(p_det) else np.nan,
                        "partial_r": round(float(pr), 4) if not np.isnan(pr) else np.nan,
                        "partial_p": round(float(pp), 5) if not np.isnan(pp) else np.nan,
                    }
                )

    attr_df = pd.DataFrame(records)
    if attr_df.empty:
        return attr_df

    # 按独立检验池分别执行 BH-FDR 多重检验校正，杜绝样本嵌套重复稀释或放大显著性
    attr_df["q_detrend"] = np.nan
    attr_df["q_partial"] = np.nan
    for _, idx_grp in attr_df.groupby("fdr_pool").groups.items():
        idx_arr = list(idx_grp)
        attr_df.loc[idx_arr, "q_detrend"] = np.round(
            benjamini_hochberg_fdr(attr_df.loc[idx_arr, "p_detrend"].to_numpy()), 5
        )
        attr_df.loc[idx_arr, "q_partial"] = np.round(
            benjamini_hochberg_fdr(attr_df.loc[idx_arr, "partial_p"].to_numpy()), 5
        )

    def _classify_fdr(row: pd.Series) -> str:
        qd = row["q_detrend"]
        qp = row["q_partial"]
        pd_val = row["p_detrend"]
        best_q = min([v for v in (qd, qp) if not np.isnan(v)], default=1.0)
        if best_q < 0.05:
            return "FDR 显著 (q<0.05)"
        if best_q < 0.10:
            return "FDR 弱显著 (q<0.10)"
        if not np.isnan(pd_val) and pd_val < 0.05:
            return "仅名义显著 (未过FDR)"
        return "无显著相关性"

    attr_df["summary"] = attr_df.apply(_classify_fdr, axis=1)
    return attr_df


def run_pca_climate_attribution(
    annual_pheno_df: pd.DataFrame,
    seasonal_climate_df: pd.DataFrame,
    target_specs: Optional[list[dict]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对共线季节气候变量执行去趋势 PCA 正交分解，并与物候指标建立正交回归归因。"""
    if annual_pheno_df.empty or seasonal_climate_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    if target_specs is None:
        target_specs = [
            {"veg_type": "forest", "metric": "SOS_doy", "seasons": ["winter_pre", "spring_pre"]},
            {"veg_type": "forest", "metric": "Index_max", "seasons": ["spring_pre", "growing_peak"]},
            {"veg_type": "forest", "metric": "EOS_doy", "seasons": ["growing_peak", "autumn_pre"]},
            {"veg_type": "forest", "metric": "EOS_deriv_doy", "seasons": ["growing_peak", "autumn_pre"]},
            {"veg_type": "grass", "metric": "SOS_doy", "seasons": ["winter_pre", "spring_pre"]},
            {"veg_type": "grass", "metric": "Index_max", "seasons": ["spring_pre", "growing_peak"]},
            {"veg_type": "grass", "metric": "EOS_doy", "seasons": ["growing_peak", "autumn_pre"]},
            {"veg_type": "all_veg", "metric": "SOS_doy", "seasons": ["winter_pre", "spring_pre"]},
            {"veg_type": "all_veg", "metric": "Index_max", "seasons": ["spring_pre", "growing_peak"]},
            {"veg_type": "all_veg", "metric": "EOS_doy", "seasons": ["growing_peak", "autumn_pre"]},
        ]

    complete_pheno = annual_pheno_df.loc[annual_pheno_df["is_complete_year"] == True].copy()  # noqa: E712
    # 兼容 EVI_max / Index_max 命名
    if "Index_max" not in complete_pheno.columns and "EVI_max" in complete_pheno.columns:
        complete_pheno["Index_max"] = complete_pheno["EVI_max"]

    loading_rows: list[dict] = []
    pca_cache: dict[tuple[str, tuple[int, ...], tuple[str, ...]], dict] = {}
    reg_rows: list[dict] = []

    for spec in target_specs:
        veg_t = spec["veg_type"]
        metric = spec["metric"]
        if metric not in complete_pheno.columns:
            continue
        sub_ph = complete_pheno.loc[complete_pheno["veg_type"] == veg_t, ["year", metric]].dropna()
        if sub_ph.empty:
            continue

        for season in spec["seasons"]:
            sub_cl = seasonal_climate_df.loc[seasonal_climate_df["season"] == season]
            merged = pd.merge(sub_ph, sub_cl, on="year", how="inner").sort_values("year")
            if len(merged) < 5:
                continue

            yrs = merged["year"].to_numpy(dtype=float)
            avail_vars = tuple(
                cv
                for cv in CLIMATE_VARS
                if cv in merged.columns
                and not np.isnan(merged[cv].to_numpy(dtype=float)).any()
                and np.ptp(merged[cv].to_numpy(dtype=float)) >= 1e-12
            )
            if len(avail_vars) < 2:
                continue
            yr_key = (season, tuple(merged["year"].astype(int).tolist()), avail_vars)

            if yr_key not in pca_cache:
                det_cols = []
                for cv in avail_vars:
                    d_arr = detrend_series(yrs, merged[cv].to_numpy(dtype=float))
                    std_v = float(np.std(d_arr))
                    det_cols.append((d_arr - np.mean(d_arr)) / (std_v if std_v > 1e-12 else 1.0))
                x_mat = np.column_stack(det_cols)
                u_mat, s_vals, vt_mat = np.linalg.svd(x_mat, full_matrices=False)
                ev_ratio = (s_vals ** 2) / np.sum(s_vals ** 2)
                scores = u_mat * s_vals
                loadings = vt_mat

                # 统一符号约定：若 PC1 对降水载荷为负则翻转，使 PC1 正向代表湿润多雨/低 VPD
                if "precip_mm" in avail_vars:
                    precip_idx = avail_vars.index("precip_mm")
                    if loadings[0, precip_idx] < 0:
                        scores[:, 0] *= -1.0
                        loadings[0, :] *= -1.0

                if "temp_c" in avail_vars and loadings.shape[0] > 1:
                    temp_idx = avail_vars.index("temp_c")
                    if loadings[1, temp_idx] < 0:
                        scores[:, 1] *= -1.0
                        loadings[1, :] *= -1.0

                pca_cache[yr_key] = {"scores": scores, "ev_ratio": ev_ratio}
                for pc_i in range(min(2, loadings.shape[0])):
                    l_row = {
                        "season": season,
                        "season_desc": SEASON_LABELS_ZH.get(season, season),
                        "pc": f"PC{pc_i + 1}",
                        "explained_var_pct": round(float(ev_ratio[pc_i] * 100.0), 2),
                    }
                    for j, cv in enumerate(avail_vars):
                        l_row[f"loading_{cv}"] = round(float(loadings[pc_i, j]), 4)
                    loading_rows.append(l_row)

            pca_info = pca_cache[yr_key]
            y_det = detrend_series(yrs, merged[metric].to_numpy(dtype=float))
            for pc_i in range(min(2, pca_info["scores"].shape[1])):
                pc_score = pca_info["scores"][:, pc_i]
                r_pc, p_pc = _pearson_with_df(pc_score, y_det, df_loss=3)
                reg_rows.append(
                    {
                        "veg_type": veg_t,
                        "pheno_metric": metric,
                        "season": season,
                        "pc": f"PC{pc_i + 1}",
                        "explained_var_pct": round(float(pca_info["ev_ratio"][pc_i] * 100.0), 2),
                        "n_years": int(len(merged)),
                        "r_detrend": round(float(r_pc), 4) if not np.isnan(r_pc) else np.nan,
                        "p_value": round(float(p_pc), 5) if not np.isnan(p_pc) else np.nan,
                    }
                )

    loadings_df = pd.DataFrame(loading_rows)
    pca_reg_df = pd.DataFrame(reg_rows)
    if not pca_reg_df.empty:
        pca_reg_df["q_value"] = np.round(benjamini_hochberg_fdr(pca_reg_df["p_value"].to_numpy()), 5)
    return loadings_df, pca_reg_df


def run_multivariate_ridge_attribution(
    annual_pheno_df: pd.DataFrame,
    seasonal_climate_df: pd.DataFrame,
    target_specs: Optional[list[dict]] = None,
    alphas: Optional[tuple[float, ...]] = None,
    n_boot: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    """对线性去趋势后的多年物候指标与共线季节气候因子执行无泄露 LOOCV 岭回归归因与相对贡献拆解。

    在留一法交叉验证每一折内仅用训练集执行去趋势与 z 标准化（消除信息泄露），
    扩展正则化搜索范围至 [0.1, 316.2]，输出标准化系数 beta、相对贡献率与 Bootstrap 95% 置信区间。
    """
    if annual_pheno_df.empty or seasonal_climate_df.empty:
        return pd.DataFrame()

    if alphas is None:
        alphas = tuple(float(a) for a in np.round(np.logspace(-1, 2.5, 20), 4))

    if target_specs is None:
        target_specs = [
            {"veg_type": "forest", "metric": "SOS_doy", "seasons": ["winter_pre", "spring_pre"]},
            {"veg_type": "forest", "metric": "EVI_max", "seasons": ["spring_pre", "growing_peak"]},
            {"veg_type": "forest", "metric": "EOS_doy", "seasons": ["growing_peak", "autumn_pre"]},
            {"veg_type": "forest", "metric": "EOS_deriv_doy", "seasons": ["growing_peak", "autumn_pre"]},
            {"veg_type": "grass", "metric": "SOS_doy", "seasons": ["winter_pre", "spring_pre"]},
            {"veg_type": "grass", "metric": "EVI_max", "seasons": ["spring_pre", "growing_peak"]},
            {"veg_type": "grass", "metric": "EOS_doy", "seasons": ["growing_peak", "autumn_pre"]},
            {"veg_type": "all_veg", "metric": "SOS_doy", "seasons": ["winter_pre", "spring_pre"]},
            {"veg_type": "all_veg", "metric": "EVI_max", "seasons": ["spring_pre", "growing_peak"]},
            {"veg_type": "all_veg", "metric": "EOS_doy", "seasons": ["growing_peak", "autumn_pre"]},
        ]

    complete_pheno = annual_pheno_df.loc[annual_pheno_df["is_complete_year"] == True].copy()  # noqa: E712
    if "EVI_max" not in complete_pheno.columns and "Index_max" in complete_pheno.columns:
        complete_pheno["EVI_max"] = complete_pheno["Index_max"]
    if "Index_max" not in complete_pheno.columns and "EVI_max" in complete_pheno.columns:
        complete_pheno["Index_max"] = complete_pheno["EVI_max"]

    def _fit_ridge_centered(x_mat: np.ndarray, y_vec: np.ndarray, alpha_val: float) -> tuple[np.ndarray, float]:
        p = x_mat.shape[1]
        xm = np.mean(x_mat, axis=0)
        ym = float(np.mean(y_vec))
        xc = x_mat - xm
        yc = y_vec - ym
        gram = xc.T @ xc + float(alpha_val) * np.eye(p)
        beta_v = np.linalg.solve(gram, xc.T @ yc)
        inter_v = ym - float(xm @ beta_v)
        return beta_v, inter_v

    def _detrend_z_fold(
        yrs_tr: np.ndarray,
        val_tr: np.ndarray,
        yrs_te: Optional[np.ndarray] = None,
        val_te: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, tuple[float, float, float, float]] | tuple[np.ndarray, np.ndarray]:
        sl, ic = np.polyfit(yrs_tr, val_tr, 1)
        r_tr = val_tr - (sl * yrs_tr + ic)
        mu = float(np.mean(r_tr))
        sd = float(np.std(r_tr))
        if sd < 1e-12:
            sd = 1.0
        z_tr = (r_tr - mu) / sd
        if yrs_te is None or val_te is None:
            return z_tr, (float(sl), float(ic), mu, sd)
        r_te = val_te - (sl * yrs_te + ic)
        z_te = (r_te - mu) / sd
        return z_tr, z_te

    rng = np.random.default_rng(random_state)
    records: list[dict] = []

    for spec in target_specs:
        veg_t = spec["veg_type"]
        metric = spec["metric"]
        if metric not in complete_pheno.columns:
            continue
        sub_ph = complete_pheno.loc[complete_pheno["veg_type"] == veg_t, ["year", metric]].dropna()
        if sub_ph.empty:
            continue

        for season in spec["seasons"]:
            sub_cl = seasonal_climate_df.loc[seasonal_climate_df["season"] == season]
            merged = pd.merge(sub_ph, sub_cl, on="year", how="inner").sort_values("year")
            if len(merged) < 8:
                continue

            yrs = merged["year"].to_numpy(dtype=float)
            y_raw = merged[metric].to_numpy(dtype=float)
            if np.isnan(y_raw).any() or np.ptp(y_raw) < 1e-12:
                continue

            valid_vars = [
                cv
                for cv in CLIMATE_VARS
                if cv in merged.columns
                and not np.isnan(merged[cv].to_numpy(dtype=float)).any()
                and np.ptp(merged[cv].to_numpy(dtype=float)) >= 1e-12
            ]
            if len(valid_vars) < 2:
                continue

            x_raw = np.column_stack([merged[cv].to_numpy(dtype=float) for cv in valid_vars])
            n_obs = len(yrs)

            # 折内去趋势与标准化（无泄露 LOOCV）
            null_sq_err = np.empty(n_obs, dtype=float)
            for i in range(n_obs):
                tr = np.ones(n_obs, dtype=bool)
                tr[i] = False
                sl_y0, ic_y0 = np.polyfit(yrs[tr], y_raw[tr], 1)
                null_sq_err[i] = (y_raw[i] - (sl_y0 * yrs[i] + ic_y0)) ** 2
            null_mse = float(np.mean(null_sq_err))

            best_alpha = float(alphas[0])
            best_mse = np.inf
            for al in alphas:
                sq_errs = np.empty(n_obs, dtype=float)
                for i in range(n_obs):
                    tr = np.ones(n_obs, dtype=bool)
                    tr[i] = False
                    yz_tr, (sl_y, ic_y, mu_y, sd_y) = _detrend_z_fold(yrs[tr], y_raw[tr])  # type: ignore[misc]
                    xz_tr_cols, xz_te_vals = [], []
                    for j in range(len(valid_vars)):
                        xtr, xte = _detrend_z_fold(yrs[tr], x_raw[tr, j], yrs[i : i + 1], x_raw[i : i + 1, j])  # type: ignore[misc]
                        xz_tr_cols.append(xtr)
                        xz_te_vals.append(float(xte[0]))
                    xz_tr = np.column_stack(xz_tr_cols)
                    xz_te = np.asarray(xz_te_vals, dtype=float)
                    b_cv, inter_cv = _fit_ridge_centered(xz_tr, yz_tr, float(al))
                    yhat_z = inter_cv + float(xz_te @ b_cv)
                    yhat_raw = (sl_y * yrs[i] + ic_y) + mu_y + sd_y * yhat_z
                    sq_errs[i] = (y_raw[i] - yhat_raw) ** 2
                mse = float(np.mean(sq_errs))
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = float(al)

            # 全样本标准化系数拟合
            yz_full, _ = _detrend_z_fold(yrs, y_raw)  # type: ignore[misc]
            xz_full = np.column_stack([_detrend_z_fold(yrs, x_raw[:, j])[0] for j in range(len(valid_vars))])  # type: ignore[index]
            beta, inter_full = _fit_ridge_centered(xz_full, yz_full, best_alpha)
            y_hat = inter_full + xz_full @ beta
            ss_res = float(np.sum((yz_full - y_hat) ** 2))
            ss_tot = float(np.sum((yz_full - np.mean(yz_full)) ** 2))
            r2_full = 1.0 - ss_res / max(ss_tot, 1e-12)
            r2_cv = 1.0 - best_mse / max(null_mse, 1e-12)

            abs_sum = float(np.sum(np.abs(beta)))
            rel_pct = (np.abs(beta) / abs_sum * 100.0) if abs_sum > 1e-12 else np.zeros_like(beta)

            # 500 次有放回 Bootstrap（重采样后在样本内重新执行线性去趋势与 z 标准化）
            boot_betas = np.empty((n_boot, len(valid_vars)), dtype=float)
            for b_i in range(n_boot):
                idx = rng.integers(0, n_obs, size=n_obs)
                yr_b = yrs[idx]
                if np.ptp(yr_b) < 1e-6:
                    idx = np.arange(n_obs)
                    yr_b = yrs
                yb, _ = _detrend_z_fold(yr_b, y_raw[idx])  # type: ignore[misc]
                xb = np.column_stack([_detrend_z_fold(yr_b, x_raw[idx, j])[0] for j in range(len(valid_vars))])  # type: ignore[index]
                boot_betas[b_i], _ = _fit_ridge_centered(xb, yb, best_alpha)

            ci_low = np.percentile(boot_betas, 2.5, axis=0)
            ci_high = np.percentile(boot_betas, 97.5, axis=0)

            for j, cv in enumerate(valid_vars):
                excludes_zero = bool((ci_low[j] > 0.0) or (ci_high[j] < 0.0))
                records.append(
                    {
                        "veg_type": veg_t,
                        "veg_label": VEG_LABELS_ZH.get(veg_t, veg_t),
                        "pheno_metric": metric,
                        "season": season,
                        "season_desc": SEASON_LABELS_ZH.get(season, season),
                        "climate_var": cv,
                        "climate_desc": CLIMATE_LABELS_ZH.get(cv, cv),
                        "n_years": int(n_obs),
                        "best_alpha": float(best_alpha),
                        "model_R2": round(r2_full, 4),
                        "loocv_R2": round(r2_cv, 4),
                        "std_beta": round(float(beta[j]), 4),
                        "rel_contrib_pct": round(float(rel_pct[j]), 2),
                        "ci_low": round(float(ci_low[j]), 4),
                        "ci_high": round(float(ci_high[j]), 4),
                        "ci_excludes_zero": excludes_zero,
                    }
                )

    return pd.DataFrame(records)


def detect_extreme_veg_anomalies(
    raw_evi_df: pd.DataFrame,
    climate_df: pd.DataFrame,
    veg_type: str = "all_veg",
    z_threshold: float = -1.5,
    event_specs: Optional[list[dict]] = None,
    min_valid_pixels: Optional[int] = None,
    min_coverage_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """计算逐槽线性去趋势无漂移标准化植被异常 (Z-EVI)，并评估历史极端天气冲击与恢复力。

    仅采用有效像元覆盖率 >= min_coverage_frac (默认 20%) 的高质量合成拟合逐槽 Theil-Sen 基线与
    detrend_std，避免极稀疏残云合成污染标准差；同时按精确日历半月槽位与 period_end > event_date
    对齐极端事件窗口。
    """
    val_col = "evi" if "evi" in raw_evi_df.columns else "EVI"
    sub = raw_evi_df.loc[raw_evi_df["veg_type"] == veg_type].copy()
    sub["date"] = pd.to_datetime(sub["date"]).dt.normalize()
    has_period = ("period_start" in sub.columns) and ("period_end" in sub.columns)
    if has_period:
        sub["period_start"] = pd.to_datetime(sub["period_start"]).dt.normalize()
        sub["period_end"] = pd.to_datetime(sub["period_end"]).dt.normalize()
        win_days = (sub["period_end"] - sub["period_start"]).dt.days
        sub = sub.loc[win_days >= 8].copy()
    sub = sub.dropna(subset=["date", val_col]).sort_values("date").reset_index(drop=True)

    if has_period:
        sub["year"] = sub["period_start"].dt.year.astype(int)
        sub["month"] = sub["period_start"].dt.month.astype(int)
        sub["period_bin"] = (
            (sub["period_start"].dt.month - 1) * 2 + (sub["period_start"].dt.day >= 16).astype(int)
        ).astype(int)
    else:
        sub["year"] = sub["date"].dt.year.astype(int)
        sub["month"] = sub["date"].dt.month.astype(int)
        sub["period_bin"] = ((sub["date"].dt.day_of_year - 1) // 15).clip(0, 23).astype(int)

    sub["doy"] = sub["date"].dt.day_of_year.astype(int)
    sub["evi"] = sub[val_col].astype(float)

    if "valid_pixels" in sub.columns and not sub["valid_pixels"].dropna().empty:
        max_px = float(sub["valid_pixels"].max())
        min_px = int(min_valid_pixels) if min_valid_pixels is not None else int(round(max_px * float(min_coverage_frac)))
        sub["is_high_coverage"] = sub["valid_pixels"].astype(float) >= float(min_px)
    else:
        max_px = np.nan
        min_px = 0
        sub["is_high_coverage"] = True

    # 1. 按同季节槽位（仅用高覆盖合成）执行 Theil-Sen 线性去趋势
    sub["clim_evi_mean"] = np.nan
    sub["evi_expected"] = np.nan
    sub["detrend_std"] = np.nan
    raw_std_arr = np.full(len(sub), np.nan, dtype=float)
    for _, idx in sub.groupby("period_bin").groups.items():
        idx_arr = list(idx)
        grp = sub.loc[idx_arr]
        hi = grp.loc[grp["is_high_coverage"]]
        fit_src = hi if len(hi) >= 6 else grp
        x_fit = fit_src["year"].to_numpy(dtype=float)
        y_fit = fit_src["evi"].to_numpy(dtype=float)

        c_mean = float(np.mean(y_fit))
        r_std = float(np.std(y_fit, ddof=1)) if len(y_fit) > 1 else np.nan
        if len(y_fit) >= 6 and np.ptp(x_fit) >= 5:
            ts_res = theilslopes(y_fit, x_fit)
            exp_fit = ts_res.intercept + ts_res.slope * x_fit
            x_all = grp["year"].to_numpy(dtype=float)
            expected_all = ts_res.intercept + ts_res.slope * x_all
        else:
            exp_fit = np.full_like(y_fit, c_mean)
            expected_all = np.full(len(grp), c_mean, dtype=float)

        resid_fit = y_fit - exp_fit
        d_std = float(np.std(resid_fit, ddof=1)) if len(resid_fit) > 1 else float(np.std(resid_fit))

        sub.loc[idx_arr, "clim_evi_mean"] = c_mean
        sub.loc[idx_arr, "evi_expected"] = expected_all
        sub.loc[idx_arr, "detrend_std"] = d_std if d_std > 1e-6 else np.nan
        raw_std_arr[idx_arr] = r_std if (not np.isnan(r_std) and r_std > 1e-6) else np.nan

    # 未去趋势参考异常（仅作漂移对照保留）
    sub["evi_anom_undetr"] = (sub["evi"] - sub["clim_evi_mean"]).round(5)
    sub["z_evi_undetr"] = ((sub["evi"] - sub["clim_evi_mean"]) / raw_std_arr).round(4)

    # 核心输出：去趋势无漂移净异常与标准分 Z-EVI
    sub["evi_anom"] = (sub["evi"] - sub["evi_expected"]).round(5)
    sub["z_evi"] = (sub["evi_anom"] / sub["detrend_std"]).round(4)

    if not climate_df.empty:
        clim_cols = ["year", "month", "temp_anom", "precip_anom", "ssr_anom", "vpd_anom", "temp_z", "precip_z"]
        keep_cols = [c for c in clim_cols if c in climate_df.columns]
        sub = sub.merge(climate_df[keep_cols], on=["year", "month"], how="left")

    neg_anomalies_df = sub.loc[sub["z_evi"] <= z_threshold].sort_values("z_evi").reset_index(drop=True)

    # 2. 评估 2000-2025 五大标志性历史极端天气事件真实去趋势净冲击与恢复力
    if event_specs is None:
        event_specs = [
            {"event_name": "2008 强台风“黑格比”", "event_date": "2008-09-24"},
            {"event_name": "2016 世纪寒潮与山霜", "event_date": "2016-01-24"},
            {"event_name": "2017 超强台风“天鸽” (Hato)", "event_date": "2017-08-23"},
            {"event_name": "2018 超强台风“山竹” (Mangkhut)", "event_date": "2018-09-16"},
            {"event_name": "2023 超强台风“苏拉”与黑雨", "event_date": "2023-09-01"},
        ]

    event_rows: list[dict] = []
    for ev in event_specs:
        ev_dt = pd.Timestamp(ev["event_date"])
        pre_win = sub.loc[
            (sub["date"] >= ev_dt - pd.Timedelta(days=60))
            & (sub["date"] <= ev_dt - pd.Timedelta(days=5))
            & (sub["is_high_coverage"])
        ]
        if pre_win.empty:
            pre_win = sub.loc[(sub["date"] >= ev_dt - pd.Timedelta(days=60)) & (sub["date"] <= ev_dt - pd.Timedelta(days=5))]

        if has_period:
            post_win = sub.loc[(sub["period_end"] > ev_dt) & (sub["date"] <= ev_dt + pd.Timedelta(days=60))]
        else:
            post_win = sub.loc[(sub["date"] >= ev_dt) & (sub["date"] <= ev_dt + pd.Timedelta(days=60))]

        post_hi = post_win.loc[post_win["is_high_coverage"]]
        post_eval = post_hi if not post_hi.empty else post_win

        if post_eval.empty or post_eval["z_evi"].dropna().empty:
            event_rows.append(
                {
                    "event_name": ev["event_name"],
                    "event_date": ev["event_date"],
                    "pre_evi_mean": np.nan,
                    "expected_evi": np.nan,
                    "min_date": None,
                    "min_evi": np.nan,
                    "min_valid_pixels": np.nan,
                    "min_coverage_pct": np.nan,
                    "min_z_evi": np.nan,
                    "min_z_evi_undetr": np.nan,
                    "drop_abs": np.nan,
                    "drop_pct": np.nan,
                    "recovery_date": None,
                    "recovery_days": np.nan,
                    "time_resolution_uncertainty_days": 15,
                    "note": "事件后观测窗口晴空点不足",
                }
            )
            continue

        # 按去趋势标准分 z_evi 在高覆盖合成中定位最大真实偏离
        min_row = post_eval.loc[post_eval["z_evi"].idxmin()]
        min_dt = pd.Timestamp(min_row["date"])
        min_evi = float(min_row["evi"])
        exp_evi = float(min_row["evi_expected"]) if not pd.isna(min_row["evi_expected"]) else float(min_row["clim_evi_mean"])
        pre_evi_mean = float(pre_win["evi"].mean()) if not pre_win.empty else exp_evi
        min_z = float(min_row["z_evi"])
        min_z_undetr = float(min_row["z_evi_undetr"]) if not pd.isna(min_row["z_evi_undetr"]) else np.nan
        min_vpx = int(min_row["valid_pixels"]) if "valid_pixels" in min_row and not pd.isna(min_row["valid_pixels"]) else np.nan
        min_cov_pct = round(float(min_vpx / max_px * 100.0), 1) if (not np.isnan(max_px) and max_px > 0 and not pd.isna(min_vpx)) else np.nan
        drop_abs = min_evi - exp_evi
        drop_pct = (drop_abs / exp_evi) * 100.0 if exp_evi > 0 else np.nan

        # 恢复判定：仅在高覆盖合成中自最低点起回归至 z_evi >= -0.5 且距期望基线亏损缩窄至 5% 以内
        after_min = sub.loc[
            (sub["date"] > min_dt)
            & (sub["date"] <= ev_dt + pd.Timedelta(days=240))
            & (sub["is_high_coverage"])
        ]
        rec_cands = after_min.loc[(after_min["z_evi"] >= -0.5) & (after_min["evi"] >= after_min["evi_expected"] * 0.95)]

        if min_z >= -0.5 and (np.isnan(drop_pct) or drop_pct > -4.5):
            rec_date_str = min_dt.strftime("%Y-%m-%d")
            rec_days = 0
            note = "去趋势后区域尺度偏离仍微弱 (|Z|<0.5)，属局部点状损伤或被半月中值平滑"
        elif not rec_cands.empty:
            rec_dt = pd.Timestamp(rec_cands.iloc[0]["date"])
            rec_date_str = rec_dt.strftime("%Y-%m-%d")
            rec_days = int((rec_dt - ev_dt).days)
            note = f"约 {rec_days}±15 天恢复至同季节长期趋势基线 (原未去趋势Z={min_z_undetr:+.2f})"
        else:
            rec_date_str = None
            rec_days = np.nan
            note = f"240 天内尚未完全回归长期趋势基线 (原未去趋势Z={min_z_undetr:+.2f})"

        event_rows.append(
            {
                "event_name": ev["event_name"],
                "event_date": ev["event_date"],
                "pre_evi_mean": round(pre_evi_mean, 4),
                "expected_evi": round(exp_evi, 4),
                "min_date": min_dt.strftime("%Y-%m-%d"),
                "min_evi": round(min_evi, 4),
                "min_valid_pixels": min_vpx,
                "min_coverage_pct": min_cov_pct,
                "min_z_evi": round(min_z, 3),
                "min_z_evi_undetr": round(min_z_undetr, 3) if not np.isnan(min_z_undetr) else np.nan,
                "drop_abs": round(drop_abs, 4),
                "drop_pct": round(drop_pct, 2) if not np.isnan(drop_pct) else np.nan,
                "recovery_date": rec_date_str,
                "recovery_days": rec_days,
                "time_resolution_uncertainty_days": 15,
                "note": note,
            }
        )

    events_df = pd.DataFrame(event_rows)
    return sub, neg_anomalies_df, events_df


def plot_era5_climate_overview(climate_df: pd.DataFrame, output_path: Path) -> Path:
    """绘制 2017-2026 香港 ERA5-Land 月度气候因子演变与年均值趋势图。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=160, sharex=True)
    panels = [
        (axes[0, 0], "temp_c", "月均气温 (°C)", "#d95f02", "mean"),
        (axes[0, 1], "precip_mm", "月降水量 (mm)", "#2b8cbe", "sum"),
        (axes[1, 0], "ssr_wm2", "日均下行短波辐射 (W/m²)", "#e6ab02", "mean"),
        (axes[1, 1], "vpd_kpa", "饱和水汽压差 VPD (kPa)", "#7570b3", "mean"),
    ]

    dates = pd.to_datetime(climate_df["date"])
    for ax, col, title, clr, agg_mode in panels:
        if col == "precip_mm":
            ax.bar(dates, climate_df[col], width=24, color=clr, alpha=0.65, label="月度观测")
        else:
            ax.plot(dates, climate_df[col], color=clr, lw=1.6, alpha=0.85, label="月度观测")

        # 叠加完整年份趋势标注
        yr_counts = climate_df.groupby("year")[col].count()
        full_yrs = yr_counts[yr_counts == 12].index.tolist()
        if len(full_yrs) >= 3:
            sub_yr = climate_df.loc[climate_df["year"].isin(full_yrs)].groupby("year")[col]
            yr_vals = sub_yr.sum() if agg_mode == "sum" else sub_yr.mean()
            x_yr = yr_vals.index.to_numpy(dtype=float)
            y_yr = yr_vals.to_numpy(dtype=float)
            res = theilslopes(y_yr, x_yr)
            unit_lbl = "mm/年" if agg_mode == "sum" else "/年"
            ax.set_title(f"{title}（完整年 Sen 斜率: {res.slope:+.2f}{unit_lbl}）", fontsize=11)
        else:
            ax.set_title(title, fontsize=11)

        ax.grid(True, linestyle=":", alpha=0.5)

    yr_min, yr_max = int(pd.to_datetime(climate_df["date"]).dt.year.min()), int(pd.to_datetime(climate_df["date"]).dt.year.max())
    axes[1, 0].set_xlabel("年份", fontsize=10.5)
    axes[1, 1].set_xlabel("年份", fontsize=10.5)
    fig.suptitle(f"香港 ERA5-Land 月度气候因子长时间序列特征（{yr_min}-{yr_max}）", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_climate_attribution_heatmap(attr_df: pd.DataFrame, output_path: Path) -> Path:
    """绘制各植被类型物候参数与季前气候因子去趋势相关系数热图。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if attr_df.empty:
        return output_path

    work = attr_df.copy()
    work["row_label"] = work["veg_type"] + " | " + work["pheno_metric"] + " (" + work["season"] + ")"
    pivot_r = work.pivot(index="row_label", columns="climate_var", values="r_detrend")
    pivot_p = work.pivot(index="row_label", columns="climate_var", values="p_detrend")

    cols = [c for c in CLIMATE_VARS if c in pivot_r.columns]
    pivot_r = pivot_r[cols]
    pivot_p = pivot_p[cols]

    n_rows, n_cols = pivot_r.shape
    fig, ax = plt.subplots(figsize=(10.5, max(5.5, 0.42 * n_rows + 1.8)), dpi=160)
    im = ax.imshow(pivot_r.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([CLIMATE_LABELS_ZH.get(c, c) for c in cols], rotation=20, ha="right", fontsize=9.5)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(pivot_r.index.tolist(), fontsize=9)

    for i in range(n_rows):
        for j in range(n_cols):
            rv = pivot_r.iloc[i, j]
            pv = pivot_p.iloc[i, j]
            if np.isnan(rv):
                txt = "-"
            else:
                star = "**" if pv < 0.05 else ("*" if pv < 0.10 else "")
                txt = f"{rv:+.2f}{star}"
            txt_color = "white" if (not np.isnan(rv) and abs(rv) > 0.58) else "#212529"
            ax.text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=8.5)

    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    cbar.set_label("去趋势 Pearson 相关系数 r", fontsize=10)
    ax.set_title("香港植被物候 × 季前气候因子去趋势归因热图（* p<0.10, ** p<0.05）", fontsize=12.5, pad=10)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_greening_attribution(
    annual_pheno_df: pd.DataFrame,
    seasonal_climate_df: pd.DataFrame,
    attr_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """聚焦 2019-2026 香港自然植被峰值 EVI 上升趋势，绘制主导气候因子同向变化与散点回归。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sub_attr = attr_df.loc[
        (attr_df["veg_type"] == "all_veg") & (attr_df["pheno_metric"] == "EVI_max")
    ].copy()
    if sub_attr.empty:
        return output_path

    # 选取去趋势相关性绝对值最高的（季节 × 气候因子）组合作为主展示因子
    sub_attr["abs_r"] = sub_attr["r_detrend"].abs()
    best_row = sub_attr.sort_values("abs_r", ascending=False).iloc[0]
    best_season = str(best_row["season"])
    best_var = str(best_row["climate_var"])

    ph_sub = annual_pheno_df.loc[
        (annual_pheno_df["veg_type"] == "all_veg") & (annual_pheno_df["is_complete_year"] == True),  # noqa: E712
        ["year", "EVI_max"],
    ]
    cl_sub = seasonal_climate_df.loc[seasonal_climate_df["season"] == best_season, ["year", best_var]]
    merged = pd.merge(ph_sub, cl_sub, on="year", how="inner").sort_values("year")
    if merged.empty:
        return output_path

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=160)

    # 左图：双轴年际共变曲线
    yrs = merged["year"].to_numpy()
    l1 = ax1.plot(yrs, merged["EVI_max"], "o-", color="#1b7837", lw=2.2, label="全植被峰值 EVI_max")
    ax1.set_xlabel("年份", fontsize=10.5)
    ax1.set_ylabel("峰值 EVI (EVI_max)", color="#1b7837", fontsize=10.5)
    ax1.tick_params(axis="y", labelcolor="#1b7837")
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(
        yrs,
        merged[best_var],
        "s--",
        color="#d95f02",
        lw=2.0,
        label=f"{SEASON_LABELS_ZH.get(best_season, best_season)} {CLIMATE_LABELS_ZH.get(best_var, best_var)}",
    )
    ax1_r.set_ylabel(CLIMATE_LABELS_ZH.get(best_var, best_var), color="#d95f02", fontsize=10.5)
    ax1_r.tick_params(axis="y", labelcolor="#d95f02")
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=8.5)
    ax1.set_title("2019-2026 香港植被峰值绿度与最强相关气候因子共变", fontsize=11.5)

    # 右图：去趋势残差散点回归
    x_det = detrend_series(yrs, merged[best_var].to_numpy(dtype=float))
    y_det = detrend_series(yrs, merged["EVI_max"].to_numpy(dtype=float))
    ax2.scatter(x_det, y_det, s=80, color="#1b7837", edgecolors="k", linewidths=0.7, zorder=3)
    for yr, xv, yv in zip(yrs, x_det, y_det):
        ax2.annotate(str(int(yr)), (xv, yv), textcoords="offset points", xytext=(5, 4), fontsize=8.5)

    if np.ptp(x_det) > 1e-12:
        coef = np.polyfit(x_det, y_det, 1)
        x_line = np.linspace(x_det.min(), x_det.max(), 40)
        ax2.plot(
            x_line,
            coef[0] * x_line + coef[1],
            color="#d95f02",
            linestyle="--",
            lw=1.8,
            label=(
                f"去趋势 r={best_row['r_detrend']:+.2f} (p={best_row['p_detrend']:.3f})\n"
                f"偏相关 r={best_row['partial_r']:+.2f} (p={best_row['partial_p']:.3f})"
            ),
        )
        ax2.legend(loc="best", fontsize=8.5)

    ax2.axhline(0, color="#adb5bd", lw=1, linestyle=":")
    ax2.axvline(0, color="#adb5bd", lw=1, linestyle=":")
    ax2.set_title(f"去趋势残差归因（{best_season} × {best_var}）", fontsize=11.5)
    ax2.set_xlabel(f"{CLIMATE_LABELS_ZH.get(best_var, best_var)} 去趋势距平", fontsize=10)
    ax2.set_ylabel("EVI_max 去趋势距平", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle("香港稳定自然植被“变绿”趋势（EVI_max 上升）气候归因诊断", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_extreme_events_resilience(
    anomaly_df: pd.DataFrame,
    climate_df: pd.DataFrame,
    events_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """绘制标准化 Z-EVI 异常与同期气候距平联动图，标注重大台风/暴雨事件恢复力。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.2), dpi=160, sharex=True)

    dates_v = pd.to_datetime(anomaly_df["date"])
    z_vals = anomaly_df["z_evi"].to_numpy(dtype=float)

    ax1.axhline(0, color="#6c757d", lw=1)
    ax1.axhline(-1.5, color="#e03131", lw=1.2, linestyle="--", label="显著负异常阈值 (Z = -1.5)")
    ax1.plot(dates_v, z_vals, color="#1b7837", lw=1.6, label="全植被同期标准化 EVI 异常 (Z-EVI)")
    ax1.fill_between(dates_v, z_vals, -1.5, where=(z_vals < -1.5), color="#ff8787", alpha=0.45, interpolate=True)

    # 标注重大历史极端事件（按奇偶与左右错位排布，避免相邻年份标签重叠）
    layout_specs = [
        (2.30, 8, "left"),
        (2.35, -8, "right"),
        (-2.95, -8, "right"),
        (2.35, 8, "left"),
        (-2.95, 8, "left"),
    ]
    for idx_ev, (_, ev) in enumerate(events_df.iterrows()):
        ev_dt = pd.Timestamp(ev["event_date"])
        ax1.axvline(ev_dt, color="#c92a2a", lw=1.4, linestyle="-.")
        y_pos, x_off, ha_align = layout_specs[idx_ev % len(layout_specs)]
        rec_txt = f"恢复 {int(ev['recovery_days'])} 天" if not pd.isna(ev["recovery_days"]) else "未完全恢复"
        drop_txt = f"{ev['drop_pct']:+.1f}%" if not pd.isna(ev["drop_pct"]) else "-"
        ax1.annotate(
            f"{ev['event_name']}\n(降幅 {drop_txt}, {rec_txt})",
            xy=(ev_dt, y_pos),
            xytext=(x_off, 0),
            textcoords="offset points",
            ha=ha_align,
            va="center",
            fontsize=8.3,
            color="#c92a2a",
            arrowprops=dict(arrowstyle="-", color="#e03131", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#ffa8a8", alpha=0.92),
        )
    ax1.set_ylim(-4.2, 3.25)

    v_min_y, v_max_y = int(dates_v.dt.year.min()), int(dates_v.dt.year.max())
    ax1.set_title(f"{v_min_y}-{v_max_y} 香港植被逐槽去趋势无漂移异常 (Z-EVI) 与极端事件净冲击", fontsize=12.2)
    ax1.set_ylabel("去趋势标准分 (Z-EVI)", fontsize=10.5)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=9)

    # 下图：月降水距平柱状图 + 月气温距平折线图
    if not climate_df.empty:
        dates_c = pd.to_datetime(climate_df["date"])
        p_anom = climate_df["precip_anom"].to_numpy(dtype=float)
        bar_colors = ["#1c7ed6" if v >= 0 else "#f08c00" for v in p_anom]
        ax2.bar(dates_c, p_anom, width=22, color=bar_colors, alpha=0.55, label="月降水距平 (mm)")
        ax2.axhline(0, color="#6c757d", lw=0.8)
        ax2.set_ylabel("月降水距平 (mm)", color="#1c7ed6", fontsize=10.5)
        ax2.tick_params(axis="y", labelcolor="#1c7ed6")
        ax2.grid(True, linestyle=":", alpha=0.5)

        ax2_r = ax2.twinx()
        l_t = ax2_r.plot(dates_c, climate_df["temp_anom"], color="#d9480f", lw=1.4, label="月气温距平 (°C)")
        ax2_r.set_ylabel("月气温距平 (°C)", color="#d9480f", fontsize=10.5)
        ax2_r.tick_params(axis="y", labelcolor="#d9480f")

        h1, lb1 = ax2.get_legend_handles_labels()
        h2, lb2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=9)

    clim_src = str(climate_df["climate_source"].iloc[0]) if "climate_source" in climate_df.columns else "ERA5-Land"
    ax2.set_title(f"同期 {clim_src} 月降水与月气温气候态距平（{v_min_y}-{v_max_y}）", fontsize=12)
    ax2.set_xlabel("年份 / 日期", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
