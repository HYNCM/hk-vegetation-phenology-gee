# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "scipy>=1.10", "pandas>=2.0"]
# ///
"""Multivariate climate-response attribution: detrended partial corr + per-pool BH-FDR, PCA, and leakage-free LOOCV ridge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as student_t


def detrend_series(years: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Linearly detrend a 1D time series against time coordinates."""
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    out = np.full_like(y, np.nan, dtype=float)
    if valid.sum() < 2:
        return out
    if np.ptp(x[valid]) < 1e-12:
        out[valid] = y[valid] - np.mean(y[valid])
        return out
    slope, intercept = np.polyfit(x[valid], y[valid], 1)
    out[valid] = y[valid] - (slope * x[valid] + intercept)
    return out


def benjamini_hochberg_fdr(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment (NaN-safe, monotone non-decreasing)."""
    p_arr = np.asarray(p_values, dtype=float)
    q_arr = np.full_like(p_arr, np.nan, dtype=float)
    valid_mask = np.isfinite(p_arr)
    m = int(valid_mask.sum())
    if m == 0:
        return q_arr

    valid_p = p_arr[valid_mask]
    order = np.argsort(valid_p)
    ranks = np.arange(1, m + 1, dtype=float)
    sorted_q = valid_p[order] * m / ranks
    monotone_q = np.minimum.accumulate(sorted_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)

    unsorted_q = np.empty_like(monotone_q)
    unsorted_q[order] = monotone_q
    q_arr[valid_mask] = unsorted_q
    return q_arr


def _pearson_with_df(x: np.ndarray, y: np.ndarray, df_loss: int = 2) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    df = n - int(df_loss)
    if df < 1 or np.ptp(x[mask]) < 1e-12 or np.ptp(y[mask]) < 1e-12:
        return np.nan, np.nan
    r = float(np.clip(np.corrcoef(x[mask], y[mask])[0, 1], -1.0, 1.0))
    if abs(r) >= 1.0 - 1e-12:
        return r, 0.0
    t_stat = abs(r) * np.sqrt(df / (1.0 - r * r))
    return r, float(2.0 * student_t.sf(t_stat, df=df))


def partial_corr_first_order(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    extra_df_loss: int = 0,
) -> tuple[float, float]:
    """First-order partial correlation between x and y controlling for z (df = n - 3 - extra_df_loss)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    za = np.asarray(z, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya) & np.isfinite(za)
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

    r = float(np.clip(np.corrcoef(rx, ry)[0, 1], -1.0, 1.0))
    if abs(r) >= 1.0 - 1e-12:
        return r, 0.0
    t_stat = abs(r) * np.sqrt(df / (1.0 - r * r))
    return r, float(2.0 * student_t.sf(t_stat, df=df))


def _filter_complete(df: pd.DataFrame, complete_col: Optional[str]) -> pd.DataFrame:
    if complete_col and complete_col in df.columns:
        return df.loc[df[complete_col].astype(bool)].copy()
    return df.copy()


def _resolve_control_var(driver: str, avail_drivers: list[str], control_map: Optional[dict[str, str]]) -> Optional[str]:
    if control_map and driver in control_map and control_map[driver] in avail_drivers:
        return control_map[driver]
    for cand in avail_drivers:
        if cand != driver:
            return cand
    return None


def run_partial_fdr_attribution(
    response_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    target_specs: list[dict],
    time_col: str = "year",
    group_col: Optional[str] = "group",
    window_col: Optional[str] = "window",
    complete_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compute raw, detrended (df=n-3), and first-order partial (df=n-4) correlations with per-pool BH-FDR."""
    resp = _filter_complete(response_df, complete_col)
    records: list[dict] = []

    for spec in target_specs:
        grp = spec.get("group")
        metric = spec["metric"]
        fdr_pool = spec.get("fdr_pool", "default_pool")
        windows = spec.get("windows") or [None]
        driver_list = spec["drivers"]
        control_map = spec.get("control_map") or {}

        if metric not in resp.columns:
            continue

        if group_col and group_col in resp.columns and grp is not None:
            sub_r = resp.loc[resp[group_col].astype(str) == str(grp), [time_col, metric]].dropna()
        else:
            sub_r = resp[[time_col, metric]].dropna()
        if sub_r.empty:
            continue

        for win in windows:
            if window_col and window_col in drivers_df.columns and win is not None:
                sub_d = drivers_df.loc[drivers_df[window_col].astype(str) == str(win)]
            else:
                sub_d = drivers_df

            merged = pd.merge(sub_r, sub_d, on=time_col, how="inner").sort_values(time_col)
            if len(merged) < 4:
                continue

            yrs = merged[time_col].to_numpy(dtype=float)
            y_raw = merged[metric].to_numpy(dtype=float)
            if np.isnan(y_raw).any() or np.ptp(y_raw) < 1e-12:
                continue
            y_det = detrend_series(yrs, y_raw)

            avail_drivers = [
                d for d in driver_list
                if d in merged.columns
                and np.isfinite(merged[d].to_numpy(dtype=float)).all()
                and np.ptp(merged[d].to_numpy(dtype=float)) >= 1e-12
            ]

            for d_var in avail_drivers:
                x_raw = merged[d_var].to_numpy(dtype=float)
                r_raw, p_raw = pearsonr(x_raw, y_raw)
                sp_rho, sp_p = spearmanr(x_raw, y_raw)
                x_det = detrend_series(yrs, x_raw)
                r_det, p_det = _pearson_with_df(x_det, y_det, df_loss=3)

                ctrl_var = _resolve_control_var(d_var, avail_drivers, control_map)
                if ctrl_var is not None:
                    z_det = detrend_series(yrs, merged[ctrl_var].to_numpy(dtype=float))
                    pr, pp = partial_corr_first_order(x_det, y_det, z_det, extra_df_loss=1)
                else:
                    pr, pp = np.nan, np.nan

                records.append(
                    {
                        "fdr_pool": str(fdr_pool),
                        "group": str(grp) if grp is not None else "all",
                        "metric": metric,
                        "window": str(win) if win is not None else "all",
                        "driver": d_var,
                        "control_var": ctrl_var or "",
                        "n_obs": int(len(merged)),
                        "r_raw": round(float(r_raw), 4),
                        "p_raw": round(float(p_raw), 5),
                        "spearman_rho": round(float(sp_rho), 4),
                        "spearman_p": round(float(sp_p), 5),
                        "r_detrend": round(float(r_det), 4) if np.isfinite(r_det) else np.nan,
                        "p_detrend": round(float(p_det), 5) if np.isfinite(p_det) else np.nan,
                        "partial_r": round(float(pr), 4) if np.isfinite(pr) else np.nan,
                        "partial_p": round(float(pp), 5) if np.isfinite(pp) else np.nan,
                    }
                )

    attr_df = pd.DataFrame(records)
    if attr_df.empty:
        return attr_df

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

    def _classify(row: pd.Series) -> str:
        cands = [v for v in (row["q_detrend"], row["q_partial"]) if np.isfinite(v)]
        best_q = min(cands, default=1.0)
        if best_q < 0.05:
            return "fdr_significant (q<0.05)"
        if best_q < 0.10:
            return "fdr_marginal (q<0.10)"
        if np.isfinite(row["p_detrend"]) and row["p_detrend"] < 0.05:
            return "nominal_only (not_fdr_sig)"
        return "not_significant"

    attr_df["summary"] = attr_df.apply(_classify, axis=1)
    return attr_df


def run_pca_attribution(
    response_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    target_specs: list[dict],
    time_col: str = "year",
    group_col: Optional[str] = "group",
    window_col: Optional[str] = "window",
    complete_col: Optional[str] = None,
    sign_anchors: Optional[dict[str, str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Detrended standardized SVD PCA orthogonal decomposition and regression with BH-FDR."""
    resp = _filter_complete(response_df, complete_col)
    anchors = sign_anchors or {}
    loading_rows: list[dict] = []
    reg_rows: list[dict] = []
    pca_cache: dict[tuple[str, tuple[float, ...], tuple[str, ...]], dict] = {}

    for spec in target_specs:
        grp = spec.get("group")
        metric = spec["metric"]
        fdr_pool = spec.get("fdr_pool", "default_pool")
        windows = spec.get("windows") or [None]
        driver_list = spec["drivers"]
        if metric not in resp.columns:
            continue

        if group_col and group_col in resp.columns and grp is not None:
            sub_r = resp.loc[resp[group_col].astype(str) == str(grp), [time_col, metric]].dropna()
        else:
            sub_r = resp[[time_col, metric]].dropna()
        if sub_r.empty:
            continue

        for win in windows:
            if window_col and window_col in drivers_df.columns and win is not None:
                sub_d = drivers_df.loc[drivers_df[window_col].astype(str) == str(win)]
            else:
                sub_d = drivers_df

            merged = pd.merge(sub_r, sub_d, on=time_col, how="inner").sort_values(time_col)
            if len(merged) < 5:
                continue

            yrs = merged[time_col].to_numpy(dtype=float)
            avail_vars = tuple(
                d for d in driver_list
                if d in merged.columns
                and np.isfinite(merged[d].to_numpy(dtype=float)).all()
                and np.ptp(merged[d].to_numpy(dtype=float)) >= 1e-12
            )
            if len(avail_vars) < 2:
                continue

            cache_key = (str(win), tuple(yrs.tolist()), avail_vars)
            if cache_key not in pca_cache:
                det_cols = []
                for cv in avail_vars:
                    d_arr = detrend_series(yrs, merged[cv].to_numpy(dtype=float))
                    sd = float(np.std(d_arr))
                    det_cols.append((d_arr - np.mean(d_arr)) / (sd if sd > 1e-12 else 1.0))
                x_mat = np.column_stack(det_cols)
                u_mat, s_vals, vt_mat = np.linalg.svd(x_mat, full_matrices=False)
                ev_ratio = (s_vals ** 2) / max(float(np.sum(s_vals ** 2)), 1e-12)
                scores = u_mat * s_vals
                loadings = vt_mat.copy()

                for pc_i in range(min(2, loadings.shape[0])):
                    anchor_var = anchors.get(f"PC{pc_i + 1}")
                    if anchor_var and anchor_var in avail_vars:
                        a_idx = avail_vars.index(anchor_var)
                        if loadings[pc_i, a_idx] < 0:
                            scores[:, pc_i] *= -1.0
                            loadings[pc_i, :] *= -1.0

                pca_cache[cache_key] = {"scores": scores, "ev_ratio": ev_ratio}
                for pc_i in range(min(2, loadings.shape[0])):
                    l_row = {
                        "window": str(win) if win is not None else "all",
                        "pc": f"PC{pc_i + 1}",
                        "explained_var_pct": round(float(ev_ratio[pc_i] * 100.0), 2),
                    }
                    for j, cv in enumerate(avail_vars):
                        l_row[f"loading_{cv}"] = round(float(loadings[pc_i, j]), 4)
                    loading_rows.append(l_row)

            pca_info = pca_cache[cache_key]
            y_det = detrend_series(yrs, merged[metric].to_numpy(dtype=float))
            for pc_i in range(min(2, pca_info["scores"].shape[1])):
                r_pc, p_pc = _pearson_with_df(pca_info["scores"][:, pc_i], y_det, df_loss=3)
                reg_rows.append(
                    {
                        "fdr_pool": str(fdr_pool),
                        "group": str(grp) if grp is not None else "all",
                        "metric": metric,
                        "window": str(win) if win is not None else "all",
                        "pc": f"PC{pc_i + 1}",
                        "explained_var_pct": round(float(pca_info["ev_ratio"][pc_i] * 100.0), 2),
                        "n_obs": int(len(merged)),
                        "r_detrend": round(float(r_pc), 4) if np.isfinite(r_pc) else np.nan,
                        "p_value": round(float(p_pc), 5) if np.isfinite(p_pc) else np.nan,
                    }
                )

    loadings_df = pd.DataFrame(loading_rows)
    pca_reg_df = pd.DataFrame(reg_rows)
    if not pca_reg_df.empty:
        pca_reg_df["q_value"] = np.nan
        for _, idx_grp in pca_reg_df.groupby("fdr_pool").groups.items():
            idx_arr = list(idx_grp)
            pca_reg_df.loc[idx_arr, "q_value"] = np.round(
                benjamini_hochberg_fdr(pca_reg_df.loc[idx_arr, "p_value"].to_numpy()), 5
            )
    return loadings_df, pca_reg_df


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
):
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


def run_leakage_free_ridge_attribution(
    response_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    target_specs: list[dict],
    time_col: str = "year",
    group_col: Optional[str] = "group",
    window_col: Optional[str] = "window",
    complete_col: Optional[str] = None,
    alphas: Optional[tuple[float, ...]] = None,
    n_boot: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Leakage-free fold-internal detrended LOOCV ridge regression with fold-internal bootstrap 95% CIs."""
    resp = _filter_complete(response_df, complete_col)
    if alphas is None:
        alphas = tuple(float(a) for a in np.round(np.logspace(-1, 2.5, 20), 4))

    rng = np.random.default_rng(seed)
    records: list[dict] = []

    for spec in target_specs:
        grp = spec.get("group")
        metric = spec["metric"]
        windows = spec.get("windows") or [None]
        driver_list = spec["drivers"]
        if metric not in resp.columns:
            continue

        if group_col and group_col in resp.columns and grp is not None:
            sub_r = resp.loc[resp[group_col].astype(str) == str(grp), [time_col, metric]].dropna()
        else:
            sub_r = resp[[time_col, metric]].dropna()
        if sub_r.empty:
            continue

        for win in windows:
            if window_col and window_col in drivers_df.columns and win is not None:
                sub_d = drivers_df.loc[drivers_df[window_col].astype(str) == str(win)]
            else:
                sub_d = drivers_df

            merged = pd.merge(sub_r, sub_d, on=time_col, how="inner").sort_values(time_col)
            if len(merged) < 8:
                continue

            yrs = merged[time_col].to_numpy(dtype=float)
            y_raw = merged[metric].to_numpy(dtype=float)
            if np.isnan(y_raw).any() or np.ptp(y_raw) < 1e-12:
                continue

            valid_vars = [
                d for d in driver_list
                if d in merged.columns
                and np.isfinite(merged[d].to_numpy(dtype=float)).all()
                and np.ptp(merged[d].to_numpy(dtype=float)) >= 1e-12
            ]
            if len(valid_vars) < 2:
                continue

            x_raw = np.column_stack([merged[d].to_numpy(dtype=float) for d in valid_vars])
            n_obs = len(yrs)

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
                    yz_tr, (sl_y, ic_y, mu_y, sd_y) = _detrend_z_fold(yrs[tr], y_raw[tr])
                    xz_tr_cols, xz_te_vals = [], []
                    for j in range(len(valid_vars)):
                        xtr, xte = _detrend_z_fold(yrs[tr], x_raw[tr, j], yrs[i : i + 1], x_raw[i : i + 1, j])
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

            yz_full, _ = _detrend_z_fold(yrs, y_raw)
            xz_full = np.column_stack([_detrend_z_fold(yrs, x_raw[:, j])[0] for j in range(len(valid_vars))])
            beta, inter_full = _fit_ridge_centered(xz_full, yz_full, best_alpha)
            y_hat = inter_full + xz_full @ beta
            ss_res = float(np.sum((yz_full - y_hat) ** 2))
            ss_tot = float(np.sum((yz_full - np.mean(yz_full)) ** 2))
            r2_full = 1.0 - ss_res / max(ss_tot, 1e-12)
            r2_cv = 1.0 - best_mse / max(null_mse, 1e-12)

            abs_sum = float(np.sum(np.abs(beta)))
            rel_pct = (np.abs(beta) / abs_sum * 100.0) if abs_sum > 1e-12 else np.zeros_like(beta)

            boot_betas = np.empty((n_boot, len(valid_vars)), dtype=float)
            for b_i in range(n_boot):
                idx = rng.integers(0, n_obs, size=n_obs)
                yr_b = yrs[idx]
                if np.ptp(yr_b) < 1e-6:
                    idx = np.arange(n_obs)
                    yr_b = yrs
                yb, _ = _detrend_z_fold(yr_b, y_raw[idx])
                xb = np.column_stack([_detrend_z_fold(yr_b, x_raw[idx, j])[0] for j in range(len(valid_vars))])
                boot_betas[b_i], _ = _fit_ridge_centered(xb, yb, best_alpha)

            ci_low = np.percentile(boot_betas, 2.5, axis=0)
            ci_high = np.percentile(boot_betas, 97.5, axis=0)

            for j, cv in enumerate(valid_vars):
                excludes_zero = bool((ci_low[j] > 0.0) or (ci_high[j] < 0.0))
                records.append(
                    {
                        "group": str(grp) if grp is not None else "all",
                        "metric": metric,
                        "window": str(win) if win is not None else "all",
                        "driver": cv,
                        "n_obs": int(n_obs),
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


def run_self_test() -> int:
    """Offline deterministic self-test verifying leakage-free ridge, PCA, and independent-pool BH-FDR."""
    rng = np.random.default_rng(7)
    years = np.arange(2000, 2026, dtype=float)
    n = len(years)

    temp = 20.0 + 0.04 * (years - 2000.0) + rng.normal(0.0, 0.8, size=n)
    vpd = 0.8 + 0.5 * (temp - 20.0) + rng.normal(0.0, 0.25, size=n)
    precip = 400.0 - 40.0 * (vpd - 0.8) + rng.normal(0.0, 60.0, size=n)
    sos = 100.0 - 0.2 * (years - 2000.0) - 4.5 * (temp - np.mean(temp)) + rng.normal(0.0, 1.2, size=n)

    resp_df = pd.DataFrame(
        {
            "year": np.concatenate([years, years]),
            "group": ["forest"] * n + ["all_veg"] * n,
            "SOS_doy": np.concatenate([sos, sos + rng.normal(0, 0.2, size=n)]),
        }
    )
    drv_df = pd.DataFrame({"year": years, "window": ["spring"] * n, "temp_c": temp, "vpd_kpa": vpd, "precip_mm": precip})
    targets = [
        {"group": "forest", "metric": "SOS_doy", "windows": ["spring"], "fdr_pool": "independent", "drivers": ["temp_c", "vpd_kpa", "precip_mm"], "control_map": {"temp_c": "precip_mm", "vpd_kpa": "temp_c", "precip_mm": "temp_c"}},
        {"group": "all_veg", "metric": "SOS_doy", "windows": ["spring"], "fdr_pool": "reference", "drivers": ["temp_c", "vpd_kpa", "precip_mm"]},
    ]

    fdr_df = run_partial_fdr_attribution(resp_df, drv_df, targets)
    load_df, pca_df = run_pca_attribution(resp_df, drv_df, targets, sign_anchors={"PC1": "precip_mm", "PC2": "temp_c"})
    ridge_df = run_leakage_free_ridge_attribution(resp_df, drv_df, targets, n_boot=200, seed=7)

    assert set(fdr_df["fdr_pool"].unique()) == {"independent", "reference"}
    temp_row = ridge_df.loc[(ridge_df["group"] == "forest") & (ridge_df["driver"] == "temp_c")].iloc[0]
    assert temp_row["loocv_R2"] > 0.5, f"Expected loocv_R2 > 0.5, got {temp_row['loocv_R2']}"
    assert temp_row["std_beta"] < -0.4, f"Expected negative temp std_beta, got {temp_row['std_beta']}"
    assert bool(temp_row["ci_excludes_zero"]), "Expected dominant driver CI to exclude zero"
    assert not load_df.empty and not pca_df.empty

    print(
        json.dumps(
            {
                "status": "PASS",
                "temp_std_beta": float(temp_row["std_beta"]),
                "temp_loocv_R2": float(temp_row["loocv_R2"]),
                "temp_rel_contrib_pct": float(temp_row["rel_contrib_pct"]),
                "fdr_rows": int(len(fdr_df)),
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multivariate climate attribution CLI (Partial Corr+FDR, PCA, LOOCV Ridge).")
    parser.add_argument("--response-csv", type=Path, help="Response CSV (e.g., annual phenology or productivity).")
    parser.add_argument("--drivers-csv", type=Path, help="Driver CSV (e.g., seasonal climate features).")
    parser.add_argument("--targets-json", type=Path, default=None, help="JSON list of attribution target specs.")
    parser.add_argument("--time-col", type=str, default="year", help="Join time column (default: year).")
    parser.add_argument("--group-col", type=str, default="group", help="Optional response group column (default: group).")
    parser.add_argument("--window-col", type=str, default="window", help="Optional driver season/window column (default: window).")
    parser.add_argument("--complete-col", type=str, default=None, help="Optional boolean completeness filter column.")
    parser.add_argument("--response-cols", type=str, default=None, help="Fallback comma-separated response columns when --targets-json is omitted.")
    parser.add_argument("--driver-cols", type=str, default=None, help="Fallback comma-separated driver columns when --targets-json is omitted.")
    parser.add_argument("--alphas", type=str, default=None, help="Optional comma-separated ridge alpha grid.")
    parser.add_argument("--n-boot", type=int, default=500, help="Bootstrap resamples for ridge 95% CI (default: 500).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--sign-anchors", type=str, default=None, help='Optional JSON map e.g. \'{"PC1":"precip_mm","PC2":"temp_c"}\'.')
    parser.add_argument("--output-dir", type=Path, help="Directory to write attribution CSV outputs.")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if not args.response_csv or not args.drivers_csv or not args.output_dir:
        print("Error: --response-csv, --drivers-csv, and --output-dir are required unless --self-test is set.", file=sys.stderr)
        return 2

    resp_df = pd.read_csv(args.response_csv)
    drv_df = pd.read_csv(args.drivers_csv)

    if args.targets_json:
        target_specs = json.loads(args.targets_json.read_text(encoding="utf-8"))
    else:
        if not args.response_cols or not args.driver_cols:
            print("Error: Provide either --targets-json or both --response-cols and --driver-cols.", file=sys.stderr)
            return 2
        r_cols = [c.strip() for c in args.response_cols.split(",") if c.strip()]
        d_cols = [c.strip() for c in args.driver_cols.split(",") if c.strip()]
        groups = resp_df[args.group_col].dropna().astype(str).unique().tolist() if args.group_col in resp_df.columns else [None]
        windows = drv_df[args.window_col].dropna().astype(str).unique().tolist() if args.window_col in drv_df.columns else [None]
        target_specs = [
            {"group": g, "metric": m, "windows": windows, "fdr_pool": "default_pool", "drivers": d_cols}
            for g in groups
            for m in r_cols
        ]

    alphas = tuple(float(a.strip()) for a in args.alphas.split(",") if a.strip()) if args.alphas else None
    sign_anchors = json.loads(args.sign_anchors) if args.sign_anchors else None

    fdr_df = run_partial_fdr_attribution(
        resp_df, drv_df, target_specs,
        time_col=args.time_col, group_col=args.group_col, window_col=args.window_col, complete_col=args.complete_col,
    )
    load_df, pca_df = run_pca_attribution(
        resp_df, drv_df, target_specs,
        time_col=args.time_col, group_col=args.group_col, window_col=args.window_col,
        complete_col=args.complete_col, sign_anchors=sign_anchors,
    )
    ridge_df = run_leakage_free_ridge_attribution(
        resp_df, drv_df, target_specs,
        time_col=args.time_col, group_col=args.group_col, window_col=args.window_col,
        complete_col=args.complete_col, alphas=alphas, n_boot=args.n_boot, seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fdr_df.to_csv(args.output_dir / "fdr_partial_attribution.csv", index=False, encoding="utf-8-sig")
    load_df.to_csv(args.output_dir / "pca_loadings.csv", index=False, encoding="utf-8-sig")
    pca_df.to_csv(args.output_dir / "pca_attribution.csv", index=False, encoding="utf-8-sig")
    ridge_df.to_csv(args.output_dir / "ridge_attribution.csv", index=False, encoding="utf-8-sig")

    print(
        json.dumps(
            {
                "status": "OK",
                "output_dir": str(args.output_dir),
                "fdr_rows": int(len(fdr_df)),
                "pca_rows": int(len(pca_df)),
                "ridge_rows": int(len(ridge_df)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
