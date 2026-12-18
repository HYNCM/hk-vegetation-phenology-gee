# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "scipy>=1.10", "pandas>=2.0"]
# ///
"""1D multi-algorithm ensemble phenology extractor (SG upper-envelope, harmonic, cross-year Double Logistic)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter


def _trapezoid_integrate(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    if len(y) < 2:
        return float(np.sum(y))
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz_fn(y, x=x))


def reconstruct_daily_series(
    df_series: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "evi",
    method: str = "savgol_envelope",
    window_days: int = 61,
    polyorder: int = 2,
    n_iter: int = 3,
    value_bounds: tuple[float, float] = (-0.2, 1.0),
) -> pd.DataFrame:
    """Reconstruct discrete composite series into a continuous daily smoothed curve."""
    if df_series.empty or value_col not in df_series.columns:
        return pd.DataFrame(columns=["date", "year", "doy", "val_interp", "val_smooth"])

    clean = (
        df_series.assign(_dt=pd.to_datetime(df_series[date_col]).dt.normalize())
        .dropna(subset=["_dt", value_col])
        .groupby("_dt", as_index=False)[value_col]
        .mean()
        .sort_values("_dt")
        .reset_index(drop=True)
    )
    if clean.empty:
        return pd.DataFrame(columns=["date", "year", "doy", "val_interp", "val_smooth"])

    daily_index = pd.date_range(clean["_dt"].min(), clean["_dt"].max(), freq="D")
    series = clean.set_index("_dt")[value_col].reindex(daily_index)
    val_interp = series.interpolate(method="time").bfill().ffill().to_numpy(dtype=float)

    n_points = len(val_interp)
    if method == "harmonic":
        t_years = np.arange(n_points, dtype=float) / 365.25
        two_pi_t = 2.0 * np.pi * t_years
        design = np.column_stack(
            [
                np.ones(n_points),
                t_years,
                np.cos(two_pi_t),
                np.sin(two_pi_t),
                np.cos(2.0 * two_pi_t),
                np.sin(2.0 * two_pi_t),
            ]
        )
        coef, *_ = np.linalg.lstsq(design, val_interp, rcond=None)
        val_smooth = design @ coef
    elif method == "savgol_envelope":
        eff_win = min(int(window_days), n_points)
        if eff_win % 2 == 0:
            eff_win -= 1
        if eff_win < 5:
            val_smooth = val_interp.copy()
        else:
            eff_order = min(int(polyorder), eff_win - 1)
            y_work = val_interp.copy()
            for _ in range(max(1, int(n_iter))):
                y_fit = savgol_filter(y_work, window_length=eff_win, polyorder=eff_order)
                y_work = np.maximum(y_work, y_fit)
            val_smooth = savgol_filter(y_work, window_length=eff_win, polyorder=eff_order)
    else:
        raise ValueError(f"Unsupported method: {method}")

    val_smooth = np.clip(val_smooth, float(value_bounds[0]), float(value_bounds[1]))
    return pd.DataFrame(
        {
            "date": daily_index,
            "year": daily_index.year.astype(int),
            "doy": daily_index.day_of_year.astype(int),
            "val_interp": val_interp,
            "val_smooth": val_smooth,
        }
    )


def extract_annual_threshold_phenology(
    daily_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    group_name: str,
    date_col: str = "date",
    threshold: float = 0.20,
    min_valid_periods: int = 10,
    min_span_days: int = 260,
) -> pd.DataFrame:
    """Extract annual SOS/POS/EOS/LOS and integrals from daily smoothed series."""
    if daily_df.empty:
        return pd.DataFrame()

    raw_work = raw_df.copy()
    if not raw_work.empty:
        raw_work["_dt"] = pd.to_datetime(raw_work[date_col]).dt.normalize()

    rows: list[dict] = []
    for year, grp in daily_df.groupby("year"):
        grp = grp.sort_values("doy").reset_index(drop=True)
        vals = grp["val_smooth"].to_numpy(dtype=float)
        doys = grp["doy"].to_numpy(dtype=int)
        dates = grp["date"].to_numpy()

        raw_year = raw_work.loc[raw_work["_dt"].dt.year == int(year)] if not raw_work.empty else pd.DataFrame()
        valid_periods = int(len(raw_year))
        span_days = int((raw_year["_dt"].max() - raw_year["_dt"].min()).days) if valid_periods > 0 else 0
        is_complete = bool(
            valid_periods >= int(min_valid_periods)
            and span_days >= int(min_span_days)
            and len(grp) >= int(min_span_days)
        )

        pos_idx = int(np.argmax(vals))
        pos_doy = int(doys[pos_idx])
        pos_date = pd.Timestamp(dates[pos_idx]).strftime("%Y-%m-%d")
        val_max = float(vals[pos_idx])

        left_slice = vals[: pos_idx + 1]
        right_slice = vals[pos_idx:]
        min_left_rel = int(np.argmin(left_slice))
        min_right_rel = int(np.argmin(right_slice))
        min_right_idx = pos_idx + min_right_rel

        base_left = float(left_slice[min_left_rel])
        base_right = float(right_slice[min_right_rel])
        base_mid = 0.5 * (base_left + base_right)
        amp = float(val_max - base_mid)

        thr_left = base_left + threshold * max(val_max - base_left, 0.0)
        sos_cands = np.where(vals[min_left_rel : pos_idx + 1] >= thr_left)[0]
        sos_idx = min_left_rel + int(sos_cands[0]) if len(sos_cands) > 0 else min_left_rel

        thr_right = base_right + threshold * max(val_max - base_right, 0.0)
        eos_cands = np.where(vals[pos_idx : min_right_idx + 1] <= thr_right)[0]
        eos_idx = pos_idx + int(eos_cands[0]) if len(eos_cands) > 0 else min_right_idx

        sos_doy = int(doys[sos_idx])
        eos_doy = int(doys[eos_idx])
        los_days = int(max(eos_doy - sos_doy, 0))

        season_vals = vals[sos_idx : eos_idx + 1]
        season_doys = doys[sos_idx : eos_idx + 1]
        large_int = _trapezoid_integrate(season_vals, season_doys)
        small_int = _trapezoid_integrate(np.maximum(season_vals - base_mid, 0.0), season_doys)

        rows.append(
            {
                "group": group_name,
                "year": int(year),
                "SOS_doy": sos_doy,
                "SOS_date": pd.Timestamp(dates[sos_idx]).strftime("%Y-%m-%d"),
                "POS_doy": pos_doy,
                "POS_date": pos_date,
                "EOS_doy": eos_doy,
                "EOS_date": pd.Timestamp(dates[eos_idx]).strftime("%Y-%m-%d"),
                "LOS_days": los_days,
                "Index_max": round(val_max, 5),
                "Index_base": round(base_mid, 5),
                "Amplitude": round(amp, 5),
                "Large_Integral": round(large_int, 4),
                "Small_Integral": round(small_int, 4),
                "valid_periods": valid_periods,
                "span_days": span_days,
                "is_complete_year": is_complete,
            }
        )

    return pd.DataFrame(rows)


def _double_logistic_fn(t: np.ndarray, w_min: float, amp: float, m_s: float, s: float, m_a: float, a: float) -> np.ndarray:
    g1 = 1.0 / (1.0 + np.exp(np.clip(-m_s * (t - s), -50.0, 50.0)))
    g2 = 1.0 / (1.0 + np.exp(np.clip(m_a * (t - a), -50.0, 50.0)))
    return w_min + amp * (g1 + g2 - 1.0)


def fit_double_logistic_cross_year(
    daily_df: pd.DataFrame,
    target_year: int,
    value_col: str = "val_interp",
    threshold: float = 0.20,
    pre_days: int = 60,
    post_days: int = 60,
) -> dict:
    """Fit 6-parameter Double Logistic over a cross-year window and extract Zhang et al. (2003) 4 turning points."""
    empty_res = {
        "fit_ok": False,
        "fit_R2": np.nan,
        "fit_RMSE": np.nan,
        "DL_SOS_doy": np.nan,
        "DL_POS_doy": np.nan,
        "DL_EOS_doy": np.nan,
        "DL_LOS_days": np.nan,
        "Greenup_doy": np.nan,
        "Maturity_doy": np.nan,
        "Senescence_doy": np.nan,
        "Dormancy_doy": np.nan,
        "Maturity_to_Senescence_days": np.nan,
    }
    if daily_df.empty or value_col not in daily_df.columns:
        return empty_res

    work = daily_df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    jan1 = pd.Timestamp(f"{target_year}-01-01")
    next_jan1 = pd.Timestamp(f"{target_year + 1}-01-01")
    year_len = int((next_jan1 - jan1).days)

    work["rel_doy"] = (work["date"] - jan1).dt.days + 1
    win = work.loc[(work["rel_doy"] >= 1 - pre_days) & (work["rel_doy"] <= year_len + post_days)].sort_values("rel_doy")
    in_yr = win.loc[(win["rel_doy"] >= 1) & (win["rel_doy"] <= year_len)]
    if len(in_yr) < 120:
        return empty_res

    t_win = win["rel_doy"].to_numpy(dtype=float)
    y_win = win[value_col].to_numpy(dtype=float)
    t_yr = in_yr["rel_doy"].to_numpy(dtype=float)
    y_yr = in_yr[value_col].to_numpy(dtype=float)
    if np.isnan(y_win).all() or np.ptp(y_win) < 1e-4:
        return empty_res

    w_min0 = float(np.percentile(y_win, 10))
    w_max0 = float(np.percentile(y_win, 92))
    amp0 = max(w_max0 - w_min0, 0.05)
    y_min, y_max = float(np.min(y_win)), float(np.max(y_win))
    span = max(y_max - y_min, 0.05)

    p0 = [w_min0, amp0, 0.06, 95.0, 0.06, 315.0]
    lower = [y_min - 0.3 * span, 0.005, 0.015, 10.0, 0.015, 195.0]
    upper = [y_max, 2.0 * span, 0.35, 195.0, 0.35, 420.0]

    try:
        popt, _ = curve_fit(_double_logistic_fn, t_win, y_win, p0=p0, bounds=(lower, upper), maxfev=8000)
    except (RuntimeError, ValueError):
        return empty_res

    y_yr_fit = _double_logistic_fn(t_yr, *popt)
    ss_res = float(np.sum((y_yr - y_yr_fit) ** 2))
    ss_tot = float(np.sum((y_yr - np.mean(y_yr)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y_yr - y_yr_fit) ** 2)))
    if r2 < 0.10:
        return empty_res

    t_ext = np.arange(-60.0, 441.0)
    y_ext = _double_logistic_fn(t_ext, *popt)
    y_norm = (y_ext - np.min(y_ext)) / max(np.ptp(y_ext), 1e-6)
    tau = t_ext / 30.0
    dy = np.gradient(y_norm, tau)
    d2y = np.gradient(dy, tau)
    curvature = d2y / np.power(1.0 + dy ** 2, 1.5)
    k_prime_ext = np.gradient(curvature, tau)

    valid_grid = (t_ext >= -30.0) & (t_ext <= 425.0)
    t_g = t_ext[valid_grid]
    y_g = y_ext[valid_grid]
    kp_g = k_prime_ext[valid_grid]

    pos_idx_g = int(np.argmax(y_g))
    dl_pos_doy = int(t_g[pos_idx_g])
    fit_max = float(y_g[pos_idx_g])
    fit_min_left = float(np.min(y_g[: pos_idx_g + 1]))
    fit_min_right = float(np.min(y_g[pos_idx_g:]))

    thr_l = fit_min_left + threshold * max(fit_max - fit_min_left, 0.0)
    sos_cands = np.where(y_g[: pos_idx_g + 1] >= thr_l)[0]
    dl_sos_doy = int(t_g[sos_cands[0]]) if len(sos_cands) > 0 else int(t_g[0])

    thr_r = fit_min_right + threshold * max(fit_max - fit_min_right, 0.0)
    eos_cands = np.where(y_g[pos_idx_g:] <= thr_r)[0]
    dl_eos_doy = int(t_g[pos_idx_g + eos_cands[0]]) if len(eos_cands) > 0 else int(t_g[-1])

    s_param = float(popt[3])
    a_param = float(popt[5])

    up_left_mask = t_g <= min(s_param, t_g[pos_idx_g])
    up_right_mask = (t_g >= s_param) & (t_g <= t_g[pos_idx_g])
    greenup_idx = int(np.argmax(np.where(up_left_mask, kp_g, -np.inf))) if up_left_mask.any() else 0
    maturity_idx = int(np.argmax(np.where(up_right_mask, kp_g, -np.inf))) if up_right_mask.any() else pos_idx_g

    down_left_mask = (t_g >= t_g[pos_idx_g]) & (t_g <= a_param)
    down_right_mask = (t_g >= max(a_param, t_g[pos_idx_g])) & (t_g <= 415)
    senescence_idx = int(np.argmin(np.where(down_left_mask, kp_g, np.inf))) if down_left_mask.any() else pos_idx_g
    dormancy_idx = int(np.argmin(np.where(down_right_mask, kp_g, np.inf))) if down_right_mask.any() else len(t_g) - 1

    greenup_doy = int(t_g[greenup_idx])
    maturity_doy = int(max(t_g[maturity_idx], greenup_doy))
    senescence_doy = int(max(t_g[senescence_idx], maturity_doy))
    dormancy_doy = int(max(t_g[dormancy_idx], senescence_doy))

    return {
        "fit_ok": True,
        "fit_R2": round(r2, 4),
        "fit_RMSE": round(rmse, 5),
        "DL_SOS_doy": dl_sos_doy,
        "DL_POS_doy": dl_pos_doy,
        "DL_EOS_doy": dl_eos_doy,
        "DL_LOS_days": int(max(dl_eos_doy - dl_sos_doy, 0)),
        "Greenup_doy": greenup_doy,
        "Maturity_doy": maturity_doy,
        "Senescence_doy": senescence_doy,
        "Dormancy_doy": dormancy_doy,
        "Maturity_to_Senescence_days": int(max(senescence_doy - maturity_doy, 0)),
    }


def extract_ensemble_phenology(
    raw_df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "evi",
    group_col: Optional[str] = None,
    threshold: float = 0.20,
    mid_threshold: float = 0.50,
    value_bounds: tuple[float, float] = (-0.2, 1.0),
    sg_window: int = 61,
    sg_polyorder: int = 2,
    sg_iter: int = 3,
    cross_year_pad: int = 60,
    min_valid_periods: int = 10,
    min_span_days: int = 260,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run same-definition 3-algorithm ensemble phenology extraction across groups."""
    work = raw_df.dropna(subset=[date_col, value_col]).copy()
    if work.empty:
        return pd.DataFrame(), pd.DataFrame()

    if group_col and group_col in work.columns:
        groups = list(work.groupby(group_col, sort=False))
    else:
        groups = [("all", work)]

    detail_frames: list[pd.DataFrame] = []
    summary_rows: list[dict] = []

    for grp_name, sub_raw in groups:
        grp_str = str(grp_name)
        daily_sg = reconstruct_daily_series(
            sub_raw, date_col=date_col, value_col=value_col, method="savgol_envelope",
            window_days=sg_window, polyorder=sg_polyorder, n_iter=sg_iter, value_bounds=value_bounds,
        )
        daily_hm = reconstruct_daily_series(
            sub_raw, date_col=date_col, value_col=value_col, method="harmonic", value_bounds=value_bounds,
        )

        ann_sg = extract_annual_threshold_phenology(
            daily_sg, sub_raw, grp_str, date_col=date_col, threshold=threshold,
            min_valid_periods=min_valid_periods, min_span_days=min_span_days,
        )
        ann_mid = extract_annual_threshold_phenology(
            daily_sg, sub_raw, grp_str, date_col=date_col, threshold=mid_threshold,
            min_valid_periods=min_valid_periods, min_span_days=min_span_days,
        )
        ann_hm = extract_annual_threshold_phenology(
            daily_hm, sub_raw, grp_str, date_col=date_col, threshold=threshold,
            min_valid_periods=min_valid_periods, min_span_days=min_span_days,
        )

        ann_sg["method"] = f"savgol_{int(round(threshold * 100))}"
        ann_mid["method"] = f"savgol_{int(round(mid_threshold * 100))}"
        ann_hm["method"] = f"harmonic_{int(round(threshold * 100))}"

        dl_rows: list[dict] = []
        for yr, _ in daily_sg.groupby("year"):
            dl_res = fit_double_logistic_cross_year(
                daily_sg, target_year=int(yr), value_col="val_interp",
                threshold=threshold, pre_days=cross_year_pad, post_days=cross_year_pad,
            )
            meta = ann_sg.loc[ann_sg["year"] == int(yr)]
            is_comp = bool(meta["is_complete_year"].iloc[0]) if not meta.empty else False
            dl_rows.append(
                {
                    "group": grp_str,
                    "year": int(yr),
                    "SOS_doy": dl_res["DL_SOS_doy"],
                    "POS_doy": dl_res["DL_POS_doy"],
                    "EOS_doy": dl_res["DL_EOS_doy"],
                    "LOS_days": dl_res["DL_LOS_days"],
                    "Greenup_doy": dl_res["Greenup_doy"],
                    "Maturity_doy": dl_res["Maturity_doy"],
                    "Senescence_doy": dl_res["Senescence_doy"],
                    "Dormancy_doy": dl_res["Dormancy_doy"],
                    "Maturity_to_Senescence_days": dl_res["Maturity_to_Senescence_days"],
                    "DL_R2": dl_res["fit_R2"],
                    "DL_RMSE": dl_res["fit_RMSE"],
                    "is_complete_year": is_comp,
                    "method": f"double_logistic_{int(round(threshold * 100))}",
                }
            )
        ann_dl = pd.DataFrame(dl_rows)

        base_cols = ["group", "year", "SOS_doy", "POS_doy", "EOS_doy", "LOS_days", "is_complete_year", "method"]
        detail_same = pd.concat([ann_sg[base_cols], ann_hm[base_cols], ann_dl[base_cols]], ignore_index=True)
        detail_frames.append(pd.concat([detail_same, ann_mid[base_cols]], ignore_index=True))

        for yr, grp_df in detail_same.groupby("year"):
            comp = bool(grp_df["is_complete_year"].iloc[0])
            dl_info = ann_dl.loc[ann_dl["year"] == int(yr)].iloc[0]
            sg_info = ann_sg.loc[ann_sg["year"] == int(yr)].iloc[0]
            mid_info = ann_mid.loc[ann_mid["year"] == int(yr)].iloc[0]

            sos_v = grp_df["SOS_doy"].dropna().to_numpy(dtype=float)
            pos_v = grp_df["POS_doy"].dropna().to_numpy(dtype=float)
            eos_v = grp_df["EOS_doy"].dropna().to_numpy(dtype=float)
            los_v = grp_df["LOS_days"].dropna().to_numpy(dtype=float)

            summary_rows.append(
                {
                    "group": grp_str,
                    "year": int(yr),
                    "is_complete_year": comp,
                    "SOS_mean": round(float(np.mean(sos_v)), 1) if len(sos_v) else np.nan,
                    "SOS_std": round(float(np.std(sos_v)), 1) if len(sos_v) else np.nan,
                    "POS_mean": round(float(np.mean(pos_v)), 1) if len(pos_v) else np.nan,
                    "EOS_mean": round(float(np.mean(eos_v)), 1) if len(eos_v) else np.nan,
                    "EOS_std": round(float(np.std(eos_v)), 1) if len(eos_v) else np.nan,
                    "LOS_mean": round(float(np.mean(los_v)), 1) if len(los_v) else np.nan,
                    "LOS_std": round(float(np.std(los_v)), 1) if len(los_v) else np.nan,
                    "Mid_Greenup_doy": int(mid_info["SOS_doy"]),
                    "Mid_Senescence_doy": int(mid_info["EOS_doy"]),
                    "Index_max_sg": sg_info["Index_max"],
                    "Amplitude_sg": sg_info["Amplitude"],
                    "Large_Integral_sg": sg_info["Large_Integral"],
                    "Small_Integral_sg": sg_info["Small_Integral"],
                    "Greenup_doy": dl_info["Greenup_doy"],
                    "Maturity_doy": dl_info["Maturity_doy"],
                    "Senescence_doy": dl_info["Senescence_doy"],
                    "Dormancy_doy": dl_info["Dormancy_doy"],
                    "Maturity_to_Senescence_days": dl_info["Maturity_to_Senescence_days"],
                    "DL_R2": dl_info["DL_R2"],
                    "DL_RMSE": dl_info["DL_RMSE"],
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(["group", "year"]).reset_index(drop=True)
    detail_df = pd.concat(detail_frames, ignore_index=True).sort_values(["group", "year", "method"]).reset_index(drop=True)
    return summary_df, detail_df


def run_self_test() -> int:
    """Offline deterministic self-test on 5-year 16-day seasonal curve with simulated cloud dips."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", "2024-12-25", freq="16D")
    doys = dates.day_of_year.to_numpy(dtype=float)
    # Clean asymmetric seasonal curve + simulated cloud dips
    g1 = 1.0 / (1.0 + np.exp(-0.08 * (doys - 95.0)))
    g2 = 1.0 / (1.0 + np.exp(0.06 * (doys - 295.0)))
    evi = 0.25 + 0.42 * (g1 + g2 - 1.0) + rng.normal(0.0, 0.008, size=len(dates))
    # Inject 4 summer cloud dips
    dip_idx = np.where((doys > 150) & (doys < 240))[0][::8]
    evi[dip_idx] -= 0.12

    df = pd.DataFrame({"date": dates, "veg_type": "forest", "evi": evi})
    summary_df, detail_df = extract_ensemble_phenology(df, date_col="date", value_col="evi", group_col="veg_type")

    comp = summary_df.loc[summary_df["is_complete_year"]]
    assert len(comp) >= 4, f"Expected >=4 complete years, got {len(comp)}"
    min_r2 = float(comp["DL_R2"].min())
    max_sos_std = float(comp["SOS_std"].max())
    assert min_r2 > 0.90, f"Expected DL_R2 > 0.90, got {min_r2}"
    assert max_sos_std < 15.0, f"Expected SOS_std < 15, got {max_sos_std}"

    for _, row in comp.iterrows():
        assert row["Greenup_doy"] <= row["Maturity_doy"] <= row["Senescence_doy"] <= row["Dormancy_doy"], (
            f"Zhang turning points out of order: {row.to_dict()}"
        )

    print(
        json.dumps(
            {
                "status": "PASS",
                "complete_years": int(len(comp)),
                "min_DL_R2": round(min_r2, 4),
                "max_SOS_std": round(max_sos_std, 2),
                "detail_rows": int(len(detail_df)),
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="1D multi-algorithm ensemble phenology extractor CLI.")
    parser.add_argument("--input", type=Path, help="Input CSV path.")
    parser.add_argument("--date-col", type=str, default="date", help="Date column name (default: date).")
    parser.add_argument("--value-col", type=str, default="evi", help="Vegetation index column name (default: evi).")
    parser.add_argument("--group-col", type=str, default=None, help="Optional grouping column (e.g., veg_type).")
    parser.add_argument("--threshold", type=float, default=0.20, help="Primary dynamic threshold (default: 0.20).")
    parser.add_argument("--mid-threshold", type=float, default=0.50, help="Midpoint threshold (default: 0.50).")
    parser.add_argument("--value-bounds", type=str, default="-0.2,1.0", help="Physical clip bounds lo,hi (default: -0.2,1.0).")
    parser.add_argument("--sg-window", type=int, default=61, help="Savitzky-Golay window days (default: 61).")
    parser.add_argument("--sg-polyorder", type=int, default=2, help="Savitzky-Golay polynomial order (default: 2).")
    parser.add_argument("--sg-iter", type=int, default=3, help="Upper-envelope iterations (default: 3).")
    parser.add_argument("--cross-year-pad", type=int, default=60, help="Cross-year padding days for Double Logistic (default: 60).")
    parser.add_argument("--min-valid-periods", type=int, default=10, help="Min observations per year for completeness (default: 10).")
    parser.add_argument("--min-span-days", type=int, default=260, help="Min observation span days for completeness (default: 260).")
    parser.add_argument("--output-summary-csv", type=Path, help="Output ensemble summary CSV path.")
    parser.add_argument("--output-detail-csv", type=Path, default=None, help="Optional per-method detail CSV path.")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if not args.input or not args.output_summary_csv:
        print("Error: --input and --output-summary-csv are required unless --self-test is set.", file=sys.stderr)
        return 2

    df = pd.read_csv(args.input)
    lo, hi = [float(x.strip()) for x in args.value_bounds.split(",")]
    summary_df, detail_df = extract_ensemble_phenology(
        raw_df=df,
        date_col=args.date_col,
        value_col=args.value_col,
        group_col=args.group_col,
        threshold=args.threshold,
        mid_threshold=args.mid_threshold,
        value_bounds=(lo, hi),
        sg_window=args.sg_window,
        sg_polyorder=args.sg_polyorder,
        sg_iter=args.sg_iter,
        cross_year_pad=args.cross_year_pad,
        min_valid_periods=args.min_valid_periods,
        min_span_days=args.min_span_days,
    )

    args.output_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(args.output_summary_csv, index=False, encoding="utf-8-sig")
    if args.output_detail_csv:
        args.output_detail_csv.parent.mkdir(parents=True, exist_ok=True)
        detail_df.to_csv(args.output_detail_csv, index=False, encoding="utf-8-sig")

    print(
        json.dumps(
            {
                "status": "OK",
                "summary_rows": int(len(summary_df)),
                "complete_years": int(summary_df["is_complete_year"].sum()) if not summary_df.empty else 0,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
