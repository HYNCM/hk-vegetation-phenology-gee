# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "scipy>=1.10", "pandas>=2.0"]
# ///
"""Per-seasonal-bin Theil-Sen drift-free Z-score anomaly detector and extreme-event resilience evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import theilslopes


def compute_detrended_anomalies_and_events(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "value",
    period_start_col: Optional[str] = "period_start",
    period_end_col: Optional[str] = "period_end",
    coverage_col: Optional[str] = "valid_pixels",
    group_col: Optional[str] = None,
    group_value: Optional[str] = None,
    bin_mode: str = "halfmonth",
    min_coverage_frac: float = 0.20,
    min_window_days: int = 8,
    z_threshold: float = -1.5,
    event_specs: Optional[list[dict]] = None,
    pre_window_days: tuple[int, int] = (60, 5),
    post_window_days: int = 60,
    recovery_max_days: int = 240,
    recovery_z: float = -0.5,
    recovery_ratio: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-bin Theil-Sen detrended Z-scores and assess extreme-event resistance & recovery."""
    sub = df.copy()
    if group_col and group_value is not None and group_col in sub.columns:
        sub = sub.loc[sub[group_col].astype(str) == str(group_value)].copy()

    sub["date"] = pd.to_datetime(sub[date_col]).dt.normalize()
    has_period = bool(
        period_start_col and period_end_col
        and period_start_col in sub.columns
        and period_end_col in sub.columns
    )
    if has_period:
        sub["period_start"] = pd.to_datetime(sub[period_start_col]).dt.normalize()
        sub["period_end"] = pd.to_datetime(sub[period_end_col]).dt.normalize()
        win_days = (sub["period_end"] - sub["period_start"]).dt.days
        sub = sub.loc[win_days >= int(min_window_days)].copy()

    sub["val"] = pd.to_numeric(sub[value_col], errors="coerce")
    sub = sub.dropna(subset=["date", "val"]).sort_values("date").reset_index(drop=True)
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    ref_dt = sub["period_start"] if has_period else sub["date"]
    sub["year"] = ref_dt.dt.year.astype(int)
    sub["month"] = ref_dt.dt.month.astype(int)
    sub["doy"] = sub["date"].dt.day_of_year.astype(int)

    if bin_mode == "halfmonth":
        sub["period_bin"] = ((ref_dt.dt.month - 1) * 2 + (ref_dt.dt.day >= 16).astype(int)).astype(int)
        res_uncert = 15
    elif bin_mode == "month":
        sub["period_bin"] = (ref_dt.dt.month - 1).astype(int)
        res_uncert = 30
    elif bin_mode == "doy15":
        sub["period_bin"] = ((sub["doy"] - 1) // 15).clip(0, 23).astype(int)
        res_uncert = 15
    elif bin_mode == "doy16":
        sub["period_bin"] = ((sub["doy"] - 1) // 16).clip(0, 22).astype(int)
        res_uncert = 16
    else:
        raise ValueError(f"Unsupported bin_mode: {bin_mode}")

    if coverage_col and coverage_col in sub.columns and not sub[coverage_col].dropna().empty:
        cov_vals = pd.to_numeric(sub[coverage_col], errors="coerce")
        max_cov = float(cov_vals.max())
        min_cov = max_cov * float(min_coverage_frac)
        sub["is_high_coverage"] = cov_vals >= min_cov
    else:
        sub["is_high_coverage"] = True

    sub["clim_mean"] = np.nan
    sub["expected_val"] = np.nan
    sub["detrend_std"] = np.nan
    raw_std_arr = np.full(len(sub), np.nan, dtype=float)

    for _, idx in sub.groupby("period_bin").groups.items():
        idx_arr = list(idx)
        grp = sub.loc[idx_arr]
        hi = grp.loc[grp["is_high_coverage"]]
        fit_src = hi if len(hi) >= 6 else grp
        x_fit = fit_src["year"].to_numpy(dtype=float)
        y_fit = fit_src["val"].to_numpy(dtype=float)

        c_mean = float(np.mean(y_fit))
        r_std = float(np.std(y_fit, ddof=1)) if len(y_fit) > 1 else np.nan
        if len(y_fit) >= 6 and np.ptp(x_fit) >= 5:
            ts_res = theilslopes(y_fit, x_fit)
            exp_fit = ts_res.intercept + ts_res.slope * x_fit
            expected_all = ts_res.intercept + ts_res.slope * grp["year"].to_numpy(dtype=float)
        else:
            exp_fit = np.full_like(y_fit, c_mean)
            expected_all = np.full(len(grp), c_mean, dtype=float)

        resid_fit = y_fit - exp_fit
        d_std = float(np.std(resid_fit, ddof=1)) if len(resid_fit) > 1 else float(np.std(resid_fit))

        sub.loc[idx_arr, "clim_mean"] = c_mean
        sub.loc[idx_arr, "expected_val"] = expected_all
        sub.loc[idx_arr, "detrend_std"] = d_std if d_std > 1e-6 else np.nan
        raw_std_arr[idx_arr] = r_std if (np.isfinite(r_std) and r_std > 1e-6) else np.nan

    sub["anom_undetr"] = (sub["val"] - sub["clim_mean"]).round(5)
    sub["z_score_undetr"] = ((sub["val"] - sub["clim_mean"]) / raw_std_arr).round(4)
    sub["anom"] = (sub["val"] - sub["expected_val"]).round(5)
    sub["z_score"] = (sub["anom"] / sub["detrend_std"]).round(4)

    neg_anoms = sub.loc[sub["z_score"] <= float(z_threshold)].sort_values("z_score").reset_index(drop=True)

    event_rows: list[dict] = []
    for ev in (event_specs or []):
        ev_dt = pd.Timestamp(ev["event_date"])
        pre_start = ev_dt - pd.Timedelta(days=int(pre_window_days[0]))
        pre_end = ev_dt - pd.Timedelta(days=int(pre_window_days[1]))
        pre_win = sub.loc[(sub["date"] >= pre_start) & (sub["date"] <= pre_end) & (sub["is_high_coverage"])]
        if pre_win.empty:
            pre_win = sub.loc[(sub["date"] >= pre_start) & (sub["date"] <= pre_end)]

        if has_period:
            post_win = sub.loc[(sub["period_end"] > ev_dt) & (sub["date"] <= ev_dt + pd.Timedelta(days=int(post_window_days)))]
        else:
            post_win = sub.loc[(sub["date"] >= ev_dt) & (sub["date"] <= ev_dt + pd.Timedelta(days=int(post_window_days)))]

        post_hi = post_win.loc[post_win["is_high_coverage"]]
        post_eval = post_hi if not post_hi.empty else post_win

        if post_eval.empty or post_eval["z_score"].dropna().empty:
            event_rows.append(
                {
                    "event_name": ev["event_name"],
                    "event_date": ev["event_date"],
                    "pre_mean": np.nan,
                    "expected_val": np.nan,
                    "min_date": None,
                    "min_val": np.nan,
                    "min_z_score": np.nan,
                    "min_z_score_undetr": np.nan,
                    "drop_abs": np.nan,
                    "drop_pct": np.nan,
                    "recovery_date": None,
                    "recovery_days": np.nan,
                    "resolution_uncertainty_days": res_uncert,
                    "note": "insufficient_post_event_observations",
                }
            )
            continue

        min_row = post_eval.loc[post_eval["z_score"].idxmin()]
        min_dt = pd.Timestamp(min_row["date"])
        min_val = float(min_row["val"])
        exp_val = float(min_row["expected_val"]) if np.isfinite(min_row["expected_val"]) else float(min_row["clim_mean"])
        pre_mean = float(pre_win["val"].mean()) if not pre_win.empty else exp_val
        min_z = float(min_row["z_score"])
        min_z_undetr = float(min_row["z_score_undetr"]) if np.isfinite(min_row["z_score_undetr"]) else np.nan
        drop_abs = min_val - exp_val
        drop_pct = (drop_abs / exp_val) * 100.0 if abs(exp_val) > 1e-9 else np.nan

        after_min = sub.loc[
            (sub["date"] > min_dt)
            & (sub["date"] <= ev_dt + pd.Timedelta(days=int(recovery_max_days)))
            & (sub["is_high_coverage"])
        ]
        rec_cands = after_min.loc[
            (after_min["z_score"] >= float(recovery_z))
            & (after_min["val"] >= after_min["expected_val"] * float(recovery_ratio))
        ]

        if min_z >= float(recovery_z) and (np.isnan(drop_pct) or drop_pct > -(1.0 - float(recovery_ratio)) * 100.0):
            rec_date_str = min_dt.strftime("%Y-%m-%d")
            rec_days = 0
            note = "weak_or_local_impact"
        elif not rec_cands.empty:
            rec_dt = pd.Timestamp(rec_cands.iloc[0]["date"])
            rec_date_str = rec_dt.strftime("%Y-%m-%d")
            rec_days = int(max((rec_dt - ev_dt).days, 0))
            note = "recovered"
        else:
            rec_date_str = None
            rec_days = np.nan
            note = f"not_recovered_within_{recovery_max_days}d"

        event_rows.append(
            {
                "event_name": ev["event_name"],
                "event_date": ev["event_date"],
                "pre_mean": round(pre_mean, 5),
                "expected_val": round(exp_val, 5),
                "min_date": min_dt.strftime("%Y-%m-%d"),
                "min_val": round(min_val, 5),
                "min_z_score": round(min_z, 4),
                "min_z_score_undetr": round(min_z_undetr, 4) if np.isfinite(min_z_undetr) else np.nan,
                "drop_abs": round(drop_abs, 5),
                "drop_pct": round(drop_pct, 2) if np.isfinite(drop_pct) else np.nan,
                "recovery_date": rec_date_str,
                "recovery_days": rec_days,
                "resolution_uncertainty_days": res_uncert,
                "note": note,
            }
        )

    return sub, neg_anoms, pd.DataFrame(event_rows)


def run_self_test() -> int:
    """Offline deterministic self-test proving drift-free Z-score detects late-record shock masked by trend."""
    rng = np.random.default_rng(11)
    rows = []
    for yr in range(2000, 2020):
        for m in range(1, 13):
            for day in (8, 23):
                dt = pd.Timestamp(year=yr, month=m, day=day)
                doy = dt.day_of_year
                seasonal = 0.40 + 0.15 * np.sin(2.0 * np.pi * (doy - 80) / 365.25)
                drift = 0.008 * (yr - 2000)
                val = seasonal + drift + rng.normal(0.0, 0.012)
                if yr == 2018 and dt in (pd.Timestamp("2018-09-23"), pd.Timestamp("2018-10-08")):
                    val -= 0.085
                rows.append({"date": dt, "value": val, "valid_pixels": 1000})

    df = pd.DataFrame(rows)
    events = [{"event_name": "Synthetic Storm 2018", "event_date": "2018-09-15"}]
    _, neg_df, ev_df = compute_detrended_anomalies_and_events(df, event_specs=events)

    row = ev_df.iloc[0]
    assert row["min_z_score"] < -3.0, f"Expected drift-free min_z_score < -3.0, got {row['min_z_score']}"
    assert row["min_z_score"] < row["min_z_score_undetr"] - 1.5, "Drift-free Z must detect shock stronger than undetr Z"
    assert row["note"] == "recovered" and 20 <= row["recovery_days"] <= 90, f"Unexpected recovery: {row.to_dict()}"

    print(
        json.dumps(
            {
                "status": "PASS",
                "min_z_score": float(row["min_z_score"]),
                "min_z_score_undetr": float(row["min_z_score_undetr"]),
                "recovery_days": int(row["recovery_days"]),
                "n_neg_anomalies": int(len(neg_df)),
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Drift-free per-slot Z-score anomaly and extreme event resilience CLI.")
    parser.add_argument("--series-csv", type=Path, help="Input time-series CSV.")
    parser.add_argument("--date-col", type=str, default="date", help="Date column name (default: date).")
    parser.add_argument("--value-col", type=str, default="value", help="Numeric value column name (default: value).")
    parser.add_argument("--period-start-col", type=str, default="period_start", help="Optional composite period start column.")
    parser.add_argument("--period-end-col", type=str, default="period_end", help="Optional composite period end column.")
    parser.add_argument("--coverage-col", type=str, default="valid_pixels", help="Optional pixel coverage count column.")
    parser.add_argument("--group-col", type=str, default=None, help="Optional group column to filter on.")
    parser.add_argument("--group-value", type=str, default=None, help="Group value to filter when --group-col is set.")
    parser.add_argument("--bin-mode", choices=["halfmonth", "month", "doy15", "doy16"], default="halfmonth")
    parser.add_argument("--min-coverage-frac", type=float, default=0.20, help="Min coverage fraction for baseline fit.")
    parser.add_argument("--min-window-days", type=int, default=8, help="Minimum composite window duration in days.")
    parser.add_argument("--z-threshold", type=float, default=-1.5, help="Threshold for negative anomaly flag.")
    parser.add_argument("--events-json", type=Path, default=None, help="JSON list of {event_name, event_date} dicts.")
    parser.add_argument("--pre-window-days", type=str, default="60,5", help="Pre-event baseline window days before event (start,end).")
    parser.add_argument("--post-window-days", type=int, default=60, help="Post-event nadir search window (days).")
    parser.add_argument("--recovery-max-days", type=int, default=240, help="Max recovery search window (days).")
    parser.add_argument("--recovery-z", type=float, default=-0.5, help="Recovery Z-score threshold.")
    parser.add_argument("--recovery-ratio", type=float, default=0.95, help="Recovery expected-value ratio threshold.")
    parser.add_argument("--output-anomalies-csv", type=Path, default=None, help="Output full anomaly series CSV.")
    parser.add_argument("--output-events-csv", type=Path, default=None, help="Output extreme event resilience CSV.")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if not args.series_csv:
        print("Error: --series-csv is required unless --self-test is set.", file=sys.stderr)
        return 2

    df = pd.read_csv(args.series_csv)
    event_specs = json.loads(args.events_json.read_text(encoding="utf-8")) if args.events_json else None
    pre_parts = [int(x.strip()) for x in args.pre_window_days.split(",")]
    pre_win = (pre_parts[0], pre_parts[1])

    anom_df, neg_df, ev_df = compute_detrended_anomalies_and_events(
        df=df,
        date_col=args.date_col,
        value_col=args.value_col,
        period_start_col=args.period_start_col,
        period_end_col=args.period_end_col,
        coverage_col=args.coverage_col,
        group_col=args.group_col,
        group_value=args.group_value,
        bin_mode=args.bin_mode,
        min_coverage_frac=args.min_coverage_frac,
        min_window_days=args.min_window_days,
        z_threshold=args.z_threshold,
        event_specs=event_specs,
        pre_window_days=pre_win,
        post_window_days=args.post_window_days,
        recovery_max_days=args.recovery_max_days,
        recovery_z=args.recovery_z,
        recovery_ratio=args.recovery_ratio,
    )

    if args.output_anomalies_csv:
        args.output_anomalies_csv.parent.mkdir(parents=True, exist_ok=True)
        anom_df.to_csv(args.output_anomalies_csv, index=False, encoding="utf-8-sig")
    if args.output_events_csv:
        args.output_events_csv.parent.mkdir(parents=True, exist_ok=True)
        ev_df.to_csv(args.output_events_csv, index=False, encoding="utf-8-sig")

    print(
        json.dumps(
            {
                "status": "OK",
                "total_records": int(len(anom_df)),
                "neg_anomalies": int(len(neg_df)),
                "events_evaluated": int(len(ev_df)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
