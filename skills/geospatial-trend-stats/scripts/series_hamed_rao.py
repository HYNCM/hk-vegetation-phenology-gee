# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "scipy>=1.10", "pandas>=2.0"]
# ///
"""1D time-series trend analysis with Theil-Sen, standard MK, Hamed-Rao (1998) modified MK, and BH-FDR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm, theilslopes


def benjamini_hochberg_fdr(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Apply Benjamini-Hochberg False Discovery Rate (FDR) adjustment."""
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


def hamed_rao_modified_mk(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute Theil-Sen slope/intercept, standard MK, and Hamed & Rao (1998) modified MK."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    n = len(ya)
    if n < 4 or np.ptp(xa) < 1e-12:
        return {
            "sen_slope": np.nan,
            "sen_intercept": np.nan,
            "kendall_tau": np.nan,
            "p_std_mk": np.nan,
            "p_hamed_rao": np.nan,
            "ess_factor": np.nan,
            "lag1_resid_r": np.nan,
        }

    order = np.argsort(xa)
    xa, ya = xa[order], ya[order]

    ts = theilslopes(ya, xa)
    tau, p_std = kendalltau(xa, ya)

    s_stat = 0.0
    for i in range(n - 1):
        s_stat += float(np.sum(np.sign(ya[i + 1 :] - ya[i])))
    var_s = n * (n - 1.0) * (2.0 * n + 5.0) / 18.0

    resid = ya - ts.slope * xa
    lag1_r = (
        float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
        if len(resid) >= 4 and np.std(resid[:-1]) > 1e-12 and np.std(resid[1:]) > 1e-12
        else np.nan
    )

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
        p_hr = float(p_std) if np.isfinite(p_std) else np.nan
    else:
        var_s_mod = var_s * n_ns
        if s_stat > 0:
            z_mod = (s_stat - 1.0) / np.sqrt(var_s_mod)
        elif s_stat < 0:
            z_mod = (s_stat + 1.0) / np.sqrt(var_s_mod)
        else:
            z_mod = 0.0
        p_hr = float(2.0 * norm.sf(abs(z_mod)))

    return {
        "sen_slope": float(ts.slope),
        "sen_intercept": float(ts.intercept),
        "kendall_tau": float(tau) if np.isfinite(tau) else np.nan,
        "p_std_mk": float(p_std) if np.isfinite(p_std) else np.nan,
        "p_hamed_rao": p_hr,
        "ess_factor": float(max(n_ns, 1.0)),
        "lag1_resid_r": lag1_r,
    }


def _classify_trend(slope: float, p_hr: float, q_hr: float) -> str:
    if not np.isfinite(p_hr) or not np.isfinite(slope):
        return "insufficient_data"
    direction = "increasing" if slope > 0 else ("decreasing" if slope < 0 else "flat")
    if np.isfinite(q_hr) and q_hr < 0.05:
        return f"fdr_significant_{direction} (q<0.05)"
    if p_hr < 0.05:
        return f"nominal_significant_{direction} (p_hr<0.05)"
    if p_hr < 0.10:
        return f"marginal_{direction} (p_hr<0.10)"
    return "no_significant_trend"


def analyze_series_dataframe(
    df: pd.DataFrame,
    time_col: str,
    value_cols: list[str],
    group_col: Optional[str] = None,
    fdr_pool_col: Optional[str] = None,
    min_obs: int = 4,
) -> pd.DataFrame:
    """Compute trend statistics across groups and value columns, with per-pool BH-FDR."""
    work = df.copy()
    if group_col and group_col in work.columns:
        groups = work.groupby(group_col, sort=False)
    else:
        work["_all_group"] = "all"
        groups = work.groupby("_all_group", sort=False)

    records: list[dict] = []
    for grp_name, sub in groups:
        sub = sub.sort_values(time_col)
        t_vals = pd.to_numeric(sub[time_col], errors="coerce").to_numpy(dtype=float)
        pool_val = str(sub[fdr_pool_col].iloc[0]) if fdr_pool_col and fdr_pool_col in sub.columns else "global"

        for vcol in value_cols:
            if vcol not in sub.columns:
                continue
            y_vals = pd.to_numeric(sub[vcol], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(t_vals) & np.isfinite(y_vals)
            n_ok = int(np.sum(ok))
            if n_ok < min_obs:
                records.append(
                    {
                        "group": str(grp_name),
                        "metric": vcol,
                        "fdr_pool": pool_val,
                        "n_obs": n_ok,
                        "time_start": float(np.nanmin(t_vals[ok])) if n_ok else np.nan,
                        "time_end": float(np.nanmax(t_vals[ok])) if n_ok else np.nan,
                        "mean_val": float(np.nanmean(y_vals[ok])) if n_ok else np.nan,
                        "sen_slope": np.nan,
                        "sen_intercept": np.nan,
                        "kendall_tau": np.nan,
                        "p_std_mk": np.nan,
                        "p_hamed_rao": np.nan,
                        "ess_factor": np.nan,
                        "lag1_resid_r": np.nan,
                    }
                )
                continue

            res = hamed_rao_modified_mk(t_vals[ok], y_vals[ok])
            records.append(
                {
                    "group": str(grp_name),
                    "metric": vcol,
                    "fdr_pool": pool_val,
                    "n_obs": n_ok,
                    "time_start": float(np.min(t_vals[ok])),
                    "time_end": float(np.max(t_vals[ok])),
                    "mean_val": round(float(np.mean(y_vals[ok])), 6),
                    "sen_slope": round(res["sen_slope"], 6) if np.isfinite(res["sen_slope"]) else np.nan,
                    "sen_intercept": round(res["sen_intercept"], 6) if np.isfinite(res["sen_intercept"]) else np.nan,
                    "kendall_tau": round(res["kendall_tau"], 5) if np.isfinite(res["kendall_tau"]) else np.nan,
                    "p_std_mk": round(res["p_std_mk"], 6) if np.isfinite(res["p_std_mk"]) else np.nan,
                    "p_hamed_rao": round(res["p_hamed_rao"], 6) if np.isfinite(res["p_hamed_rao"]) else np.nan,
                    "ess_factor": round(res["ess_factor"], 4) if np.isfinite(res["ess_factor"]) else np.nan,
                    "lag1_resid_r": round(res["lag1_resid_r"], 5) if np.isfinite(res["lag1_resid_r"]) else np.nan,
                }
            )

    out_df = pd.DataFrame(records)
    if out_df.empty:
        return out_df

    out_df["q_std_mk"] = np.nan
    out_df["q_hamed_rao"] = np.nan
    for _, idx_grp in out_df.groupby("fdr_pool").groups.items():
        idx_list = list(idx_grp)
        out_df.loc[idx_list, "q_std_mk"] = np.round(
            benjamini_hochberg_fdr(out_df.loc[idx_list, "p_std_mk"].to_numpy()), 6
        )
        out_df.loc[idx_list, "q_hamed_rao"] = np.round(
            benjamini_hochberg_fdr(out_df.loc[idx_list, "p_hamed_rao"].to_numpy()), 6
        )

    out_df["trend_status"] = [
        _classify_trend(s, phr, qhr)
        for s, phr, qhr in zip(out_df["sen_slope"], out_df["p_hamed_rao"], out_df["q_hamed_rao"])
    ]
    return out_df


def run_self_test() -> int:
    """Offline deterministic self-test for Hamed-Rao MK, ESS inflation, and BH-FDR."""
    rng = np.random.default_rng(123)
    years = np.arange(2000, 2030, dtype=float)
    n = len(years)

    # 1. Pure monotonic linear trend
    y_lin = 0.05 * (years - 2000.0) + 1.0
    r_lin = hamed_rao_modified_mk(years, y_lin)
    assert abs(r_lin["sen_slope"] - 0.05) < 1e-6, f"Expected slope 0.05, got {r_lin['sen_slope']}"
    assert r_lin["p_std_mk"] < 1e-6, f"Expected p_std_mk < 1e-6, got {r_lin['p_std_mk']}"

    # 2. Strong AR(1) autocorrelated residuals with small drift -> ESS > 1 and p_hamed_rao >= p_std_mk
    eps = rng.normal(0.0, 0.3, size=n)
    ar1 = np.zeros(n, dtype=float)
    for i in range(1, n):
        ar1[i] = 0.85 * ar1[i - 1] + eps[i]
    y_ar = 0.02 * (years - 2000.0) + ar1
    r_ar = hamed_rao_modified_mk(years, y_ar)
    assert r_ar["ess_factor"] > 1.0, f"Expected ess_factor > 1.0 on AR(1) series, got {r_ar['ess_factor']}"
    assert r_ar["p_hamed_rao"] >= r_ar["p_std_mk"] - 1e-9, "Expected Hamed-Rao p >= standard MK p"

    # 3. BH-FDR monotonicity & bounds
    p_in = np.array([0.001, 0.04, 0.03, 0.50, np.nan])
    q_out = benjamini_hochberg_fdr(p_in)
    assert np.isnan(q_out[4])
    assert np.all(q_out[:4] >= p_in[:4] - 1e-12)
    assert q_out[2] <= q_out[1] + 1e-12

    summary = {
        "status": "PASS",
        "linear_slope": round(r_lin["sen_slope"], 6),
        "ar1_ess_factor": round(r_ar["ess_factor"], 4),
        "ar1_p_std_mk": round(r_ar["p_std_mk"], 6),
        "ar1_p_hamed_rao": round(r_ar["p_hamed_rao"], 6),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="1D time-series Theil-Sen, Hamed-Rao MK, and BH-FDR CLI.")
    parser.add_argument("--input", type=Path, help="Input CSV path.")
    parser.add_argument("--time-col", type=str, default="year", help="Numeric time column name (default: year).")
    parser.add_argument("--value-cols", type=str, help="Comma-separated numeric value column names.")
    parser.add_argument("--group-col", type=str, default=None, help="Optional grouping column (e.g., zone or site).")
    parser.add_argument("--fdr-pool-col", type=str, default=None, help="Optional independent FDR pool column.")
    parser.add_argument("--min-obs", type=int, default=4, help="Minimum valid observations required (default: 4).")
    parser.add_argument("--output-csv", type=Path, help="Output CSV path.")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if not args.input or not args.value_cols or not args.output_csv:
        print("Error: --input, --value-cols, and --output-csv are required unless --self-test is set.", file=sys.stderr)
        return 2

    df = pd.read_csv(args.input)
    value_cols = [c.strip() for c in args.value_cols.split(",") if c.strip()]
    out_df = analyze_series_dataframe(
        df=df,
        time_col=args.time_col,
        value_cols=value_cols,
        group_col=args.group_col,
        fdr_pool_col=args.fdr_pool_col,
        min_obs=args.min_obs,
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(
        json.dumps(
            {
                "status": "OK",
                "rows": int(len(out_df)),
                "output_csv": str(args.output_csv),
                "fdr_sig_count_q005": int((out_df["q_hamed_rao"] < 0.05).sum()) if not out_df.empty else 0,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
