# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "scipy>=1.10", "pandas>=2.0"]
# ///
"""Vectorized 3D (T, H, W) raster cube Theil-Sen + MK, global spatial BH-FDR, and block robustness checks."""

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


def hamed_rao_modified_mk(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float]:
    """Hamed & Rao (1998) autocorrelation-corrected MK test. Returns (slope, tau, p_std, p_hr, ess_factor)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    n = len(ya)
    if n < 4 or np.ptp(xa) < 1e-12:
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


def compute_pixelwise_sen_mk_cube(
    times: np.ndarray,
    cube: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    min_valid_steps: int = 10,
    batch_pixels: int = 12000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pixelwise Theil-Sen slope, MK p-value, global BH-FDR q-value, and temporal mean."""
    yrs = np.asarray(times, dtype=np.float64)
    t_len, h, w = cube.shape
    slope_map = np.full((h, w), np.nan, dtype=np.float32)
    pval_map = np.full((h, w), np.nan, dtype=np.float32)
    qval_map = np.full((h, w), np.nan, dtype=np.float32)

    with np.errstate(all="ignore"):
        mean_map = np.nanmean(cube, axis=0).astype(np.float32)

    valid_cnt = np.sum(np.isfinite(cube), axis=0)
    active = valid_cnt >= int(min_valid_steps)
    if valid_mask is not None:
        active &= valid_mask.astype(bool)

    if not np.any(active):
        return slope_map, pval_map, qval_map, mean_map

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
        with np.errstate(all="ignore"):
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
    ok_fdr = active & np.isfinite(pval_map) & np.isfinite(slope_map)
    if np.any(ok_fdr):
        qval_map[ok_fdr] = benjamini_hochberg_fdr(pval_map[ok_fdr]).astype(np.float32)

    return slope_map, pval_map, qval_map, mean_map


def summarize_zones(
    slope_map: np.ndarray,
    pval_map: np.ndarray,
    qval_map: np.ndarray,
    mean_map: np.ndarray,
    valid_mask: np.ndarray,
    zones_map: Optional[np.ndarray] = None,
    zone_labels: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """Summarize spatial trend statistics across all valid pixels and optional integer zones."""
    zone_specs: list[tuple[str, str, np.ndarray]] = [("all_valid", "All Valid Pixels", valid_mask)]
    if zones_map is not None:
        z_int = np.rint(zones_map).astype(np.int64)
        for z_id in sorted(np.unique(z_int[valid_mask]).tolist()):
            if z_id <= 0:
                continue
            lbl = (zone_labels or {}).get(str(z_id), f"zone_{z_id}")
            zone_specs.append((f"zone_{z_id}", lbl, valid_mask & (z_int == z_id)))

    rows: list[dict] = []
    for z_code, z_lbl, z_mask in zone_specs:
        ok = z_mask & np.isfinite(slope_map) & np.isfinite(pval_map)
        n_px = int(np.sum(ok))
        if n_px == 0:
            continue
        sv = slope_map[ok]
        pv = pval_map[ok]
        qv = qval_map[ok]
        mv = mean_map[ok]
        rows.append(
            {
                "zone_code": z_code,
                "zone_label": z_lbl,
                "n_valid_pixels": n_px,
                "mean_median": round(float(np.nanmedian(mv)), 5),
                "sen_slope_median": round(float(np.median(sv)), 6),
                "sen_slope_p25": round(float(np.percentile(sv, 25)), 6),
                "sen_slope_p75": round(float(np.percentile(sv, 75)), 6),
                "pct_positive_trend": round(float(np.mean(sv > 0) * 100.0), 2),
                "pct_sig_pos_p005": round(float(np.mean((sv > 0) & (pv < 0.05)) * 100.0), 2),
                "pct_sig_neg_p005": round(float(np.mean((sv < 0) & (pv < 0.05)) * 100.0), 2),
                "pct_fdr_sig_pos_q005": round(float(np.mean((sv > 0) & (qv < 0.05)) * 100.0), 2),
                "pct_fdr_sig_neg_q005": round(float(np.mean((sv < 0) & (qv < 0.05)) * 100.0), 2),
            }
        )
    return pd.DataFrame(rows)


def _eval_unit_list(yrs: np.ndarray, series_list: list[np.ndarray], check_type: str) -> dict:
    r1_list, ess_list, sl_list, ps_list, phr_list = [], [], [], [], []
    for y in series_list:
        m = np.isfinite(y)
        if np.sum(m) < 4:
            continue
        sl, _, ps, phr, ess = hamed_rao_modified_mk(yrs[m], y[m])
        res = y[m] - sl * yrs[m]
        r1 = (
            float(np.corrcoef(res[:-1], res[1:])[0, 1])
            if len(res) >= 4 and np.std(res[:-1]) > 1e-12 and np.std(res[1:]) > 1e-12
            else np.nan
        )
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
    return {
        "check_type": check_type,
        "n_units": int(len(sl_a)),
        "median_sen_slope": round(float(np.nanmedian(sl_a)), 6) if len(sl_a) else np.nan,
        "median_detrend_lag1_r": round(float(np.nanmedian(r1_list)), 4) if len(r1_list) else np.nan,
        "pct_ess_gt_1": round(float(np.mean(ess_a > 1.0) * 100.0), 2) if len(ess_a) else np.nan,
        "pct_std_mk_pos_p005": round(float(np.mean((sl_a > 0) & (ps_a < 0.05)) * 100.0), 2) if len(sl_a) else np.nan,
        "pct_std_mk_neg_p005": round(float(np.mean((sl_a < 0) & (ps_a < 0.05)) * 100.0), 2) if len(sl_a) else np.nan,
        "pct_hr_mk_pos_p005": round(float(np.mean((sl_a > 0) & (phr_a < 0.05)) * 100.0), 2) if len(sl_a) else np.nan,
        "pct_hr_mk_neg_p005": round(float(np.mean((sl_a < 0) & (phr_a < 0.05)) * 100.0), 2) if len(sl_a) else np.nan,
        "pct_hr_fdr_pos_q005": round(float(np.mean((sl_a > 0) & (q_hr < 0.05)) * 100.0), 2) if len(sl_a) else np.nan,
        "pct_hr_fdr_neg_q005": round(float(np.mean((sl_a < 0) & (q_hr < 0.05)) * 100.0), 2) if len(sl_a) else np.nan,
    }


def compute_spatial_robustness_checks(
    times: np.ndarray,
    cube: np.ndarray,
    valid_mask: np.ndarray,
    min_valid_steps: int = 10,
    hr_sample_size: int = 5000,
    block_size: int = 16,
    block_min_coverage: float = 0.25,
    seed: int = 42,
) -> pd.DataFrame:
    """Run pixel-subsample Hamed-Rao MK check and coarse-block median aggregation robustness check."""
    yrs = np.asarray(times, dtype=np.float64)
    t_len, h, w = cube.shape
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    if hr_sample_size > 0:
        ok_px = valid_mask & (np.sum(np.isfinite(cube), axis=0) >= min_valid_steps)
        yy, xx = np.where(ok_px)
        if len(yy) > 0:
            idx = rng.choice(len(yy), size=min(hr_sample_size, len(yy)), replace=False)
            px_series = [cube[:, yy[k], xx[k]].astype(float) for k in idx]
            rows.append(_eval_unit_list(yrs, px_series, f"pixel_hr_sample (n<={hr_sample_size})"))

    if block_size > 1 and h >= block_size and w >= block_size:
        h_cut = (h // block_size) * block_size
        w_cut = (w // block_size) * block_size
        nb_h = h_cut // block_size
        nb_w = w_cut // block_size
        blk_cov = valid_mask[:h_cut, :w_cut].reshape(nb_h, block_size, nb_w, block_size).mean(axis=(1, 3))
        blk_ok = blk_cov >= float(block_min_coverage)
        sub_c = cube[:, :h_cut, :w_cut].reshape(t_len, nb_h, block_size, nb_w, block_size)
        with np.errstate(all="ignore"):
            blk_ts = np.nanmedian(sub_c, axis=(2, 4))
        blk_series = []
        for r in range(nb_h):
            for c in range(nb_w):
                if not blk_ok[r, c]:
                    continue
                y = blk_ts[:, r, c].astype(float)
                if np.sum(np.isfinite(y)) >= min_valid_steps:
                    blk_series.append(y)
        if blk_series:
            rows.append(_eval_unit_list(yrs, blk_series, f"block_{block_size}x{block_size}_hr_fdr"))

    return pd.DataFrame(rows)


def run_self_test() -> int:
    """Offline deterministic self-test on synthetic (24, 32, 32) cube with NaNs and 2 zones."""
    rng = np.random.default_rng(42)
    times = np.arange(2000, 2024, dtype=float)
    t_len, h, w = len(times), 32, 32

    zones = np.ones((h, w), dtype=np.int32)
    zones[:, w // 2 :] = 2
    valid_mask = np.ones((h, w), dtype=bool)
    valid_mask[0:2, 0:2] = False

    # Zone 1: positive slope +0.02/yr; Zone 2: flat slope 0.0/yr
    cube = np.zeros((t_len, h, w), dtype=np.float32)
    for ti, yr in enumerate(times):
        noise = rng.normal(0.0, 0.03, size=(h, w))
        cube[ti] = np.where(zones == 1, 0.4 + 0.02 * (yr - 2000.0), 0.5) + noise

    # Inject 5% missing values
    miss = rng.random(cube.shape) < 0.05
    cube[miss] = np.nan

    slope_map, pval_map, qval_map, mean_map = compute_pixelwise_sen_mk_cube(
        times=times, cube=cube, valid_mask=valid_mask, min_valid_steps=15, batch_pixels=256
    )
    summary_df = summarize_zones(
        slope_map, pval_map, qval_map, mean_map, valid_mask, zones_map=zones, zone_labels={"1": "trend_zone", "2": "flat_zone"}
    )
    rob_df = compute_spatial_robustness_checks(
        times=times, cube=cube, valid_mask=valid_mask, min_valid_steps=15, hr_sample_size=200, block_size=8, seed=42
    )

    z1_slope = float(summary_df.loc[summary_df["zone_code"] == "zone_1", "sen_slope_median"].iloc[0])
    z2_slope = float(summary_df.loc[summary_df["zone_code"] == "zone_2", "sen_slope_median"].iloc[0])
    assert abs(z1_slope - 0.02) < 0.005, f"Expected zone_1 slope ~0.02, got {z1_slope}"
    assert abs(z2_slope) < 0.005, f"Expected zone_2 slope ~0.0, got {z2_slope}"
    ok = valid_mask & np.isfinite(pval_map)
    assert np.all(qval_map[ok] >= pval_map[ok] - 1e-6), "FDR q-values must be >= raw p-values"
    assert len(rob_df) == 2, f"Expected 2 robustness check rows, got {len(rob_df)}"

    print(
        json.dumps(
            {
                "status": "PASS",
                "zone_1_slope_median": z1_slope,
                "zone_2_slope_median": z2_slope,
                "robustness_rows": int(len(rob_df)),
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vectorized 3D raster cube Sen/MK, spatial BH-FDR, and block robustness CLI.")
    parser.add_argument("--input", type=Path, help="Input .npz or .npy file containing (T, H, W) cube.")
    parser.add_argument("--cube-key", type=str, default="cube", help="Array key for cube in .npz (default: cube).")
    parser.add_argument("--time-key", type=str, default="years", help="Array key for 1D time vector in .npz (default: years).")
    parser.add_argument("--times", type=str, default=None, help="Comma-separated time vector fallback for .npy.")
    parser.add_argument("--mask-key", type=str, default=None, help="Optional boolean/0-1 2D valid mask key in .npz.")
    parser.add_argument("--zones-key", type=str, default=None, help="Optional integer 2D zone map key in .npz.")
    parser.add_argument("--zone-labels", type=str, default=None, help='Optional JSON map, e.g. \'{"1": "forest"}\'.')
    parser.add_argument("--min-valid-steps", type=int, default=10, help="Minimum valid time steps per pixel (default: 10).")
    parser.add_argument("--batch-pixels", type=int, default=12000, help="Pixel batch size (default: 12000).")
    parser.add_argument("--block-size", type=int, default=16, help="Spatial block size for coarse aggregation (0 to skip).")
    parser.add_argument("--block-min-coverage", type=float, default=0.25, help="Min valid pixel fraction per block.")
    parser.add_argument("--hr-sample-size", type=int, default=5000, help="Random pixel sample size for Hamed-Rao check (0 to skip).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--output-npz", type=Path, default=None, help="Optional output .npz for 2D trend maps.")
    parser.add_argument("--output-summary-csv", type=Path, default=None, help="Optional output zonal summary CSV.")
    parser.add_argument("--output-robustness-csv", type=Path, default=None, help="Optional output robustness check CSV.")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if not args.input:
        print("Error: --input is required unless --self-test is set.", file=sys.stderr)
        return 2

    if args.input.suffix.lower() == ".npy":
        cube = np.load(args.input)
        if not args.times:
            times = np.arange(cube.shape[0], dtype=float)
        else:
            times = np.array([float(x.strip()) for x in args.times.split(",")], dtype=float)
        valid_mask = np.sum(np.isfinite(cube), axis=0) >= args.min_valid_steps
        zones_map = None
    else:
        with np.load(args.input) as zf:
            cube = zf[args.cube_key]
            if args.time_key in zf.files:
                times = zf[args.time_key].astype(float)
            elif args.times:
                times = np.array([float(x.strip()) for x in args.times.split(",")], dtype=float)
            else:
                times = np.arange(cube.shape[0], dtype=float)
            valid_mask = (
                zf[args.mask_key] > 0.5
                if args.mask_key and args.mask_key in zf.files
                else (np.sum(np.isfinite(cube), axis=0) >= args.min_valid_steps)
            )
            zones_map = zf[args.zones_key] if args.zones_key and args.zones_key in zf.files else None

    zone_labels = json.loads(args.zone_labels) if args.zone_labels else None

    slope_map, pval_map, qval_map, mean_map = compute_pixelwise_sen_mk_cube(
        times=times,
        cube=cube,
        valid_mask=valid_mask,
        min_valid_steps=args.min_valid_steps,
        batch_pixels=args.batch_pixels,
    )
    summary_df = summarize_zones(
        slope_map=slope_map,
        pval_map=pval_map,
        qval_map=qval_map,
        mean_map=mean_map,
        valid_mask=valid_mask,
        zones_map=zones_map,
        zone_labels=zone_labels,
    )
    rob_df = compute_spatial_robustness_checks(
        times=times,
        cube=cube,
        valid_mask=valid_mask,
        min_valid_steps=args.min_valid_steps,
        hr_sample_size=args.hr_sample_size,
        block_size=args.block_size,
        block_min_coverage=args.block_min_coverage,
        seed=args.seed,
    )

    if args.output_npz:
        args.output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output_npz,
            sen_slope=slope_map,
            mk_p_value=pval_map,
            fdr_q_value=qval_map,
            temporal_mean=mean_map,
        )
    if args.output_summary_csv:
        args.output_summary_csv.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(args.output_summary_csv, index=False, encoding="utf-8-sig")
    if args.output_robustness_csv:
        args.output_robustness_csv.parent.mkdir(parents=True, exist_ok=True)
        rob_df.to_csv(args.output_robustness_csv, index=False, encoding="utf-8-sig")

    print(
        json.dumps(
            {
                "status": "OK",
                "cube_shape": list(cube.shape),
                "summary_rows": int(len(summary_df)),
                "robustness_rows": int(len(rob_df)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
