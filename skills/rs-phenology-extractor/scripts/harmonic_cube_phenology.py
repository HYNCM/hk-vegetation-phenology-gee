# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "scipy>=1.10", "pandas>=2.0"]
# ///
"""3D half-monthly raster cube cross-year adaptive harmonic phenology + sub-daily & analytic derivative solver."""

from __future__ import annotations

import argparse
import calendar
import json
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import pandas as pd


def _build_year_halfmonths(year: int) -> list[dict[str, object]]:
    wins: list[dict[str, object]] = []
    idx = 1
    for m in range(1, 13):
        last_day = calendar.monthrange(year, m)[1]
        m_str = f"{m:02d}"
        wins.append(
            {
                "slot": idx - 1,
                "month": m,
                "center": f"{year}-{m_str}-08",
            }
        )
        idx += 1
        c2_day = 16 + (last_day - 16) // 2
        wins.append(
            {
                "slot": idx - 1,
                "month": m,
                "center": f"{year}-{m_str}-{c2_day:02d}",
            }
        )
        idx += 1
    return wins


def fit_cross_year_harmonic_cube(
    hm_by_year: dict[int, np.ndarray],
    year: int,
    valid_mask: np.ndarray,
    batch_pixels: int = 20000,
) -> dict[str, np.ndarray]:
    """Vectorized cross-year 32-half-month adaptive 2nd/1st-order harmonic regression."""
    h, w = valid_mask.shape
    out_names = ["constant", "cos1", "sin1", "cos2", "sin2", "fit_R2", "fit_order", "n_win", "n_clear_obs"]
    coefs = {k: np.full((h, w), np.nan, dtype=np.float32) for k in out_names}

    win_meta = (
        _build_year_halfmonths(year - 1)[20:24]
        + _build_year_halfmonths(year)
        + _build_year_halfmonths(year + 1)[0:4]
    )
    prev_arr = hm_by_year.get(year - 1, np.full((24, h, w), np.nan, dtype=np.float32))[20:24]
    curr_arr = hm_by_year[year]
    next_arr = hm_by_year.get(year + 1, np.full((24, h, w), np.nan, dtype=np.float32))[0:4]
    stack_32 = np.concatenate([prev_arr, curr_arr, next_arr], axis=0)

    jan1_target = pd.Timestamp(f"{year}-01-01")
    rel_days = np.array([(pd.Timestamp(str(wm["center"])) - jan1_target).days for wm in win_meta], dtype=np.float64)
    omega = 2.0 * np.pi * (rel_days / 365.25)
    x2 = np.column_stack([np.ones_like(omega), np.cos(omega), np.sin(omega), np.cos(2.0 * omega), np.sin(2.0 * omega)])
    x1 = x2[:, :3]

    in_yr = np.zeros(32, dtype=bool)
    in_yr[4:28] = True
    months = np.array([int(wm["month"]) for wm in win_meta])
    is_s1 = (months <= 3) | (months >= 11)
    is_s2 = (months >= 4) & (months <= 7)
    is_s3 = (months >= 8) & (months <= 10)

    n_pix = int(np.sum(valid_mask))
    if n_pix == 0:
        return coefs

    y_all = stack_32[:, valid_mask].astype(np.float64)
    c0_v = np.full(n_pix, np.nan, dtype=np.float32)
    c1_v = np.full(n_pix, np.nan, dtype=np.float32)
    s1_v = np.full(n_pix, np.nan, dtype=np.float32)
    c2_v = np.full(n_pix, np.nan, dtype=np.float32)
    s2_v = np.full(n_pix, np.nan, dtype=np.float32)
    r2_v = np.full(n_pix, np.nan, dtype=np.float32)
    ord_v = np.full(n_pix, np.nan, dtype=np.float32)
    nw_v = np.full(n_pix, np.nan, dtype=np.float32)
    nc_v = np.full(n_pix, np.nan, dtype=np.float32)

    reg_eye2 = 1e-7 * np.eye(5, dtype=np.float64)
    reg_eye1 = 1e-7 * np.eye(3, dtype=np.float64)

    for start in range(0, n_pix, batch_pixels):
        end = min(start + batch_pixels, n_pix)
        yb = y_all[:, start:end]
        wb = np.isfinite(yb) & (yb > -900.0)
        wf = wb.astype(np.float64)
        y_clean = np.where(wb, yb, 0.0)

        n_win = np.sum(wf, axis=0)
        n_clr = np.sum(wf[in_yr, :], axis=0)
        n_seas = (
            (np.sum(wf[is_s1, :], axis=0) > 0).astype(int)
            + (np.sum(wf[is_s2, :], axis=0) > 0).astype(int)
            + (np.sum(wf[is_s3, :], axis=0) > 0).astype(int)
        )

        use2 = (n_win >= 10) & (n_seas >= 3)
        use1 = (~use2) & (n_win >= 6) & (n_seas >= 2)
        keep = use2 | use1
        if not np.any(keep):
            continue

        a2 = np.einsum("nk,ni,nj->kij", wf, x2, x2) + reg_eye2
        b2 = np.einsum("nk,nk,ni->ki", wf, y_clean, x2)
        beta2 = np.linalg.solve(a2, b2[..., None])[..., 0]

        a1 = np.einsum("nk,ni,nj->kij", wf, x1, x1) + reg_eye1
        b1 = np.einsum("nk,nk,ni->ki", wf, y_clean, x1)
        beta1 = np.linalg.solve(a1, b1[..., None])[..., 0]

        y_mean = np.sum(wf * y_clean, axis=0) / np.maximum(n_win, 1.0)
        ss_tot = np.sum(wf * (y_clean - y_mean[None, :]) ** 2, axis=0)
        ss_res2 = np.sum(wf * (y_clean - (x2 @ beta2.T)) ** 2, axis=0)
        ss_res1 = np.sum(wf * (y_clean - (x1 @ beta1.T)) ** 2, axis=0)
        r2_2 = np.clip(1.0 - ss_res2 / np.maximum(ss_tot, 1e-8), 0.0, 1.0)
        r2_1 = np.clip(1.0 - ss_res1 / np.maximum(ss_tot, 1e-8), 0.0, 1.0)

        sl = slice(start, end)
        c0_v[sl] = np.where(keep, np.where(use2, beta2[:, 0], beta1[:, 0]), np.nan).astype(np.float32)
        c1_v[sl] = np.where(keep, np.where(use2, beta2[:, 1], beta1[:, 1]), np.nan).astype(np.float32)
        s1_v[sl] = np.where(keep, np.where(use2, beta2[:, 2], beta1[:, 2]), np.nan).astype(np.float32)
        c2_v[sl] = np.where(keep, np.where(use2, beta2[:, 3], 0.0), np.nan).astype(np.float32)
        s2_v[sl] = np.where(keep, np.where(use2, beta2[:, 4], 0.0), np.nan).astype(np.float32)
        r2_v[sl] = np.where(keep, np.where(use2, r2_2, r2_1), np.nan).astype(np.float32)
        ord_v[sl] = np.where(use2, 2.0, np.where(use1, 1.0, np.nan)).astype(np.float32)
        nw_v[sl] = np.where(keep, n_win, np.nan).astype(np.float32)
        nc_v[sl] = np.where(keep, n_clr, np.nan).astype(np.float32)

    for key, vec in [
        ("constant", c0_v), ("cos1", c1_v), ("sin1", s1_v),
        ("cos2", c2_v), ("sin2", s2_v), ("fit_R2", r2_v),
        ("fit_order", ord_v), ("n_win", nw_v), ("n_clear_obs", nc_v),
    ]:
        coefs[key][valid_mask] = vec
    return coefs


def _parabolic_peak_offset(vals: np.ndarray, idx: int, maximize: bool = True) -> float:
    n = len(vals)
    if idx <= 0 or idx >= n - 1:
        return 0.0
    v_l, v_c, v_r = float(vals[idx - 1]), float(vals[idx]), float(vals[idx + 1])
    denom = v_l - 2.0 * v_c + v_r
    cond = (denom < -1e-11) if maximize else (denom > 1e-11)
    if not cond:
        return 0.0
    return float(np.clip(0.5 * (v_l - v_r) / denom, -0.5, 0.5))


def solve_phenology_subdaily(
    coef_dict: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    threshold: float = 0.20,
    min_r2: float = 0.25,
    min_win: int = 6,
    value_bounds: tuple[float, float] = (-0.2, 1.0),
) -> dict[str, np.ndarray]:
    """Solve 0.1-day SOS/POS/EOS/LOS and amplitude-decoupled analytic derivative inflection dates."""
    h, w = valid_mask.shape
    out_names = [
        "SOS_doy", "POS_doy", "EOS_doy", "LOS_days",
        "SOS_deriv_doy", "EOS_deriv_doy",
        "Index_max", "Index_amp", "fit_R2", "fit_order", "n_win",
    ]
    res_maps = {name: np.full((h, w), np.nan, dtype=np.float32) for name in out_names}

    c0 = coef_dict["constant"]
    c1 = coef_dict["cos1"]
    s1 = coef_dict["sin1"]
    c2 = coef_dict["cos2"]
    s2 = coef_dict["sin2"]
    r2_map = coef_dict["fit_R2"]
    ord_map = coef_dict["fit_order"]
    win_map = coef_dict["n_win"]

    keep = valid_mask & np.isfinite(c0) & (r2_map >= float(min_r2)) & (win_map >= float(min_win))
    if not np.any(keep):
        return res_maps

    beta = np.column_stack([c0[keep], c1[keep], s1[keep], c2[keep], s2[keep]]).astype(np.float64)
    n_pix = beta.shape[0]

    doys = np.arange(-45.0, 411.0, 1.0, dtype=np.float64)
    d_omega = 2.0 * np.pi / 365.25
    omega = d_omega * (doys - 1.0)
    design = np.column_stack([np.ones_like(omega), np.cos(omega), np.sin(omega), np.cos(2.0 * omega), np.sin(2.0 * omega)])
    d_design = np.column_stack(
        [
            np.zeros_like(omega),
            -d_omega * np.sin(omega),
            d_omega * np.cos(omega),
            -2.0 * d_omega * np.sin(2.0 * omega),
            2.0 * d_omega * np.cos(2.0 * omega),
        ]
    )

    curves = np.clip(beta @ design.T, float(value_bounds[0]), float(value_bounds[1]))
    d_curves = beta @ d_design.T

    core_idx = np.where((doys >= 20.0) & (doys <= 355.0))[0]
    pos_idx = core_idx[np.argmax(curves[:, core_idx], axis=1)]

    sos_arr = np.full(n_pix, np.nan, dtype=np.float32)
    pos_arr = np.full(n_pix, np.nan, dtype=np.float32)
    eos_arr = np.full(n_pix, np.nan, dtype=np.float32)
    los_arr = np.full(n_pix, np.nan, dtype=np.float32)
    sos_d_arr = np.full(n_pix, np.nan, dtype=np.float32)
    eos_d_arr = np.full(n_pix, np.nan, dtype=np.float32)
    max_arr = np.full(n_pix, np.nan, dtype=np.float32)
    amp_arr = np.full(n_pix, np.nan, dtype=np.float32)

    for i in range(n_pix):
        y = curves[i]
        dy = d_curves[i]
        p = int(pos_idx[i])

        delta_p = _parabolic_peak_offset(y, p, maximize=True)
        p_doy = float(doys[p] + delta_p)
        y_max = float(y[p] - 0.25 * (y[p - 1] - y[p + 1]) * delta_p) if (0 < p < len(doys) - 1) else float(y[p])

        min_l_idx = int(np.argmin(y[: p + 1]))
        y_min_l = float(y[min_l_idx])
        min_r_idx = p + int(np.argmin(y[p:]))
        y_min_r = float(y[min_r_idx])

        amp = y_max - 0.5 * (y_min_l + y_min_r)
        if amp < 0.025 or (y_max - y_min_l) < 0.02 or (y_max - y_min_r) < 0.02:
            continue

        thr_l = y_min_l + threshold * (y_max - y_min_l)
        thr_r = y_min_r + threshold * (y_max - y_min_r)

        cands_up = np.where(y[min_l_idx : p + 1] >= thr_l)[0]
        if len(cands_up) == 0:
            continue
        k_up = min_l_idx + int(cands_up[0])
        if k_up > min_l_idx and (y[k_up] - y[k_up - 1]) > 1e-9:
            frac = (thr_l - y[k_up - 1]) / (y[k_up] - y[k_up - 1])
            sos_doy = float(doys[k_up - 1] + np.clip(frac, 0.0, 1.0))
        else:
            sos_doy = float(doys[k_up])

        cands_dn = np.where(y[p : min_r_idx + 1] <= thr_r)[0]
        if len(cands_dn) == 0:
            continue
        k_dn = p + int(cands_dn[0])
        if k_dn > p and (y[k_dn - 1] - y[k_dn]) > 1e-9:
            frac = (y[k_dn - 1] - thr_r) / (y[k_dn - 1] - y[k_dn])
            eos_doy = float(doys[k_dn - 1] + np.clip(frac, 0.0, 1.0))
        else:
            eos_doy = float(doys[k_dn])

        los_d = eos_doy - sos_doy
        if los_d < 30.0 or los_d > 350.0:
            continue

        up_dy = dy[min_l_idx : p + 1]
        dn_dy = dy[p : min_r_idx + 1]
        k_sd = min_l_idx + int(np.argmax(up_dy))
        k_ed = p + int(np.argmin(dn_dy))
        sos_deriv = float(doys[k_sd] + _parabolic_peak_offset(dy, k_sd, maximize=True))
        eos_deriv = float(doys[k_ed] + _parabolic_peak_offset(dy, k_ed, maximize=False))

        sos_arr[i] = round(sos_doy, 2)
        pos_arr[i] = round(p_doy, 2)
        eos_arr[i] = round(eos_doy, 2)
        los_arr[i] = round(los_d, 2)
        sos_d_arr[i] = round(sos_deriv, 2)
        eos_d_arr[i] = round(eos_deriv, 2)
        max_arr[i] = round(y_max, 5)
        amp_arr[i] = round(amp, 5)

    res_maps["SOS_doy"][keep] = sos_arr
    res_maps["POS_doy"][keep] = pos_arr
    res_maps["EOS_doy"][keep] = eos_arr
    res_maps["LOS_days"][keep] = los_arr
    res_maps["SOS_deriv_doy"][keep] = sos_d_arr
    res_maps["EOS_deriv_doy"][keep] = eos_d_arr
    res_maps["Index_max"][keep] = max_arr
    res_maps["Index_amp"][keep] = amp_arr
    res_maps["fit_R2"][keep] = r2_map[keep]
    res_maps["fit_order"][keep] = ord_map[keep]
    res_maps["n_win"][keep] = win_map[keep]
    return res_maps


def summarize_pheno_maps(
    pheno_maps: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    year: int,
    zones_map: Optional[np.ndarray] = None,
    zone_labels: Optional[dict[str, str]] = None,
    min_retention_pct: float = 75.0,
    min_order2_pct: float = 50.0,
) -> list[dict]:
    """Summarize pixelwise phenology maps by zone with dual-gate completeness QC."""
    total_valid = int(np.sum(valid_mask))
    valid_sos = np.isfinite(pheno_maps["SOS_doy"]) & valid_mask
    metrics = [
        "SOS_doy", "POS_doy", "EOS_doy", "LOS_days",
        "SOS_deriv_doy", "EOS_deriv_doy", "Index_max", "Index_amp", "fit_R2", "n_win",
    ]

    groups: list[tuple[str, str, np.ndarray, int]] = [("all_valid", "All Valid Pixels", valid_sos, total_valid)]
    if zones_map is not None:
        z_int = np.rint(zones_map).astype(int)
        for z_id in sorted(np.unique(z_int[valid_mask]).tolist()):
            if z_id <= 0:
                continue
            z_total = int(np.sum(valid_mask & (z_int == z_id)))
            z_lbl = (zone_labels or {}).get(str(z_id), f"zone_{z_id}")
            groups.append((f"zone_{z_id}", z_lbl, valid_sos & (z_int == z_id), z_total))

    rows: list[dict] = []
    for z_code, z_lbl, gmask, z_total in groups:
        cnt = int(np.sum(gmask))
        if cnt == 0:
            continue
        ret_pct = round(cnt / z_total * 100.0, 2) if z_total > 0 else 0.0
        ord_vals = pheno_maps["fit_order"][gmask]
        ord2_pct = round(float(np.mean(ord_vals >= 1.5) * 100.0), 1) if len(ord_vals) > 0 else 0.0
        is_complete = bool((ret_pct >= float(min_retention_pct)) and (ord2_pct >= float(min_order2_pct)))

        row = {
            "year": int(year),
            "zone_code": z_code,
            "zone_label": z_lbl,
            "valid_pixels": cnt,
            "total_zone_pixels": z_total,
            "qc_retention_pct": ret_pct,
            "order2_fit_pct": ord2_pct,
            "is_complete_year": is_complete,
        }
        for m in metrics:
            vals = pheno_maps[m][gmask]
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                row[f"{m}_median"] = np.nan
                row[f"{m}_mean"] = np.nan
                row[f"{m}_p25"] = np.nan
                row[f"{m}_p75"] = np.nan
            else:
                row[f"{m}_median"] = round(float(np.median(vals)), 4)
                row[f"{m}_mean"] = round(float(np.mean(vals)), 4)
                row[f"{m}_p25"] = round(float(np.percentile(vals, 25)), 4)
                row[f"{m}_p75"] = round(float(np.percentile(vals, 75)), 4)
        rows.append(row)
    return rows


def _load_halfmonth_archive(
    npz_path: Path,
    years_arg: Optional[str],
    mask_key: Optional[str],
    zones_key: Optional[str],
) -> tuple[dict[int, np.ndarray], list[int], np.ndarray, Optional[np.ndarray]]:
    with np.load(npz_path) as zf:
        hm_keys = sorted([k for k in zf.files if k.startswith("hm_")])
        if hm_keys:
            hm_by_year = {int(k.split("_")[1]): zf[k].astype(np.float32) for k in hm_keys}
            avail_years = sorted(hm_by_year.keys())
        elif "cube" in zf.files and "dates" in zf.files:
            cube = zf["cube"].astype(np.float32)
            dates = pd.to_datetime(zf["dates"])
            _, h, w = cube.shape
            hm_by_year = {}
            for yr in sorted(dates.year.unique().tolist()):
                arr = np.full((24, h, w), np.nan, dtype=np.float32)
                for slot in range(24):
                    mo = slot // 2 + 1
                    is_second = (slot % 2) == 1
                    sel = (dates.year == yr) & (dates.month == mo) & ((dates.day >= 16) if is_second else (dates.day < 16))
                    if np.any(sel):
                        with np.errstate(all="ignore"):
                            arr[slot] = np.nanmedian(cube[sel], axis=0)
                hm_by_year[int(yr)] = arr
            avail_years = sorted(hm_by_year.keys())
        else:
            raise ValueError("Input .npz must contain either hm_<year> arrays or (cube, dates) arrays.")

        if years_arg:
            if ":" in years_arg:
                y0, y1 = [int(x.strip()) for x in years_arg.split(":")]
                target_years = [y for y in range(y0, y1 + 1) if y in hm_by_year]
            else:
                target_years = [int(x.strip()) for x in years_arg.split(",") if int(x.strip()) in hm_by_year]
        else:
            target_years = avail_years

        sample_arr = next(iter(hm_by_year.values()))
        _, h, w = sample_arr.shape
        valid_mask = zf[mask_key] > 0.5 if mask_key and mask_key in zf.files else np.ones((h, w), dtype=bool)
        zones_map = zf[zones_key] if zones_key and zones_key in zf.files else None
    return hm_by_year, target_years, valid_mask, zones_map


def run_self_test() -> int:
    """Offline deterministic self-test on 3-year (24, 16, 16) cubes with a degraded sparse year."""
    rng = np.random.default_rng(99)
    h, w = 16, 16
    valid_mask = np.ones((h, w), dtype=bool)
    hm_by_year: dict[int, np.ndarray] = {}

    for yr in (2020, 2021, 2022, 2023):
        wins = _build_year_halfmonths(yr)
        jan1 = pd.Timestamp(f"{yr}-01-01")
        doys = np.array([(pd.Timestamp(str(wm["center"])) - jan1).days + 1 for wm in wins], dtype=float)
        # Smooth seasonal harmonic wave peaking around DOY 200
        wave = 0.45 + 0.18 * np.cos(2.0 * np.pi * (doys - 200.0) / 365.25)
        arr = np.broadcast_to(wave[:, None, None], (24, h, w)).copy() + rng.normal(0.0, 0.008, size=(24, h, w))
        if yr == 2022:
            # Simulate severe sensor outage (only 5 windows remain across 2 seasons -> fails dual gate)
            keep_slots = [1, 2, 10, 11, 20]
            mask_drop = np.ones(24, dtype=bool)
            mask_drop[keep_slots] = False
            arr[mask_drop] = np.nan
        hm_by_year[yr] = arr.astype(np.float32)

    rows = []
    for yr in (2021, 2022):
        coefs = fit_cross_year_harmonic_cube(hm_by_year, yr, valid_mask)
        pmaps = solve_phenology_subdaily(coefs, valid_mask)
        rows.extend(summarize_pheno_maps(pmaps, valid_mask, yr))

    df = pd.DataFrame(rows)
    r21 = df.loc[df["year"] == 2021].iloc[0]
    r22 = df.loc[df["year"] == 2022].iloc[0]
    assert bool(r21["is_complete_year"]) is True, "2021 should pass dual-gate QC"
    assert bool(r22["is_complete_year"]) is False, "2022 sparse year should fail dual-gate QC"
    assert abs(float(r21["POS_doy_median"]) - 200.0) < 5.0, f"Expected POS ~200, got {r21['POS_doy_median']}"
    assert np.isfinite(r21["SOS_deriv_doy_median"]) and np.isfinite(r21["EOS_deriv_doy_median"])

    print(
        json.dumps(
            {
                "status": "PASS",
                "yr2021_POS": float(r21["POS_doy_median"]),
                "yr2021_SOS_deriv": float(r21["SOS_deriv_doy_median"]),
                "yr2021_complete": bool(r21["is_complete_year"]),
                "yr2022_complete": bool(r22["is_complete_year"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3D half-monthly raster cube adaptive harmonic phenology CLI.")
    parser.add_argument("--input", type=Path, help="Input .npz archive (hm_<year> or cube+dates).")
    parser.add_argument("--years", type=str, default=None, help="Target years e.g. 2000:2025 or 2020,2021.")
    parser.add_argument("--mask-key", type=str, default=None, help="Optional boolean/0-1 mask array key in .npz.")
    parser.add_argument("--zones-key", type=str, default=None, help="Optional integer zone map key in .npz.")
    parser.add_argument("--zone-labels", type=str, default=None, help='Optional JSON map e.g. \'{"1":"forest"}\'.')
    parser.add_argument("--threshold", type=float, default=0.20, help="Dynamic threshold (default: 0.20).")
    parser.add_argument("--min-r2", type=float, default=0.25, help="Minimum harmonic fit R^2 (default: 0.25).")
    parser.add_argument("--min-win", type=int, default=6, help="Minimum valid half-monthly windows (default: 6).")
    parser.add_argument("--value-bounds", type=str, default="-0.2,1.0", help="Physical clip bounds lo,hi.")
    parser.add_argument("--min-retention-pct", type=float, default=75.0, help="Completeness QC retention gate (%).")
    parser.add_argument("--min-order2-pct", type=float, default=50.0, help="Completeness QC 2nd-order fit gate (%).")
    parser.add_argument("--batch-pixels", type=int, default=20000, help="Pixel batch size (default: 20000).")
    parser.add_argument("--output-csv", type=Path, help="Output annual zonal summary CSV path.")
    parser.add_argument("--output-cube-npz", type=Path, default=None, help="Optional output phenology cube .npz path.")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if not args.input or not args.output_csv:
        print("Error: --input and --output-csv are required unless --self-test is set.", file=sys.stderr)
        return 2

    hm_by_year, target_years, valid_mask, zones_map = _load_halfmonth_archive(
        args.input, args.years, args.mask_key, args.zones_key
    )
    zone_labels = json.loads(args.zone_labels) if args.zone_labels else None
    lo, hi = [float(x.strip()) for x in args.value_bounds.split(",")]
    h, w = valid_mask.shape
    t_len = len(target_years)

    cube_metrics = ["SOS_doy", "POS_doy", "EOS_doy", "SOS_deriv_doy", "EOS_deriv_doy", "LOS_days", "Index_max", "Index_amp", "fit_R2"]
    cubes = {m: np.full((t_len, h, w), np.nan, dtype=np.float32) for m in cube_metrics}
    rows: list[dict] = []

    for t_i, yr in enumerate(target_years):
        coefs = fit_cross_year_harmonic_cube(hm_by_year, yr, valid_mask, batch_pixels=args.batch_pixels)
        pmaps = solve_phenology_subdaily(
            coefs, valid_mask, threshold=args.threshold, min_r2=args.min_r2, min_win=args.min_win, value_bounds=(lo, hi)
        )
        for m in cube_metrics:
            cubes[m][t_i] = pmaps[m]
        rows.extend(
            summarize_pheno_maps(
                pmaps, valid_mask, yr, zones_map=zones_map, zone_labels=zone_labels,
                min_retention_pct=args.min_retention_pct, min_order2_pct=args.min_order2_pct,
            )
        )

    out_df = pd.DataFrame(rows).sort_values(["zone_code", "year"]).reset_index(drop=True) if rows else pd.DataFrame()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    if args.output_cube_npz:
        args.output_cube_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output_cube_npz, years=np.array(target_years, dtype=np.int32), **cubes)

    print(
        json.dumps(
            {
                "status": "OK",
                "years": len(target_years),
                "summary_rows": int(len(out_df)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
