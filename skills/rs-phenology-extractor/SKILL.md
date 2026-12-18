---
name: rs-phenology-extractor
description: >-
  Vegetation phenology extraction for 1D time series and 3D (T, H, W) raster
  cubes in cloudy or evergreen/subtropical ecosystems: iterative Savitzky-Golay
  upper-envelope filtering, cross-year 6-parameter Double Logistic with Zhang
  curvature turning points, adaptive 2nd/1st-order harmonic regression, sub-daily
  parabolic interpolation, amplitude-decoupled analytic derivative phenology
  (SOS_deriv_doy / EOS_deriv_doy), same-definition multi-algorithm ensemble
  uncertainty, and dual-gate completeness QC. Use when extracting SOS/POS/EOS/LOS
  from NDVI/EVI/kNDVI/NDRE/CIre (遥感物候提取、返青期SOS、枯黄期EOS、双逻辑斯蒂拟合、谐波滤波、解析导数拐点、多算法不确定性).
  Not for GEE imagery downloading or cross-sensor radiometric calibration.
license: MIT
compatibility: Requires Python >=3.10 with numpy, scipy, and pandas. Works fully offline.
metadata:
  author: gee-ts-contributors
  version: "1.0.0"
  category: remote-sensing-phenology
---

# Remote-Sensing Phenology Extractor

Extract annual vegetation phenology metrics (`SOS`, `POS`, `EOS`, `LOS`, integrals, Zhang turning points, and amplitude-decoupled derivative inflection dates) from noisy 1D index series or 3D half-monthly raster cubes.

## Workflow

### 1. 1D Multi-Algorithm Ensemble Phenology

Run `scripts/ensemble_series_phenology.py` on composite vegetation index CSVs:

```bash
python scripts/ensemble_series_phenology.py \
  --input assets/sample_evi_16d.csv \
  --date-col date \
  --value-col evi \
  --group-col veg_type \
  --output-summary-csv phenology_summary.csv \
  --output-detail-csv phenology_detail.csv
```

- Reconstructs daily series via iterative Savitzky-Golay upper-envelope (suppressing residual cloud dips) and 2nd-order harmonic regression.
- Fits cross-year 6-parameter Double Logistic (`[1 - pad, year_len + pad]`) so winter `Dormancy_doy` can naturally cross Dec 31 without boundary clipping, and extracts Zhang et al. (2003) curvature-change-rate turning points (`Greenup_doy`, `Maturity_doy`, `Senescence_doy`, `Dormancy_doy`).
- Aggregates `SOS_mean ± SOS_std` and `EOS_mean ± EOS_std` strictly across the three same-definition 20% threshold methods (`savgol_20`, `harmonic_20`, `double_logistic_20`), reporting 50% midpoints separately.

### 2. 3D Cube Adaptive Harmonic & Sub-Daily Derivative Phenology

Run `scripts/harmonic_cube_phenology.py` on `.npz` archives containing `hm_<year>` `(24, H, W)` half-monthly grids (or a `(T, H, W)` `cube` + `dates` array):

```bash
python scripts/harmonic_cube_phenology.py \
  --input path/to/halfmonth_archive.npz \
  --years 2000:2025 \
  --mask-key valid_mask \
  --zones-key zone_ids \
  --output-csv annual_cube_phenology.csv \
  --output-cube-npz phenology_cube.npz
```

- Fits vectorized cross-year 32-half-month adaptive 2nd/1st-order harmonic regression (`use2` when `n_win >= 10` and `n_seas >= 3`; graceful fallback to `use1` when `n_win >= 6` and `n_seas >= 2`).
- Solves 0.1-day sub-daily threshold dates, 3-point parabolic `POS_doy`, and **amplitude-decoupled analytic first-derivative inflection dates** (`SOS_deriv_doy`, `EOS_deriv_doy`).
- Enforces dual-gate completeness QC (`qc_retention_pct >= 75%` and `order2_fit_pct >= 50%`) to automatically flag degraded sensor years.

## Verification & References

- Run `--self-test` on either script for offline deterministic verification.
- See `references/methodology.md` for Double Logistic parameterization, curvature-rate formulas, and harmonic analytic derivatives.
- Demo fixture: `assets/sample_evi_16d.csv`.

## Guardrails

- Never mix 50% threshold midpoints into 20% threshold ensemble standard deviations.
- Always check `is_complete_year` before computing multi-year phenology trends.
