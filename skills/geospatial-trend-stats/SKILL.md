---
name: geospatial-trend-stats
description: >-
  Non-parametric trend analysis for environmental time series and 3D (T, H, W)
  raster cubes: vectorized Theil-Sen slope, Mann-Kendall test, Hamed & Rao (1998)
  autocorrelation-corrected MK with effective sample size (ESS), global spatial
  Benjamini-Hochberg FDR, and coarse-block aggregation robustness checks.
  Use when analyzing raster trend cubes, checking serial autocorrelation in
  time series, or controlling spatial multiple-testing false positives
  (空间趋势检验、Sen斜率、MK检验、自相关修正、FDR多重检验、粗尺度块聚合稳健性).
  Not for multivariate climate regression attribution (use
  climate-attribution-analysis) or optical satellite compositing.
license: MIT
compatibility: Requires Python >=3.10 with numpy, scipy, and pandas. Works fully offline.
metadata:
  author: gee-ts-contributors
  version: "1.0.0"
  category: geospatial-statistics
---

# Geospatial Trend Statistics

Execute statistically rigorous, reviewer-proof trend tests on 1D time series and 3D `(T, H, W)` raster cubes without any external cloud or GIS platform dependencies.

## Workflow

### 1. 1D Time-Series Trend with Autocorrelation Correction

Run `scripts/series_hamed_rao.py` when testing trends on regional averages, station records, or annual indices where lag-1+ serial autocorrelation may inflate standard Mann-Kendall significance:

```bash
python scripts/series_hamed_rao.py \
  --input path/to/series.csv \
  --time-col year \
  --value-cols metric_a,metric_b \
  --group-col group \
  --output-csv trend_summary.csv
```

- Computes Theil-Sen slope & intercept, Kendall's tau, standard MK `p_std_mk`, Hamed-Rao (1998) modified `p_hamed_rao`, variance inflation `ess_factor` ($n/n^*$), lag-1 detrended residual autocorrelation `lag1_resid_r`, and BH-FDR `q_std_mk` / `q_hamed_rao`.
- Optional `--fdr-pool-col` applies Benjamini-Hochberg FDR separately within independent hypothesis pools so overlapping aggregates do not dilute or inflate q-values.

### 2. 3D Raster Cube Trend, Spatial BH-FDR & Block Robustness

Run `scripts/cube_sen_mk_fdr.py` on `(T, H, W)` `.npz` or `.npy` cubes:

```bash
python scripts/cube_sen_mk_fdr.py \
  --input path/to/cube.npz \
  --cube-key cube \
  --time-key years \
  --mask-key valid_mask \
  --zones-key zone_ids \
  --output-npz trend_maps.npz \
  --output-summary-csv zonal_trends.csv \
  --output-robustness-csv spatial_robustness.csv
```

- Computes batched vectorized Theil-Sen slopes and continuity-corrected MK p-values across all pixels meeting `--min-valid-steps`.
- Applies global spatial Benjamini-Hochberg FDR (`q < 0.05`) across all valid pixels.
- Runs two robustness diagnostics: (a) random pixel subsample Hamed-Rao MK sensitivity (`--hr-sample-size`), and (b) `block_size x block_size` spatial block median aggregation followed by Hamed-Rao MK + BH-FDR (`--block-size`).

## Verification & References

- Run `--self-test` on either script for offline deterministic verification.
- See `references/methodology.md` for exact equations, continuity correction, and Hamed-Rao ESS details.
- Demo fixture: `assets/sample_series.csv`.

## Guardrails

- Never overwrite user input files; always write outputs to explicit `--output-*` paths.
- Report both standard MK and Hamed-Rao corrected p-values when `ess_factor > 1.0`.
- Report spatial FDR-adjusted percentages (`pct_fdr_sig_pos_q005`, `pct_fdr_sig_neg_q005`) alongside nominal `p < 0.05` percentages.
