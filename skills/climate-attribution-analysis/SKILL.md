---
name: climate-attribution-analysis
description: >-
  Small-sample multivariate attribution and drift-free extreme event resilience
  analysis for environmental time series: detrended correlation and first-order
  partial correlation with exact degrees-of-freedom accounting, independent-pool
  Benjamini-Hochberg FDR, sign-anchored PCA, leakage-free fold-internal LOOCV
  ridge regression with bootstrap 95% CIs, and per-slot Theil-Sen detrended
  Z-score anomaly and post-event recovery assessment. Use for climate-vegetation
  attribution, collinear driver decomposition, or extreme weather impact
  quantification (气候归因、去趋势偏相关、多重检验FDR、共线性岭回归、极端事件异常与恢复力).
  Not for gridded raster trend mapping (use geospatial-trend-stats) or weather
  API scraping.
license: MIT
compatibility: Requires Python >=3.10 with numpy, scipy, and pandas. Works fully offline.
metadata:
  author: gee-ts-contributors
  version: "1.0.0"
  category: statistical-attribution
---

# Climate Attribution & Drift-Free Resilience Analysis

Perform leakage-free multivariate driver attribution on collinear, trend-confounded annual series and quantify true extreme-event impacts after removing long-term secular drift.

## Workflow

### 1. Multivariate Driver Attribution (Partial Corr + PCA + LOOCV Ridge)

Run `scripts/climate_attribution.py` with a response table, a seasonal/windowed driver table, and optional target specifications:

```bash
python scripts/climate_attribution.py \
  --response-csv assets/sample_response.csv \
  --drivers-csv assets/sample_climate.csv \
  --targets-json assets/sample_targets.json \
  --n-boot 500 \
  --output-dir out_attr
```

Outputs three CSV files in `--output-dir`:
- `fdr_partial_attribution.csv`: raw Pearson/Spearman, detrended Pearson (`df = n - 3`), detrended first-order partial correlation (`df = n - 4`), and **per-`fdr_pool` BH-FDR** (`q_detrend`, `q_partial`).
- `pca_attribution.csv` & `pca_loadings.csv`: detrended SVD orthogonal PCA regression with optional deterministic sign anchoring (`--sign-anchors`).
- `ridge_attribution.csv`: **leakage-free LOOCV ridge regression** (linear detrending and z-standardization are fit strictly inside each training fold) with fold-internal re-detrended Bootstrap 95% CIs (`std_beta`, `rel_contrib_pct`, `ci_excludes_zero`).

### 2. Drift-Free Z-Score Anomalies & Extreme Event Recovery

Run `scripts/detrended_anomaly_resilience.py` to remove long-term trends per seasonal slot before scoring extreme events:

```bash
python scripts/detrended_anomaly_resilience.py \
  --series-csv path/to/series.csv \
  --date-col date \
  --value-col evi \
  --events-json assets/sample_events.json \
  --output-anomalies-csv anomalies.csv \
  --output-events-csv event_resilience.csv
```

- Fits per-seasonal-bin Theil-Sen baselines on high-coverage composites (`>= --min-coverage-frac`), preserving both `z_score` (drift-free) and `z_score_undetr` (reference).
- Aligns post-event search windows by `period_end > event_date` when period bounds are provided, then computes resistance (`min_z`, `drop_abs`, `drop_pct`) and resilience (`recovery_date`, `recovery_days`).

## Verification & References

- Run `--self-test` on either script for deterministic offline verification.
- See `references/methodology.md` for degrees-of-freedom rules, leakage-free LOOCV math, and drift-free Z-score details.
- Demo fixtures: `assets/sample_response.csv`, `assets/sample_climate.csv`, `assets/sample_targets.json`, `assets/sample_events.json`.

## Guardrails

- Never pool overlapping spatial aggregates (e.g. `all_veg` together with `forest` and `grass`) in the same `fdr_pool`; assign separate `fdr_pool` labels in `--targets-json`.
- Always report `loocv_R2` alongside `model_R2` to guard against small-sample overfitting.
