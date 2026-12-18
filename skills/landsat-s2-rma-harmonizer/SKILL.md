---
name: landsat-s2-rma-harmonizer
description: >-
  Cross-generation optical satellite harmonization and topographic correction
  for Landsat 5 TM / 7 ETM+ / 8-9 OLI (Collection 2) and Sentinel-2 (Sen2Cor
  B8A + Cloud Score+): Reduced Major Axis (RMA) quantile cascade calibration,
  Leave-One-Year-Out CV (LOYO-CV), pixelwise scale-invariance & P05/P95 tail
  checks, equal-density sampling ablation, and winter empirical per-band SCS+C
  topographic correction. Use when harmonizing multi-sensor NDVI/EVI or
  testing terrain shadow bias (跨代传感器RMA校准、Landsat与Sentinel-2融合、
  留一年交叉验证、等密度采样消融、SCS+C地形阴影校正). Not for phenology curve
  fitting (use rs-phenology-extractor) or generic trend tests.
license: MIT
compatibility: Requires Python >=3.10 with numpy, scipy, and pandas; GEE extraction also requires earthengine-api, geopandas, shapely, and python-dotenv.
metadata:
  author: gee-ts-contributors
  version: "1.0.0"
  category: remote-sensing-harmonization
---

# Landsat + Sentinel-2 RMA Harmonizer & SCS+C Topographic Correction

Harmonize native Collection 2 Landsat (L5/L7/L8/L9) and Sentinel-2 MSI (`B8A`) vegetation indices without external Collection-1 bandpass coefficients, validate out-of-sample amplitude stability, and quantify steep-slope solar shading effects.

## Workflow

### 1. Cross-Sensor Quantile RMA Cascade Calibration & LOYO-CV

Run offline from pre-extracted quantile pairs (`assets/sample_quantile_pairs.csv`) or extract live pairs from GEE (`--extract-from-gee --execute`):

```bash
python scripts/rma_cascade_calibrator.py \
  --pairs-csv assets/sample_quantile_pairs.csv \
  --cascade-json assets/cascade_config_default.json \
  --output-summary-csv rma_summary.csv \
  --output-params-json rma_params.json
```

- Evaluates 4 stages per sensor pair: `1_Raw`, `2_Offset-Only`, `3_RMA_Linear`, and `4_LOYO-CV_RMA` (checking `SD_ratio ~ 1.00`, MBE, RMSE, Pearson `r`, and fold-to-fold slope stability).
- Supports bridged cascades (e.g., `L7 -> OLI` then `L5 -> L7 -> OLI`, plus `S2_B8A -> OLI`) and truncates Landsat 7 at `2022-01-01` to avoid post-2021 orbital drift.
- Includes `evaluate_pixelwise_scale_invariance` (checking P05/P95 tail bias at native fine resolution) and `build_equal_density_ablation` (isolating Sentinel-2 observation-density shifts).

### 2. Winter Empirical Per-Band SCS+C Topographic Correction

Run offline on a winter/growing-season `.npz` bundle or live on GEE (`--run-gee --execute`):

```bash
python scripts/scsc_topo_correction.py \
  --winter-npz path/to/terrain_bands.npz \
  --steep-slope-deg 10.0 \
  --output-params-json scsc_c_params.json \
  --output-comparison-csv aspect_comparison.csv
```

- Regresses per-band empirical $C_\lambda = b_\lambda / m_\lambda$ strictly on winter low-sun-elevation steep pixels (`slope >= steep_slope_deg`) so seasonal phenology never contaminates terrain regression slopes.
- Exempts flat terrain (`slope < 5 deg`), clamps `cos(i) >= 0.15` and correction factors to `[0.35, 2.2]`, and compares strictly paired common-valid steep south vs. north aspects.

## Verification & References

- Run `--self-test` on both scripts for full offline deterministic verification.
- See `references/methodology.md` for RMA orthogonal equations, cascade bridging, and empirical SCS+C derivation.
- Demo fixtures: `assets/cascade_config_default.json`, `assets/sample_quantile_pairs.csv`.

## Guardrails

- Never apply external Collection-1 / HLS bandpass coefficients to Collection-2 Surface Reflectance.
- Always enforce `--execute` for live GEE calls; default to dry-run preview.
