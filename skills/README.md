# Open-Source Environmental & Remote-Sensing Agent Skills Suite

Standard [Agent Skills (`agentskills.io`)](https://agentskills.io) compatible with **OpenAI Codex**, **Qoder**, **WorkBuddy**, **Claude Code**, and **Antigravity**.

本技能套件从长时序植被物候与气候归因研究工程中提炼而成，剥离了区域硬编码与云平台耦合，提供开箱即用的 CLI 工具与离线自测。

---

## Phase 1 Skills (Zero GEE Dependency / 零 GEE 依赖，全离线即用)

| Skill | Core Capabilities | Scripts |
| :--- | :--- | :--- |
| [`geospatial-trend-stats`](./geospatial-trend-stats/SKILL.md) | 1D/3D Theil-Sen slope, standard MK, Hamed & Rao (1998) autocorrelation-corrected MK (with ESS factor), global spatial BH-FDR, and coarse-block aggregation robustness | `series_hamed_rao.py`, `cube_sen_mk_fdr.py` |
| [`climate-attribution-analysis`](./climate-attribution-analysis/SKILL.md) | Detrended Pearson & first-order partial correlation (`df=n-3`, `n-4`), independent-pool BH-FDR, sign-anchored PCA, leakage-free LOOCV ridge regression + bootstrap 95% CI, per-slot drift-free Z-score anomalies & post-event recovery | `climate_attribution.py`, `detrended_anomaly_resilience.py` |
| [`rs-phenology-extractor`](./rs-phenology-extractor/SKILL.md) | Iterative SG upper-envelope, cross-year 6-param Double Logistic + Zhang turning points, vectorized cross-year 2nd/1st-order harmonic regression, 0.1-day sub-daily solver, amplitude-decoupled analytic derivative phenology (`SOS_deriv_doy`, `EOS_deriv_doy`), dual-gate QC | `ensemble_series_phenology.py`, `harmonic_cube_phenology.py` |

## Phase 2 Skills (GEE-Capable / 含离线自测与 GEE 安全开关)

| Skill | Core Capabilities | Scripts |
| :--- | :--- | :--- |
| [`gee-tiled-grid-fetcher`](./gee-tiled-grid-fetcher/SKILL.md) | `.env` & proxy initialization, arbitrary-ROI UTM `GridSpec` derivation & coarsen alignment, concurrent tiled `computePixels` with automatic memory-limit subdivision & 429 retry, 5-fold long-term stable vegetation masking & retention audit | `gee_grid_fetch.py`, `stable_veg_mask.py` |
| [`landsat-s2-rma-harmonizer`](./landsat-s2-rma-harmonizer/SKILL.md) | Collection 2 quantile RMA cascade calibration (`L5 -> L7 -> OLI`, `S2_B8A -> OLI`), LOYO-CV, pixelwise P05/P95 scale-invariance check, equal-density sampling ablation, winter empirical per-band `SCS+C` topographic correction | `rma_cascade_calibrator.py`, `scsc_topo_correction.py` |

> **GEE Safety Default**: Live Google Earth Engine queries default to dry-run preview; pass `--execute` explicitly after configuring `GEE_PROJECT_ID` (and optional `HTTP_PROXY`/`HTTPS_PROXY`) in `.env`.

---

## Installation / 安装指南

### OpenAI Codex / Antigravity
Copy or symlink the desired skill folder(s) into `.agents/skills/` (project scope) or `~/.agents/skills/` (user scope):
```bash
mkdir -p ~/.agents/skills
cp -r skills/geospatial-trend-stats skills/climate-attribution-analysis skills/rs-phenology-extractor \
      skills/gee-tiled-grid-fetcher skills/landsat-s2-rma-harmonizer ~/.agents/skills/
```

### WorkBuddy / Qoder Skill Store
1. Run the packager to build store-ready `.zip` archives under `dist/`:
   ```bash
   python skills/_tooling/package_skills.py
   ```
2. Upload `dist/<skill-name>.zip` in **Extensions → Skills → Upload Skill** (or connect the GitHub repository directly).

---

## Validation & Packaging / 规范校验与打包

```bash
# Validate SKILL.md frontmatter, path references, and execute --self-test on all 10 scripts
python skills/_tooling/validate_skills.py

# Build dist/*.zip + dist/manifest.json
python skills/_tooling/package_skills.py
```
