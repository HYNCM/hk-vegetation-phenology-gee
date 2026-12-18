---
name: gee-tiled-grid-fetcher
description: >-
  Local Python Google Earth Engine (GEE) infrastructure for any ROI: .env and
  proxy initialization, automatic UTM GridSpec derivation with integer-aligned
  coarsening, concurrent tiled ee.data.computePixels downloading with automatic
  memory-limit subdivision downgrade and 429 retry, plus configurable 5-fold
  long-term stable vegetation masking (WorldCover + Hansen GFC + JRC Water +
  Dynamic World + early Landsat NDVI) with retention audit and topographic
  zone encoding. Use when downloading GEE raster grids locally or building
  stable land-cover masks (GEE分片下载、computePixels、UTM网格、代理配置、长期稳定植被掩膜).
  Not for cross-sensor RMA calibration (use landsat-s2-rma-harmonizer) or
  offline trend statistics (use geospatial-trend-stats).
license: MIT
compatibility: Requires Python >=3.10 with numpy, pandas, geopandas, shapely, python-dotenv, and earthengine-api. --self-test and --inspect-grid run offline.
metadata:
  author: gee-ts-contributors
  version: "1.0.0"
  category: gee-infrastructure
---

# GEE Tiled Grid Fetcher & Stable Vegetation Masker

Download arbitrary-ROI raster grids from Google Earth Engine using tiled concurrent `ee.data.computePixels` (bypassing slow Drive export queues for regional-scale grids) and construct auditable multi-source stable vegetation masks.

## Workflow

### 1. Inspect ROI GridSpec (Offline) or Test GEE Auth

Derive an aligned UTM `GridSpec` from any GeoJSON/Shapefile without calling GEE:

```bash
python scripts/gee_grid_fetch.py \
  --inspect-grid \
  --roi-geojson assets/sample_roi.geojson \
  --scale 60 \
  --coarsen 4 \
  --output-json grid_spec.json
```

To verify GEE authentication and proxy settings (`.env` with `GEE_PROJECT_ID`, optional `HTTP_PROXY`/`HTTPS_PROXY`):

```bash
python scripts/gee_grid_fetch.py --test-auth --execute
```

### 2. Fetch Tiled DEM / Static Grids from GEE

By default, live GEE commands run in **dry-run preview**; pass `--execute` to send requests:

```bash
python scripts/gee_grid_fetch.py \
  --fetch-dem \
  --roi-geojson assets/sample_roi.geojson \
  --scale 60 \
  --nx 2 --ny 2 \
  --output-npz dem_grid.npz \
  --execute
```

- Automatically derives the local UTM EPSG (`326xx` / `327xx`), pads the bounding box, and splits the affine grid into `nx x ny` concurrent `computePixels` tiles.
- Automatically catches `User memory limit exceeded` and subdivides `nx` (`2x2 -> 4x2 -> 8x2`) on retry, with exponential backoff on 429/timeout errors.

### 3. Build 5-Fold Long-Term Stable Vegetation Mask & Retention Audit

```bash
python scripts/stable_veg_mask.py \
  --roi-geojson assets/sample_roi.geojson \
  --scale 60 \
  --start-year 2000 \
  --end-year 2025 \
  --config-json assets/mask_config_template.json \
  --output-npz static_mask.npz \
  --output-audit-csv mask_retention_audit.csv \
  --execute
```

- Combines: (1) ESA WorldCover natural vegetation classes, (2) Hansen GFC `loss == 0 & datamask == 1`, (3) JRC Global Surface Water `occurrence < 20%` (with configurable wetland/mangrove exemption), (4) Dynamic World multi-year mode stability & zero disturbance, and (5) early Landsat 5/7 growing-season NDVI baseline.
- Outputs a per-criterion retention audit CSV and composite `topo_code = elev_id * 10 + aspect_id`.

## Verification & References

- Run `--self-test` on both scripts for full offline verification (no GEE credentials needed).
- See `references/methodology.md` for `GridSpec` affine rules, tile subdivision logic, and 5-fold mask definitions.
- Demo fixtures: `assets/sample_roi.geojson`, `assets/mask_config_template.json`.

## Guardrails

- Never commit `.env` or hardcode `GEE_PROJECT_ID` in scripts.
- Live GEE downloads must require explicit `--execute`; default to dry-run preview.
