# GEE Tiled Grid Fetcher — Methodology Reference

## 1. Automatic UTM `GridSpec` & Pixel-Aligned Coarsening

Given an arbitrary WGS84 ROI polygon with centroid $(\lambda_c, \phi_c)$:
- **UTM Zone**: $z = \lfloor(\lambda_c + 180) / 6\rfloor + 1$, EPSG `32600 + z` (Northern hemisphere, $\phi_c \ge 0$) or `32700 + z` (Southern hemisphere, $\phi_c < 0$).
- **Grid Alignment**: Bounding box coordinates are snapped outward to multiples of `scale` with `pad_pixels` padding, yielding an exact north-up affine transform (`scaleX = +scale`, `scaleY = -scale`, `translateX = x0`, `translateY = y0`).
- **Coarsening (`coarsen(f)`)**: Crops `(width, height)` to integer multiples of $f$ (`width // f`, `height // f`) at resolution $f \cdot \text{scale}$ while keeping `(x0, y0)` identical, guaranteeing exact pixel-to-block alignment (e.g. `60 m -> 240 m` 4×4 blocks).

## 2. Concurrent Tiled `computePixels` & Adaptive Memory Downgrade

`ee.data.computePixels` returns raw NumPy NPY bytes directly over HTTP without creating Drive tasks, but enforces strict per-request memory and payload limits.
1. Split the grid into `nx x ny` sub-tiles with per-tile affine transforms and fetch concurrently via `ThreadPoolExecutor`.
2. Retry transient `429` / `Too many concurrent` / timeout errors with linear backoff.
3. If GEE raises `User memory limit exceeded`, automatically double `nx` (up to `nx = 8`) and retry seamlessly.

## 3. Five-Fold Long-Term Stable Vegetation Mask

To eliminate land-use conversion artifacts in multi-decadal (e.g., 2000–2025) studies, a pixel is retained only if all 5 conditions hold:
1. **Baseline land cover**: ESA WorldCover v200 class in `veg_classes` (default `[10, 20, 30, 95]`).
2. **No forest loss**: Hansen GFC `loss == 0` and `datamask == 1`.
3. **Non-water**: JRC GSW `occurrence < max_jrc_occurrence` (default `20%`), unless class is in `water_exempt_classes` (default `[95]` mangrove).
4. **Recent stability**: Dynamic World annual mode over `[dw_start_year, dw_end_year]` has `obs >= min_dw_obs`, `veg_ratio >= min_dw_veg_ratio` (0.85), and `disturb_years == 0` (no built/bare modes).
5. **Early-epoch vegetation**: 2000–2002 (2003 fallback) Landsat 5/7 growing-season median NDVI $\ge 0.35$ ($\ge 0.25$ for `water_exempt_classes`).
