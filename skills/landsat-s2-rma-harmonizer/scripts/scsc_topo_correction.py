# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "pandas>=2.0", "geopandas>=0.14", "shapely>=2.0", "python-dotenv>=1.0", "earthengine-api>=0.1.400"]
# ///
"""Winter empirical per-band SCS+C topographic correction and steep-aspect paired evaluation."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Optional

import numpy as np
import pandas as pd


def compute_solar_cos_i(
    slope_deg: np.ndarray,
    aspect_deg: np.ndarray,
    sun_elevation_deg: float,
    sun_azimuth_deg: float,
    min_cos_i: float = 0.15,
) -> np.ndarray:
    """Compute local solar incidence cosine cos(i) clamped to [min_cos_i, 1.0]."""
    slope_rad = np.deg2rad(slope_deg)
    aspect_rad = np.deg2rad(aspect_deg)
    sz_rad = math.radians(90.0 - float(sun_elevation_deg))
    sa_rad = math.radians(float(sun_azimuth_deg))
    cos_i = (
        np.cos(slope_rad) * math.cos(sz_rad)
        + np.sin(slope_rad) * math.sin(sz_rad) * np.cos(aspect_rad - sa_rad)
    )
    return np.clip(cos_i, float(min_cos_i), 1.0)


def fit_empirical_c_params(
    cos_i: np.ndarray,
    band_arrays: dict[str, np.ndarray],
    steep_mask: np.ndarray,
    min_slope_beta: float = 1e-4,
    c_bounds: tuple[float, float] = (0.1, 3.0),
    fallback_c: float = 100.0,
) -> dict[str, float]:
    """Regress band reflectance against cos(i) on winter steep pixels to fit empirical C_lambda = b / m."""
    ok = steep_mask & np.isfinite(cos_i) & (cos_i > 0.0)
    for arr in band_arrays.values():
        ok &= np.isfinite(arr) & (arr > 0.0)

    x_ci = cos_i[ok].astype(np.float64)
    c_params: dict[str, float] = {}
    for bname, arr in band_arrays.items():
        y_b = arr[ok].astype(np.float64)
        if len(x_ci) < 10 or np.ptp(x_ci) < 1e-6:
            c_params[bname] = float(fallback_c)
            continue
        slope_b, inter_b = np.polyfit(x_ci, y_b, 1)
        if slope_b > float(min_slope_beta):
            c_val = float(np.clip(inter_b / slope_b, float(c_bounds[0]), float(c_bounds[1])))
        else:
            c_val = float(fallback_c)
        c_params[bname] = round(c_val, 4)
    return c_params


def apply_scsc_band(
    band_arr: np.ndarray,
    slope_deg: np.ndarray,
    cos_i: np.ndarray,
    sun_elevation_deg: float,
    c_val: float,
    min_slope_deg: float = 5.0,
    factor_bounds: tuple[float, float] = (0.35, 2.2),
) -> np.ndarray:
    """Apply SCS+C topographic correction factor on slopes >= min_slope_deg (flat terrain untouched)."""
    if float(c_val) >= 50.0:
        return band_arr.astype(np.float32, copy=True)
    slope_rad = np.deg2rad(slope_deg)
    sz_rad = math.radians(90.0 - float(sun_elevation_deg))
    cos_sc = np.cos(slope_rad) * math.cos(sz_rad)
    fac = np.clip((cos_sc + float(c_val)) / (cos_i + float(c_val)), float(factor_bounds[0]), float(factor_bounds[1]))
    eff_fac = np.where(slope_deg >= float(min_slope_deg), fac, 1.0)
    return (band_arr * eff_fac).astype(np.float32)


def compute_evi(blue: np.ndarray, red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Compute EVI clipped to valid physical range [-0.2, 1.0] (NaN outside)."""
    denom = nir + 6.0 * red - 7.5 * blue + 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        evi = 2.5 * (nir - red) / denom
    valid = (
        np.isfinite(evi)
        & (blue > 0.0) & (blue < 1.0)
        & (red > 0.0) & (red < 1.0)
        & (nir > 0.0) & (nir < 1.0)
        & (evi >= -0.2) & (evi <= 1.0)
    )
    return np.where(valid, evi, np.nan).astype(np.float32)


def compare_steep_aspect_reduction(
    raw_index: np.ndarray,
    corr_index: np.ndarray,
    slope_deg: np.ndarray,
    aspect_deg: np.ndarray,
    base_mask: np.ndarray,
    steep_slope_deg: float = 10.0,
) -> pd.DataFrame:
    """Compare strictly paired common-valid steep south vs north medians before and after SCS+C."""
    steep = base_mask & (slope_deg >= float(steep_slope_deg))
    paired = steep & np.isfinite(raw_index) & np.isfinite(corr_index)
    south = paired & (aspect_deg >= 135.0) & (aspect_deg <= 225.0)
    north = paired & ((aspect_deg >= 315.0) | (aspect_deg <= 45.0))

    raw_s = float(np.nanmedian(raw_index[south])) if np.any(south) else np.nan
    raw_n = float(np.nanmedian(raw_index[north])) if np.any(north) else np.nan
    cor_s = float(np.nanmedian(corr_index[south])) if np.any(south) else np.nan
    cor_n = float(np.nanmedian(corr_index[north])) if np.any(north) else np.nan

    raw_diff = abs(raw_s - raw_n) if (np.isfinite(raw_s) and np.isfinite(raw_n)) else np.nan
    cor_diff = abs(cor_s - cor_n) if (np.isfinite(cor_s) and np.isfinite(cor_n)) else np.nan
    red_pct = round((1.0 - cor_diff / raw_diff) * 100.0, 2) if (np.isfinite(raw_diff) and raw_diff > 1e-9) else np.nan

    return pd.DataFrame(
        [
            {
                "stage": "1_Raw",
                "n_south_pixels": int(np.sum(south)),
                "n_north_pixels": int(np.sum(north)),
                "south_median": round(raw_s, 5),
                "north_median": round(raw_n, 5),
                "abs_south_north_diff": round(raw_diff, 5),
                "diff_reduction_pct": 0.0,
            },
            {
                "stage": "2_Empirical_SCSC",
                "n_south_pixels": int(np.sum(south)),
                "n_north_pixels": int(np.sum(north)),
                "south_median": round(cor_s, 5),
                "north_median": round(cor_n, 5),
                "abs_south_north_diff": round(cor_diff, 5),
                "diff_reduction_pct": red_pct,
            },
        ]
    )


def _run_gee_winter_scsc(
    roi_geojson: Path,
    sensor: str,
    start_year: int,
    end_year: int,
    scale: float,
    steep_slope_deg: float,
    project_id: Optional[str],
    env_file: Optional[Path],
) -> tuple[dict[str, float], pd.DataFrame]:
    """Fetch winter median cos_i + Blue/Red/NIR from GEE, fit empirical C_lambda, and evaluate steep aspects."""
    from dotenv import load_dotenv
    import geopandas as gpd
    from shapely import contains_xy

    if env_file and env_file.exists():
        load_dotenv(env_file, override=False)
    elif (Path.cwd() / ".env").exists():
        load_dotenv(Path.cwd() / ".env", override=False)
    pid = (project_id or os.environ.get("GEE_PROJECT_ID", "")).strip()
    if not pid or pid == "your-gcp-project-id":
        raise ValueError("Valid GEE_PROJECT_ID required for --run-gee.")

    import ee

    ee.Initialize(project=pid)
    gdf = gpd.read_file(roi_geojson)
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    union_wgs = gdf.geometry.union_all()
    min_lon, min_lat, max_lon, max_lat = [float(v) for v in union_wgs.bounds]
    c = union_wgs.centroid
    zone = max(1, min(60, int(math.floor((float(c.x) + 180.0) / 6.0)) + 1))
    crs_code = f"EPSG:{(32600 if float(c.y) >= 0 else 32700) + zone}"
    utm_gdf = gdf.to_crs(crs_code)
    minx, miny, maxx, maxy = [float(v) for v in utm_gdf.total_bounds]
    x0 = math.floor(minx / scale) * scale
    y0 = math.ceil(maxy / scale) * scale
    w = max(1, int(math.ceil((maxx - x0) / scale)))
    h = max(1, int(math.ceil((y0 - miny) / scale)))
    xg, yg = np.meshgrid(x0 + (np.arange(w) + 0.5) * scale, y0 - (np.arange(h) + 0.5) * scale)
    roi_mask = contains_xy(utm_gdf.geometry.union_all(), xg, yg)
    bbox = ee.Geometry.Rectangle([min_lon, min_lat, max_lon, max_lat])

    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    slope_deg_ee = ee.Terrain.slope(dem)
    slope_rad = slope_deg_ee.multiply(math.pi / 180.0)
    aspect_rad = ee.Terrain.aspect(dem).multiply(math.pi / 180.0)

    def _prep_oli(img):
        clear = img.select("QA_PIXEL").bitwiseAnd(63).eq(0).And(img.select("QA_RADSAT").eq(0))
        b2 = img.select("SR_B2").multiply(2.75e-5).add(-0.2)
        b4 = img.select("SR_B4").multiply(2.75e-5).add(-0.2)
        b5 = img.select("SR_B5").multiply(2.75e-5).add(-0.2)
        sz = ee.Number(90.0).subtract(ee.Number(img.get("SUN_ELEVATION"))).multiply(math.pi / 180.0)
        sa = ee.Number(img.get("SUN_AZIMUTH")).multiply(math.pi / 180.0)
        ci = slope_rad.cos().multiply(sz.cos()).add(slope_rad.sin().multiply(sz.sin()).multiply(aspect_rad.subtract(sa).cos())).clamp(0.15, 1.0)
        return ee.Image.cat([ci.rename("cos_i"), b2.rename("B"), b4.rename("R"), b5.rename("N")]).updateMask(clear).toFloat()

    col = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(bbox)
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(bbox))
        .filterDate(f"{start_year}-01-01", f"{end_year + 1}-01-01")
        .filter(ee.Filter.calendarRange(12, 2, "month"))
        .map(_prep_oli)
    )
    med = col.median().addBands(slope_deg_ee.rename("slope")).addBands(ee.Terrain.aspect(dem).rename("aspect")).unmask(-9999.0).toFloat()
    grid_desc = {"dimensions": {"width": w, "height": h}, "affineTransform": {"scaleX": scale, "shearX": 0.0, "translateX": x0, "shearY": 0.0, "scaleY": -scale, "translateY": y0}, "crsCode": crs_code}
    raw = ee.data.computePixels({"expression": med, "fileFormat": "NPY", "grid": grid_desc})
    arr = np.load(io.BytesIO(raw), allow_pickle=False)

    slope_a = arr["slope"]
    aspect_a = arr["aspect"]
    cos_i_a = arr["cos_i"]
    steep_mask = roi_mask & (slope_a >= float(steep_slope_deg)) & (cos_i_a > 0.15)
    c_params = fit_empirical_c_params(cos_i_a, {"B": arr["B"], "R": arr["R"], "N": arr["N"]}, steep_mask)

    raw_evi = compute_evi(arr["B"], arr["R"], arr["N"])
    b_c = apply_scsc_band(arr["B"], slope_a, cos_i_a, 42.0, c_params["B"])
    r_c = apply_scsc_band(arr["R"], slope_a, cos_i_a, 42.0, c_params["R"])
    n_c = apply_scsc_band(arr["N"], slope_a, cos_i_a, 42.0, c_params["N"])
    cor_evi = compute_evi(b_c, r_c, n_c)
    comp_df = compare_steep_aspect_reduction(raw_evi, cor_evi, slope_a, aspect_a, roi_mask, steep_slope_deg)
    return c_params, comp_df


def run_self_test() -> int:
    """Offline deterministic self-test for empirical C_lambda fitting, SCS+C, and steep-aspect bias reduction."""
    rng = np.random.default_rng(77)
    h, w = 40, 40
    slope = np.zeros((h, w), dtype=np.float32)
    aspect = np.zeros((h, w), dtype=np.float32)
    base_mask = np.ones((h, w), dtype=bool)

    # Top rows: flat (<5 deg); Middle rows: steep south (25 deg, 180 deg); Bottom rows: steep north (25 deg, 0 deg)
    slope[10:25, :] = 25.0
    aspect[10:25, :] = 180.0
    slope[25:40, :] = 25.0
    aspect[25:40, :] = 0.0
    slope[10:40, :] += rng.uniform(-3.0, 3.0, size=(30, w)).astype(np.float32)

    sun_el, sun_az = 40.0, 155.0
    cos_i = compute_solar_cos_i(slope, aspect, sun_el, sun_az)
    sz_rad = math.radians(90.0 - sun_el)
    cos_sc = np.cos(np.deg2rad(slope)) * math.cos(sz_rad)

    # True intrinsic surface reflectance with realistic diffuse sky light C_true
    true_refl = {"B": 0.04, "R": 0.05, "N": 0.34}
    true_c = {"B": 0.55, "R": 0.50, "N": 0.35}
    shaded = {}
    for bname in ("B", "R", "N"):
        illum_ratio = (cos_i + true_c[bname]) / (cos_sc + true_c[bname])
        shaded[bname] = (true_refl[bname] * illum_ratio + rng.normal(0.0, 0.001, size=(h, w))).astype(np.float32)

    steep_mask = base_mask & (slope >= 10.0)
    fitted_c = fit_empirical_c_params(cos_i, shaded, steep_mask)

    raw_evi = compute_evi(shaded["B"], shaded["R"], shaded["N"])
    corr_bands = {
        b: apply_scsc_band(shaded[b], slope, cos_i, sun_el, fitted_c[b]) for b in ("B", "R", "N")
    }
    corr_evi = compute_evi(corr_bands["B"], corr_bands["R"], corr_bands["N"])

    # Flat terrain must remain untouched
    flat_diff = float(np.nanmax(np.abs(corr_evi[:10, :] - raw_evi[:10, :])))
    assert flat_diff < 1e-6, f"Expected flat terrain untouched, got max diff {flat_diff}"

    comp_df = compare_steep_aspect_reduction(raw_evi, corr_evi, slope, aspect, base_mask, steep_slope_deg=10.0)
    red_pct = float(comp_df.loc[comp_df["stage"] == "2_Empirical_SCSC", "diff_reduction_pct"].iloc[0])
    assert red_pct > 60.0, f"Expected >60% steep-aspect bias reduction, got {red_pct}%"

    print(
        json.dumps(
            {
                "status": "PASS",
                "fitted_c_params": fitted_c,
                "flat_max_diff": flat_diff,
                "steep_diff_reduction_pct": red_pct,
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Winter empirical per-band SCS+C topographic correction CLI.")
    parser.add_argument("--winter-npz", type=Path, default=None, help="Input .npz with cos_i, slope, aspect, B, R, N.")
    parser.add_argument("--run-gee", action="store_true", help="Run winter empirical SCS+C directly on GEE.")
    parser.add_argument("--roi-geojson", type=Path, default=None, help="ROI GeoJSON for --run-gee.")
    parser.add_argument("--sensor", choices=["oli"], default="oli", help="Sensor for --run-gee (default: oli).")
    parser.add_argument("--start-year", type=int, default=2019, help="Start year (default: 2019).")
    parser.add_argument("--end-year", type=int, default=2024, help="End year (default: 2024).")
    parser.add_argument("--scale", type=float, default=60.0, help="Spatial scale in meters (default: 60).")
    parser.add_argument("--sun-elevation", type=float, default=42.0, help="Nominal winter sun elevation (deg).")
    parser.add_argument("--steep-slope-deg", type=float, default=10.0, help="Steep slope threshold (deg, default: 10).")
    parser.add_argument("--project-id", type=str, default=None, help="Optional GCP Project ID override.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env path.")
    parser.add_argument("--output-params-json", type=Path, default=None, help="Output fitted C_lambda JSON.")
    parser.add_argument("--output-comparison-csv", type=Path, default=None, help="Output steep-aspect comparison CSV.")
    parser.add_argument("--execute", action="store_true", help="Execute live GEE query (omit for dry-run).")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if args.run_gee:
        if not args.execute:
            print(json.dumps({"status": "DRY_RUN", "message": "Pass --execute to run winter SCS+C on GEE."}))
            return 0
        if not args.roi_geojson:
            print("Error: --roi-geojson is required for --run-gee.", file=sys.stderr)
            return 2
        c_params, comp_df = _run_gee_winter_scsc(
            args.roi_geojson, args.sensor, args.start_year, args.end_year, args.scale, args.steep_slope_deg, args.project_id, args.env_file
        )
    elif args.winter_npz:
        with np.load(args.winter_npz) as zf:
            slope = zf["slope"].astype(np.float32)
            aspect = zf["aspect"].astype(np.float32)
            cos_i = zf["cos_i"].astype(np.float32)
            b, r, n = zf["B"].astype(np.float32), zf["R"].astype(np.float32), zf["N"].astype(np.float32)
            base_mask = zf["mask"] > 0.5 if "mask" in zf.files else (slope >= 0.0)
        steep_mask = base_mask & (slope >= float(args.steep_slope_deg))
        c_params = fit_empirical_c_params(cos_i, {"B": b, "R": r, "N": n}, steep_mask)
        raw_evi = compute_evi(b, r, n)
        cor_evi = compute_evi(
            apply_scsc_band(b, slope, cos_i, args.sun_elevation, c_params["B"]),
            apply_scsc_band(r, slope, cos_i, args.sun_elevation, c_params["R"]),
            apply_scsc_band(n, slope, cos_i, args.sun_elevation, c_params["N"]),
        )
        comp_df = compare_steep_aspect_reduction(raw_evi, cor_evi, slope, aspect, base_mask, args.steep_slope_deg)
    else:
        print("Error: Provide --winter-npz or --run-gee.", file=sys.stderr)
        return 2

    if args.output_params_json:
        args.output_params_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_params_json.write_text(json.dumps(c_params, indent=2), encoding="utf-8")
    if args.output_comparison_csv:
        args.output_comparison_csv.parent.mkdir(parents=True, exist_ok=True)
        comp_df.to_csv(args.output_comparison_csv, index=False, encoding="utf-8-sig")

    print(json.dumps({"status": "OK", "c_params": c_params, "comparison_rows": int(len(comp_df))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
