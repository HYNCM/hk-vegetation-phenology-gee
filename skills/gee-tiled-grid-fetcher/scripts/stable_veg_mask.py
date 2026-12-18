# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "pandas>=2.0", "geopandas>=0.14", "shapely>=2.0", "python-dotenv>=1.0", "earthengine-api>=0.1.400"]
# ///
"""Configurable 5-fold long-term stable vegetation mask, retention audit, and topographic zone encoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gee_grid_fetch import GridSpec, fetch_ee_grid_tiled, init_gee, run_ee_with_retry

DEFAULT_MASK_CONFIG: dict[str, Any] = {
    "veg_classes": [10, 20, 30, 95],
    "water_exempt_classes": [95],
    "max_jrc_occurrence": 20.0,
    "early_ndvi_min": 0.35,
    "early_ndvi_exempt_min": 0.25,
    "early_months": [5, 10],
    "dw_start_year": 2016,
    "dw_veg_labels": [1, 2, 3, 5],
    "dw_disturb_labels": [6, 7],
    "min_dw_obs": 5,
    "min_dw_veg_ratio": 0.85,
    "elev_breaks": [150.0, 350.0],
    "min_slope_deg": 5.0,
}


def encode_topo_zones_local(
    elev: np.ndarray,
    slope: np.ndarray,
    aspect: np.ndarray,
    elev_breaks: tuple[float, float] = (150.0, 350.0),
    min_slope_deg: float = 5.0,
) -> np.ndarray:
    """Encode composite terrain zones: topo_code = elev_id * 10 + aspect_id."""
    low_b, high_b = float(elev_breaks[0]), float(elev_breaks[1])
    elev_id = np.where(elev > high_b, 3, np.where(elev >= low_b, 2, 1))
    is_steep = slope >= float(min_slope_deg)
    is_south = is_steep & (aspect >= 135.0) & (aspect <= 225.0)
    is_north = is_steep & ((aspect >= 315.0) | (aspect <= 45.0))
    is_ew = is_steep & (~is_south) & (~is_north)
    aspect_id = np.where(is_south, 1, np.where(is_north, 2, np.where(is_ew, 3, 0)))
    return (elev_id * 10 + aspect_id).astype(np.int16)


def evaluate_fivefold_mask_local(
    roi_mask: np.ndarray,
    wc_lc: np.ndarray,
    hansen_loss: np.ndarray,
    hansen_datamask: np.ndarray,
    jrc_occ: np.ndarray,
    early_ndvi: np.ndarray,
    dw_obs: np.ndarray,
    dw_veg: np.ndarray,
    dw_disturb: np.ndarray,
    config: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Evaluate 5-fold stable vegetation mask and compute layer-by-layer retention audit."""
    cfg = {**DEFAULT_MASK_CONFIG, **(config or {})}
    lc_int = np.rint(wc_lc).astype(np.int32)
    wc_veg = roi_mask & np.isin(lc_int, cfg["veg_classes"])
    exempt = np.isin(lc_int, cfg["water_exempt_classes"])

    no_loss = (np.rint(hansen_loss) == 0) & (np.rint(hansen_datamask) == 1)
    not_water = (jrc_occ < float(cfg["max_jrc_occurrence"])) | exempt
    early_ok = (early_ndvi > -900.0) & (
        (early_ndvi >= float(cfg["early_ndvi_min"]))
        | (exempt & (early_ndvi >= float(cfg["early_ndvi_exempt_min"])))
    )
    dw_ok = (
        (dw_obs >= float(cfg["min_dw_obs"]))
        & ((dw_veg / np.maximum(dw_obs, 1.0)) >= float(cfg["min_dw_veg_ratio"]))
        & (dw_disturb == 0.0)
    )

    lt_bool = wc_veg & no_loss & not_water & early_ok & dw_ok
    masked_lc = np.where(lt_bool, lc_int, 0).astype(np.int32)

    n_wc = int(np.sum(wc_veg))

    def _row(stage: str, mask: np.ndarray) -> dict:
        cnt = int(np.sum(mask))
        ret = round(cnt / n_wc * 100.0, 2) if n_wc > 0 else 0.0
        return {
            "stage": stage,
            "retained_pixels": cnt,
            "retention_pct": ret,
            "removed_pct": round(100.0 - ret, 2),
        }

    audit_df = pd.DataFrame(
        [
            _row("1_worldcover_baseline", wc_veg),
            _row("2_no_hansen_loss", wc_veg & no_loss),
            _row("3_non_water_jrc", wc_veg & not_water),
            _row("4_early_landsat_ndvi", wc_veg & early_ok),
            _row("5_dynamic_world_stable", wc_veg & dw_ok),
            _row("6_fivefold_combined", lt_bool),
        ]
    )
    return lt_bool, masked_lc, audit_df


def _load_hansen_gfc_ee():
    import ee

    for asset_id in (
        "UMD/hansen/global_forest_change_2025_v1_13",
        "UMD/hansen/global_forest_change_2024_v1_12",
        "UMD/hansen/global_forest_change_2023_v1_11",
    ):
        try:
            ee.data.getAsset(asset_id)
            return ee.Image(asset_id)
        except Exception:
            continue
    return ee.Image("UMD/hansen/global_forest_change_2024_v1_12")


def download_static_grid_and_audit_ee(
    roi_geojson: Path,
    scale: float,
    start_year: int,
    end_year: int,
    config: dict[str, Any],
    nx: int = 2,
    ny: int = 2,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Download base static layers via tiled computePixels and run 5-fold mask + audit."""
    import ee

    gs = GridSpec.from_roi_geojson(roi_geojson, scale=scale)
    roi_mask = gs.rasterize_roi_mask(roi_geojson)
    bbox = ee.Geometry.Rectangle(list(gs.bbox_wgs84))

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").unmask(0).toFloat().rename("lc")
    hansen = _load_hansen_gfc_ee()
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).toFloat().rename("jrc")
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    base_img = ee.Image.cat(
        [
            wc,
            hansen.select("loss").unmask(0).toFloat().rename("loss"),
            hansen.select("datamask").unmask(1).toFloat().rename("datamask"),
            jrc,
            dem.unmask(-9999.0).toFloat().rename("elev"),
            ee.Terrain.slope(dem).unmask(-9999.0).toFloat().rename("slope"),
            ee.Terrain.aspect(dem).unmask(-9999.0).toFloat().rename("aspect"),
        ]
    )
    base = fetch_ee_grid_tiled(base_img, ["lc", "loss", "datamask", "jrc", "elev", "slope", "aspect"], gs, nx=nx, ny=ny)

    def _l57_ndvi(img: ee.Image) -> ee.Image:
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(63).eq(0).And(img.select("QA_RADSAT").eq(0))
        red = img.select("SR_B3").multiply(0.0000275).add(-0.2)
        nir = img.select("SR_B4").multiply(0.0000275).add(-0.2)
        ok = red.gt(0.0).And(red.lt(1.0)).And(nir.gt(0.0)).And(nir.lt(1.0))
        ndvi = nir.subtract(red).divide(nir.add(red).max(1e-5)).rename("NDVI")
        return ee.Image(ndvi.updateMask(clear.And(ok)).toFloat())

    m_lo, m_hi = [int(x) for x in config["early_months"]]
    l57 = (
        ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterBounds(bbox)
        .merge(ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").filterBounds(bbox))
        .filter(ee.Filter.calendarRange(m_lo, m_hi, "month"))
    )
    e02 = l57.filterDate(f"{start_year}-01-01", f"{start_year + 3}-01-01").map(_l57_ndvi).median().unmask(-9999.0).toFloat().rename("e02")
    e03 = l57.filterDate(f"{start_year}-01-01", f"{start_year + 4}-01-01").map(_l57_ndvi).median().unmask(-9999.0).toFloat().rename("e03")
    early_res = fetch_ee_grid_tiled(ee.Image.cat([e02, e03]), ["e02", "e03"], gs, nx=nx, ny=ny)
    early_ndvi = np.where(early_res["e02"] > -900.0, early_res["e02"], early_res["e03"]).astype(np.float32)

    dw_col = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(bbox).select("label")
    obs_sum = np.zeros((gs.height, gs.width), dtype=np.float32)
    veg_sum = np.zeros((gs.height, gs.width), dtype=np.float32)
    disturb_sum = np.zeros((gs.height, gs.width), dtype=np.float32)
    dummy_dw = ee.ImageCollection([ee.Image.constant(0).selfMask().rename("label").toUint8()])

    dw_start = max(int(config["dw_start_year"]), start_year)
    for yr in range(dw_start, end_year + 1):
        dw_img = dw_col.filterDate(f"{yr}-01-01", f"{yr + 1}-01-01").merge(dummy_dw).mode().unmask(-1.0).toFloat().rename("dw")
        dw_arr = np.rint(fetch_ee_grid_tiled(dw_img, ["dw"], gs, nx=nx, ny=ny)["dw"]).astype(np.int16)
        obs_sum += (dw_arr >= 0).astype(np.float32)
        veg_sum += np.isin(dw_arr, config["dw_veg_labels"]).astype(np.float32)
        disturb_sum += np.isin(dw_arr, config["dw_disturb_labels"]).astype(np.float32)

    lt_bool, masked_lc, audit_df = evaluate_fivefold_mask_local(
        roi_mask=roi_mask,
        wc_lc=base["lc"],
        hansen_loss=base["loss"],
        hansen_datamask=base["datamask"],
        jrc_occ=base["jrc"],
        early_ndvi=early_ndvi,
        dw_obs=obs_sum,
        dw_veg=veg_sum,
        dw_disturb=disturb_sum,
        config=config,
    )
    topo_code = encode_topo_zones_local(
        base["elev"], base["slope"], base["aspect"],
        elev_breaks=tuple(config["elev_breaks"]), min_slope_deg=float(config["min_slope_deg"]),
    )
    static_grid = {
        "lt_mask": lt_bool.astype(np.float32),
        "lc": masked_lc.astype(np.float32),
        "elev": base["elev"],
        "slope": base["slope"],
        "aspect": base["aspect"],
        "topo_code": topo_code,
    }
    return static_grid, audit_df


def run_self_test() -> int:
    """Offline deterministic self-test for 5-fold masking, exemption rules, audit consistency, and topo encoding."""
    h, w = 32, 32
    roi_mask = np.ones((h, w), dtype=bool)
    wc_lc = np.full((h, w), 10, dtype=np.int32)
    wc_lc[24:32, :] = 95  # mangrove / water-exempt class
    wc_lc[0:2, :] = 50    # urban built-up (excluded at WorldCover baseline)

    hansen_loss = np.zeros((h, w), dtype=np.float32)
    hansen_loss[4:6, 4:8] = 1.0  # forest loss
    hansen_datamask = np.ones((h, w), dtype=np.float32)

    jrc_occ = np.zeros((h, w), dtype=np.float32)
    jrc_occ[6:8, 0:8] = 45.0     # water on forest -> removed
    jrc_occ[24:32, 0:8] = 45.0   # tidal water on mangrove -> EXEMPT, kept!

    early_ndvi = np.full((h, w), 0.55, dtype=np.float32)
    early_ndvi[8:10, 0:8] = 0.20  # low early NDVI -> removed
    early_ndvi[24:32, :] = 0.30   # mangrove >= 0.25 -> kept

    dw_obs = np.full((h, w), 8.0, dtype=np.float32)
    dw_veg = np.full((h, w), 8.0, dtype=np.float32)
    dw_disturb = np.zeros((h, w), dtype=np.float32)
    dw_disturb[10:12, 0:8] = 1.0  # DW disturbance -> removed

    lt_bool, masked_lc, audit_df = evaluate_fivefold_mask_local(
        roi_mask, wc_lc, hansen_loss, hansen_datamask, jrc_occ, early_ndvi, dw_obs, dw_veg, dw_disturb
    )
    assert np.all(lt_bool[24:32, 0:8]), "Mangrove/exempt class must bypass JRC water filter"
    assert not np.any(lt_bool[4:6, 4:8]), "Hansen forest loss must be removed"
    assert not np.any(lt_bool[6:8, 0:8]), "Non-exempt JRC water must be removed"
    assert not np.any(lt_bool[8:10, 0:8]), "Low early NDVI must be removed"
    assert not np.any(lt_bool[10:12, 0:8]), "DW disturbance must be removed"

    final_ret = float(audit_df.loc[audit_df["stage"] == "6_fivefold_combined", "retention_pct"].iloc[0])
    assert 0.0 < final_ret < 100.0

    # Topographic encoding check: elev=400 (>350 -> 3), slope=15 (>=5), aspect=180 (south -> 1) => 31
    elev = np.array([[100.0, 250.0, 400.0]], dtype=np.float32)
    slope = np.array([[2.0, 12.0, 15.0]], dtype=np.float32)
    aspect = np.array([[180.0, 10.0, 180.0]], dtype=np.float32)
    tcode = encode_topo_zones_local(elev, slope, aspect)
    assert tcode.tolist() == [[10, 22, 31]], f"Unexpected topo_code: {tcode.tolist()}"

    print(
        json.dumps(
            {
                "status": "PASS",
                "combined_retention_pct": final_ret,
                "topo_codes": tcode[0].tolist(),
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="5-fold stable vegetation mask and retention audit CLI.")
    parser.add_argument("--roi-geojson", type=Path, help="ROI GeoJSON/Shapefile path.")
    parser.add_argument("--scale", type=float, default=60.0, help="Spatial resolution in meters (default: 60).")
    parser.add_argument("--start-year", type=int, default=2000, help="Study start year (default: 2000).")
    parser.add_argument("--end-year", type=int, default=2025, help="Study end year (default: 2025).")
    parser.add_argument("--config-json", type=Path, default=None, help="Optional mask configuration JSON.")
    parser.add_argument("--nx", type=int, default=2, help="Tile columns (default: 2).")
    parser.add_argument("--ny", type=int, default=2, help="Tile rows (default: 2).")
    parser.add_argument("--project-id", type=str, default=None, help="Optional GCP Project ID override.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env path.")
    parser.add_argument("--output-npz", type=Path, default=None, help="Output static mask .npz path.")
    parser.add_argument("--output-audit-csv", type=Path, default=None, help="Output retention audit CSV path.")
    parser.add_argument("--execute", action="store_true", help="Execute live GEE download (omit for dry-run preview).")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    config = dict(DEFAULT_MASK_CONFIG)
    if args.config_json:
        config.update(json.loads(args.config_json.read_text(encoding="utf-8")))

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN",
                    "message": "Pass --execute to download WorldCover/Hansen/JRC/Landsat/DynamicWorld from GEE.",
                    "roi_geojson": str(args.roi_geojson) if args.roi_geojson else None,
                    "scale": args.scale,
                    "years": [args.start_year, args.end_year],
                },
                ensure_ascii=False,
            )
        )
        return 0

    if not args.roi_geojson:
        print("Error: --roi-geojson is required when --execute is set.", file=sys.stderr)
        return 2

    init_gee(project_id=args.project_id, env_path=args.env_file)
    static_grid, audit_df = download_static_grid_and_audit_ee(
        roi_geojson=args.roi_geojson,
        scale=args.scale,
        start_year=args.start_year,
        end_year=args.end_year,
        config=config,
        nx=args.nx,
        ny=args.ny,
    )
    if args.output_npz:
        args.output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output_npz, **static_grid)
    if args.output_audit_csv:
        args.output_audit_csv.parent.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(args.output_audit_csv, index=False, encoding="utf-8-sig")

    print(
        json.dumps(
            {
                "status": "OK",
                "audit_rows": int(len(audit_df)),
                "combined_retention_pct": float(audit_df.iloc[-1]["retention_pct"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
