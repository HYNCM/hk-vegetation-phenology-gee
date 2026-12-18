# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "geopandas>=0.14", "shapely>=2.0", "python-dotenv>=1.0", "earthengine-api>=0.1.400"]
# ///
"""GEE .env/proxy init, arbitrary-ROI UTM GridSpec derivation, and adaptive tiled computePixels downloader."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Optional

from dotenv import load_dotenv
import geopandas as gpd
import numpy as np
from shapely import contains_xy
from shapely.geometry import box

_PLACEHOLDER_PROJECT_ID = "your-gcp-project-id"


@dataclass(frozen=True)
class GeeSettings:
    """GEE runtime configuration."""

    project_id: str
    http_proxy: Optional[str] = None
    https_proxy: Optional[str] = None


def _find_env_file(env_path: Optional[Path] = None) -> Optional[Path]:
    if env_path is not None:
        return env_path
    cwd_env = Path.cwd() / ".env"
    if cwd_env.exists():
        return cwd_env
    for parent in Path(__file__).resolve().parents:
        cand = parent / ".env"
        if cand.exists():
            return cand
    return None


def load_settings(env_path: Optional[Path] = None) -> GeeSettings:
    """Load GEE_PROJECT_ID and optional proxy settings from .env / environment."""
    target_env = _find_env_file(env_path)
    if target_env is not None and target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    project_id = os.environ.get("GEE_PROJECT_ID", "").strip()
    http_proxy = os.environ.get("HTTP_PROXY", "").strip() or os.environ.get("http_proxy", "").strip() or None
    https_proxy = os.environ.get("HTTPS_PROXY", "").strip() or os.environ.get("https_proxy", "").strip() or None
    return GeeSettings(project_id=project_id, http_proxy=http_proxy, https_proxy=https_proxy)


def apply_proxy(settings: GeeSettings) -> None:
    """Inject proxy variables into os.environ before importing/calling earthengine-api."""
    if settings.http_proxy:
        os.environ["HTTP_PROXY"] = settings.http_proxy
        os.environ["http_proxy"] = settings.http_proxy
    if settings.https_proxy:
        os.environ["HTTPS_PROXY"] = settings.https_proxy
        os.environ["https_proxy"] = settings.https_proxy


def init_gee(
    authenticate: bool = False,
    project_id: Optional[str] = None,
    env_path: Optional[Path] = None,
) -> GeeSettings:
    """Load settings, apply proxy, validate project ID, and initialize GEE."""
    settings = load_settings(env_path)
    resolved_project = (project_id if project_id is not None else settings.project_id).strip()
    if not resolved_project or resolved_project == _PLACEHOLDER_PROJECT_ID:
        raise ValueError(
            "Invalid or missing GEE_PROJECT_ID. Set a real GCP Project ID in .env or pass --project-id."
        )

    effective = GeeSettings(
        project_id=resolved_project,
        http_proxy=settings.http_proxy,
        https_proxy=settings.https_proxy,
    )
    apply_proxy(effective)

    import ee

    if authenticate:
        ee.Authenticate()
    ee.Initialize(project=resolved_project)
    return effective


def derive_utm_epsg(lon: float, lat: float) -> str:
    """Derive UTM EPSG code (EPSG:326xx north / EPSG:327xx south) from WGS84 centroid."""
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    base = 32600 if lat >= 0.0 else 32700
    return f"EPSG:{base + zone}"


@dataclass(frozen=True)
class GridSpec:
    """North-up projected raster grid specification compatible with ee.data.computePixels."""

    crs_code: str
    scale: float
    x0: float
    y0: float
    width: int
    height: int
    bbox_wgs84: tuple[float, float, float, float]

    @classmethod
    def from_roi_geojson(
        cls,
        geojson_path: Path,
        scale: float = 60.0,
        pad_pixels: int = 2,
        crs_code: Optional[str] = None,
    ) -> "GridSpec":
        gdf = gpd.read_file(geojson_path)
        if gdf.empty:
            raise ValueError(f"Empty geometry file: {geojson_path}")
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=4326)
        elif gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)

        union_wgs = gdf.geometry.union_all()
        min_lon, min_lat, max_lon, max_lat = [float(v) for v in union_wgs.bounds]
        centroid = union_wgs.centroid
        resolved_crs = crs_code or derive_utm_epsg(float(centroid.x), float(centroid.y))

        utm_gdf = gdf.to_crs(resolved_crs)
        minx, miny, maxx, maxy = [float(v) for v in utm_gdf.total_bounds]
        sc = float(scale)
        pad = int(pad_pixels) * sc
        x0 = math.floor((minx - pad) / sc) * sc
        x1 = math.ceil((maxx + pad) / sc) * sc
        y0 = math.ceil((maxy + pad) / sc) * sc
        y1 = math.floor((miny - pad) / sc) * sc

        width = max(1, int(round((x1 - x0) / sc)))
        height = max(1, int(round((y0 - y1) / sc)))
        return cls(
            crs_code=resolved_crs,
            scale=sc,
            x0=x0,
            y0=y0,
            width=width,
            height=height,
            bbox_wgs84=(round(min_lon, 6), round(min_lat, 6), round(max_lon, 6), round(max_lat, 6)),
        )

    def coarsen(self, factor: int) -> "GridSpec":
        """Create an integer-aligned coarse GridSpec (e.g., 60m -> 240m for factor=4)."""
        f = int(factor)
        if f <= 1:
            return self
        return GridSpec(
            crs_code=self.crs_code,
            scale=self.scale * f,
            x0=self.x0,
            y0=self.y0,
            width=max(1, self.width // f),
            height=max(1, self.height // f),
            bbox_wgs84=self.bbox_wgs84,
        )

    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2D pixel-center (x_grid, y_grid) arrays in self.crs_code."""
        cols = np.arange(self.width, dtype=np.float64)
        rows = np.arange(self.height, dtype=np.float64)
        x_vec = self.x0 + (cols + 0.5) * self.scale
        y_vec = self.y0 - (rows + 0.5) * self.scale
        return np.meshgrid(x_vec, y_vec)

    def rasterize_roi_mask(self, geojson_path: Path) -> np.ndarray:
        """Rasterize ROI polygon onto this grid's pixel centers."""
        gdf = gpd.read_file(geojson_path)
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=4326)
        utm_geom = gdf.to_crs(self.crs_code).geometry.union_all()
        x_grid, y_grid = self.coordinates()
        return contains_xy(utm_geom, x_grid, y_grid)

    def tile_grids(self, nx: int, ny: int) -> list[tuple[int, int, dict[str, Any]]]:
        """Split this GridSpec into nx x ny computePixels tile descriptors."""
        x_splits = np.array_split(np.arange(self.width), nx)
        y_splits = np.array_split(np.arange(self.height), ny)
        tiles: list[tuple[int, int, dict[str, Any]]] = []
        for iy, ys in enumerate(y_splits):
            if len(ys) == 0:
                continue
            y_off = int(ys[0])
            th = int(len(ys))
            for ix, xs in enumerate(x_splits):
                if len(xs) == 0:
                    continue
                x_off = int(xs[0])
                tw = int(len(xs))
                tile_grid = {
                    "dimensions": {"width": tw, "height": th},
                    "affineTransform": {
                        "scaleX": float(self.scale),
                        "shearX": 0.0,
                        "translateX": self.x0 + x_off * float(self.scale),
                        "shearY": 0.0,
                        "scaleY": -float(self.scale),
                        "translateY": self.y0 - y_off * float(self.scale),
                    },
                    "crsCode": self.crs_code,
                }
                tiles.append((ix, iy, tile_grid))
        return tiles


def run_ee_with_retry(
    fn: Callable[[], Any],
    label: str,
    max_attempts: int = 5,
    base_wait: float = 5.0,
) -> Any:
    """Retry transient GEE 429 / concurrency / timeout errors with linear backoff."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            if "Too many concurrent" in msg or "429" in msg or "timed out" in msg.lower():
                wait_sec = base_wait * (attempt + 1)
                time.sleep(wait_sec)
            else:
                raise
    raise RuntimeError(f"{label} failed after {max_attempts} attempts.")


def fetch_ee_grid_tiled(
    image: Any,
    bands: list[str],
    grid_spec: GridSpec,
    nx: int = 2,
    ny: int = 2,
    max_workers: int = 4,
    compute_fn: Optional[Callable[[dict[str, Any]], bytes]] = None,
) -> dict[str, np.ndarray]:
    """Download multi-band GEE image concurrently via tiled computePixels with adaptive memory downgrade."""
    if compute_fn is None:
        import ee

        target_img = image.select(bands).toFloat()

        def _ee_compute(payload: dict[str, Any]) -> bytes:
            return ee.data.computePixels(payload)

        exec_compute = _ee_compute
    else:
        target_img = image
        exec_compute = compute_fn

    tiles = grid_spec.tile_grids(nx=nx, ny=ny)

    def _fetch_one(ix: int, iy: int, tile_grid: dict[str, Any]) -> tuple[int, int, np.ndarray]:
        last_exc: Exception | None = None
        for attempt in range(5):
            try:
                raw_bytes = exec_compute(
                    {"expression": target_img, "fileFormat": "NPY", "grid": tile_grid}
                )
                arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
                return iy, ix, arr
            except Exception as exc:
                last_exc = exc
                if "User memory limit exceeded" in str(exc):
                    raise
                time.sleep(0.1 if compute_fn is not None else 3.0 * (attempt + 1))
        raise RuntimeError(f"Tile ({iy},{ix}) failed for bands {bands}: {last_exc}")

    tile_map: dict[tuple[int, int], np.ndarray] = {}
    try:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(tiles))) as pool:
            for iy, ix, arr in pool.map(lambda t: _fetch_one(t[0], t[1], t[2]), tiles):
                tile_map[(iy, ix)] = arr
    except Exception as exc:
        if "User memory limit exceeded" in str(exc) and nx < 8:
            return fetch_ee_grid_tiled(
                image=image,
                bands=bands,
                grid_spec=grid_spec,
                nx=min(8, nx * 2),
                ny=ny,
                max_workers=max_workers,
                compute_fn=compute_fn,
            )
        raise

    used_iy = sorted({iy for _, iy, _ in tiles})
    used_ix = sorted({ix for ix, _, _ in tiles})
    rows_merged = [np.hstack([tile_map[(iy, ix)] for ix in used_ix]) for iy in used_iy]
    full_arr = np.vstack(rows_merged)

    out: dict[str, np.ndarray] = {}
    if full_arr.dtype.names:
        for b in bands:
            out[b] = full_arr[b].astype(np.float32)
    else:
        out[bands[0]] = full_arr.astype(np.float32)
    return out


def run_self_test() -> int:
    """Offline deterministic self-test for UTM derivation, coarsen alignment, tile stitching, and memory downgrade."""
    # 1. Placeholder project ID rejection
    old_pid = os.environ.get("GEE_PROJECT_ID")
    try:
        os.environ["GEE_PROJECT_ID"] = _PLACEHOLDER_PROJECT_ID
        try:
            init_gee()
            raise AssertionError("Expected ValueError for placeholder GEE_PROJECT_ID")
        except ValueError:
            pass
    finally:
        if old_pid is None:
            os.environ.pop("GEE_PROJECT_ID", None)
        else:
            os.environ["GEE_PROJECT_ID"] = old_pid

    # 2. Northern & Southern hemisphere UTM derivation
    assert derive_utm_epsg(10.025, 45.025) == "EPSG:32632"
    assert derive_utm_epsg(-58.38, -34.60) == "EPSG:32721"

    # 3. GridSpec from temporary GeoJSON + coarsen alignment + ROI rasterization
    with tempfile.TemporaryDirectory() as tmp:
        gj_path = Path(tmp) / "roi.geojson"
        gdf = gpd.GeoDataFrame(geometry=[box(10.0, 45.0, 10.04, 45.04)], crs="EPSG:4326")
        gdf.to_file(gj_path, driver="GeoJSON")
        gs = GridSpec.from_roi_geojson(gj_path, scale=100.0, pad_pixels=2)
        gs_coarse = gs.coarsen(4)
        assert gs_coarse.x0 == gs.x0 and gs_coarse.y0 == gs.y0
        assert gs_coarse.scale == 400.0
        assert gs_coarse.width == gs.width // 4
        roi_mask = gs.rasterize_roi_mask(gj_path)
        assert roi_mask.shape == (gs.height, gs.width) and roi_mask.any()

    # 4. Concurrent tile stitching + adaptive 2x2 -> 4x2 memory-limit downgrade
    synth_gs = GridSpec("EPSG:32632", 60.0, 500000.0, 5000000.0, width=20, height=12, bbox_wgs84=(9.0, 45.0, 9.1, 45.1))
    truth_a = np.arange(12 * 20, dtype=np.float32).reshape(12, 20)
    truth_b = truth_a * 0.5 + 10.0
    calls = {"n": 0}

    def _mock_compute(payload: dict[str, Any]) -> bytes:
        calls["n"] += 1
        g = payload["grid"]
        tw = int(g["dimensions"]["width"])
        th = int(g["dimensions"]["height"])
        # Force memory limit error on wide tiles (tw > 6) to trigger 2x2 -> 4x2 downgrade
        if tw > 6:
            raise RuntimeError("User memory limit exceeded")
        x_off = int(round((float(g["affineTransform"]["translateX"]) - synth_gs.x0) / synth_gs.scale))
        y_off = int(round((synth_gs.y0 - float(g["affineTransform"]["translateY"])) / synth_gs.scale))
        rec = np.empty((th, tw), dtype=[("A", "<f4"), ("B", "<f4")])
        rec["A"] = truth_a[y_off : y_off + th, x_off : x_off + tw]
        rec["B"] = truth_b[y_off : y_off + th, x_off : x_off + tw]
        buf = io.BytesIO()
        np.save(buf, rec, allow_pickle=False)
        return buf.getvalue()

    fetched = fetch_ee_grid_tiled(
        image=None, bands=["A", "B"], grid_spec=synth_gs, nx=2, ny=2, max_workers=2, compute_fn=_mock_compute
    )
    assert np.allclose(fetched["A"], truth_a) and np.allclose(fetched["B"], truth_b)
    assert calls["n"] > 4, "Expected adaptive subdivision retry calls"

    print(
        json.dumps(
            {
                "status": "PASS",
                "derived_crs": gs.crs_code,
                "fine_shape": [gs.height, gs.width],
                "coarse_shape": [gs_coarse.height, gs_coarse.width],
                "mock_compute_calls": calls["n"],
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GEE GridSpec inspector, auth tester, and tiled computePixels fetcher.")
    parser.add_argument("--inspect-grid", action="store_true", help="Derive GridSpec from --roi-geojson offline.")
    parser.add_argument("--test-auth", action="store_true", help="Test GEE initialization with .env/proxy.")
    parser.add_argument("--fetch-dem", action="store_true", help="Fetch SRTM elevation/slope/aspect grid via tiled computePixels.")
    parser.add_argument("--roi-geojson", type=Path, help="ROI GeoJSON/Shapefile path.")
    parser.add_argument("--scale", type=float, default=60.0, help="Target pixel size in meters (default: 60).")
    parser.add_argument("--crs", type=str, default=None, help="Optional CRS override (default: auto UTM).")
    parser.add_argument("--coarsen", type=int, default=1, help="Integer coarsen factor (default: 1).")
    parser.add_argument("--nx", type=int, default=2, help="Tile columns (default: 2).")
    parser.add_argument("--ny", type=int, default=2, help="Tile rows (default: 2).")
    parser.add_argument("--max-workers", type=int, default=4, help="Concurrent tile workers (default: 4).")
    parser.add_argument("--project-id", type=str, default=None, help="Optional GCP Project ID override.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env path.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON output for GridSpec.")
    parser.add_argument("--output-npz", type=Path, default=None, help="Optional NPZ output for fetched DEM arrays.")
    parser.add_argument("--execute", action="store_true", help="Execute live GEE calls (omit for dry-run preview).")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    if args.inspect_grid:
        if not args.roi_geojson:
            print("Error: --roi-geojson is required for --inspect-grid.", file=sys.stderr)
            return 2
        gs = GridSpec.from_roi_geojson(args.roi_geojson, scale=args.scale, crs_code=args.crs).coarsen(args.coarsen)
        payload = asdict(gs)
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps({"status": "OK", "grid_spec": payload}, ensure_ascii=False))
        return 0

    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN",
                    "message": "Pass --execute to run live GEE authentication or computePixels downloads.",
                    "test_auth": bool(args.test_auth),
                    "fetch_dem": bool(args.fetch_dem),
                },
                ensure_ascii=False,
            )
        )
        return 0

    settings = init_gee(project_id=args.project_id, env_path=args.env_file)
    if args.test_auth and not args.fetch_dem:
        import ee

        val = ee.Number(1).add(1).getInfo()
        print(json.dumps({"status": "OK", "project_id": settings.project_id, "ee_ping": val}, ensure_ascii=False))
        return 0

    if args.fetch_dem:
        if not args.roi_geojson or not args.output_npz:
            print("Error: --roi-geojson and --output-npz are required for --fetch-dem.", file=sys.stderr)
            return 2
        import ee

        gs = GridSpec.from_roi_geojson(args.roi_geojson, scale=args.scale, crs_code=args.crs).coarsen(args.coarsen)
        dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
        stack = ee.Image.cat(
            [
                dem.unmask(-9999.0).toFloat().rename("elev"),
                ee.Terrain.slope(dem).unmask(-9999.0).toFloat().rename("slope"),
                ee.Terrain.aspect(dem).unmask(-9999.0).toFloat().rename("aspect"),
            ]
        )
        fetched = fetch_ee_grid_tiled(stack, ["elev", "slope", "aspect"], gs, nx=args.nx, ny=args.ny, max_workers=args.max_workers)
        roi_mask = gs.rasterize_roi_mask(args.roi_geojson)
        args.output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output_npz, roi_mask=roi_mask, **fetched)
        print(json.dumps({"status": "OK", "output_npz": str(args.output_npz), "shape": [gs.height, gs.width]}, ensure_ascii=False))
        return 0

    print("Specify --inspect-grid, --test-auth, --fetch-dem, or --self-test.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
