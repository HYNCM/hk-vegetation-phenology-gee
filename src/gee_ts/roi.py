"""研究区边界加载与 ESA WorldCover 植被类型掩膜工具。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
from shapely.geometry import mapping

if TYPE_CHECKING:
    import ee

# ESA WorldCover 10m 自然植被类别编码映射
VEG_CLASS_MAP: dict[int, str] = {
    10: "forest",
    20: "shrub",
    30: "grass",
    95: "mangrove",
}

# 植被类别中文名称映射（用于图表与报表展示）
VEG_LABELS_ZH: dict[str, str] = {
    "all_veg": "全部自然植被",
    "forest": "林地 (Forest)",
    "shrub": "灌丛 (Shrubland)",
    "grass": "草地 (Grassland)",
    "mangrove": "红树林 (Mangrove)",
}

# 海拔带编码与中文名称映射
ELEV_CODE_MAP: dict[int, str] = {
    1: "elev_low",
    2: "elev_mid",
    3: "elev_high",
}
ELEV_LABELS_ZH: dict[str, str] = {
    "elev_low": "低海拔 (<150m)",
    "elev_mid": "中海拔 (150-350m)",
    "elev_high": "高海拔 (>350m)",
}

# 坡向带编码与中文名称映射（坡度 >= 5°）
ASPECT_CODE_MAP: dict[int, str] = {
    1: "aspect_south",
    2: "aspect_north",
    3: "aspect_ew",
    0: "aspect_flat",
}
ASPECT_LABELS_ZH: dict[str, str] = {
    "aspect_south": "阳坡 / 南坡 (135°-225°)",
    "aspect_north": "阴坡 / 北坡 (315°-45°)",
}


def load_roi_geometry(geojson_path: Path, simplify_tol: float = 0.0002) -> "ee.Geometry":
    """读取本地矢量边界文件并转换为 GEE Geometry 对象。

    Args:
        geojson_path: GeoJSON 或 Shapefile 文件路径。
        simplify_tol: 拓扑保持简化容差（单位：度），默认 0.0002 可大幅降低顶点数并保留 99.9%+ 面积。

    Returns:
        转换后的 ee.Geometry 对象。
    """
    import ee

    path = Path(geojson_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到研究区边界文件：{path}")

    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError(f"研究区边界文件为空：{path}")

    # 统一转换至 WGS84（EPSG:4326）并合并全部要素
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    merged_geom = gdf.geometry.union_all()
    if simplify_tol > 0:
        merged_geom = merged_geom.simplify(simplify_tol, preserve_topology=True)

    return ee.Geometry(mapping(merged_geom))


def build_worldcover_veg_image(roi: "ee.Geometry") -> tuple["ee.Image", "ee.Image"]:
    """构建研究区 ESA WorldCover v200 10m 植被分类图层与总植被二值掩膜。

    包含类别：10（林地）、20（灌丛）、30（草地）、95（红树林）。

    Returns:
        (landcover_veg_class, all_veg_mask) 元组：
        - landcover_veg_class: 仅保留自然植被像元的分类波段（波段名 "lc"）
        - all_veg_mask: 全部自然植被二值掩膜（1/0）
    """
    import ee

    lc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").clip(roi)
    all_veg_mask = lc.eq(10).Or(lc.eq(20)).Or(lc.eq(30)).Or(lc.eq(95))
    landcover_veg_class = lc.updateMask(all_veg_mask).rename("lc")
    return landcover_veg_class, all_veg_mask


def build_stable_veg_mask(
    roi: "ee.Geometry",
    start_year: int = 2019,
    end_year: int = 2026,
    min_veg_ratio: float = 0.85,
) -> tuple["ee.Image", "ee.Image"]:
    """结合 Dynamic World 多年众数与 WorldCover 构建多年稳定自然植被掩膜。

    剔除多年间发生过建设开发（built=6）、裸露/滑坡/火烧迹地（bare=7）或不稳定波动的像元。

    Args:
        roi: 研究区边界。
        start_year: 稳定性评估起始年份。
        end_year: 稳定性评估结束年份。
        min_veg_ratio: 有效观测年份中归属自然植被（trees/grass/flooded/shrub）的最低比例。

    Returns:
        (stable_lc_veg, stable_all_veg_mask) 元组。
    """
    import ee

    lc_wc, wc_mask = build_worldcover_veg_image(roi)
    dw_col = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(roi).select("label")

    veg_sum = ee.Image.constant(0).toFloat()
    disturb_sum = ee.Image.constant(0).toFloat()
    obs_sum = ee.Image.constant(0).toFloat()

    years = list(range(start_year, end_year + 1))
    for year in years:
        y_col = dw_col.filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        # 若该年无影像则记为缺失（-1），避免报错
        y_mode = ee.Image(
            ee.Algorithms.If(
                y_col.size().gt(0),
                y_col.mode().unmask(-1),
                ee.Image.constant(-1),
            )
        ).clip(roi)

        has_obs = y_mode.gte(0)
        is_veg = y_mode.eq(1).Or(y_mode.eq(2)).Or(y_mode.eq(3)).Or(y_mode.eq(5))
        is_disturb = y_mode.eq(6).Or(y_mode.eq(7))

        obs_sum = obs_sum.add(has_obs.toFloat())
        veg_sum = veg_sum.add(is_veg.toFloat())
        disturb_sum = disturb_sum.add(is_disturb.toFloat())

    veg_ratio = veg_sum.divide(obs_sum.max(1.0))
    min_obs_years = max(1, len(years) // 2)
    stable_dw_mask = (
        obs_sum.gte(min_obs_years)
        .And(veg_ratio.gte(min_veg_ratio))
        .And(disturb_sum.eq(0))
    )

    stable_all_veg_mask = wc_mask.And(stable_dw_mask)
    stable_lc_veg = lc_wc.updateMask(stable_all_veg_mask).rename("lc")
    return stable_lc_veg, stable_all_veg_mask


def compute_mask_retention_stats(
    roi: "ee.Geometry",
    start_year: int = 2019,
    end_year: int = 2026,
    scale: int = 50,
    min_veg_ratio: float = 0.85,
) -> dict[str, float | int]:
    """统计静态 WorldCover 掩膜与多年稳定植被掩膜的像元保留情况。"""
    import ee

    _, wc_mask = build_worldcover_veg_image(roi)
    _, stable_mask = build_stable_veg_mask(
        roi=roi,
        start_year=start_year,
        end_year=end_year,
        min_veg_ratio=min_veg_ratio,
    )

    stats = (
        ee.Image.cat([wc_mask.selfMask().rename("wc"), stable_mask.selfMask().rename("stable")])
        .reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=roi,
            scale=scale,
            maxPixels=1e9,
            bestEffort=True,
        )
        .getInfo()
    )
    wc_pixels = int(stats.get("wc", 0) or 0)
    stable_pixels = int(stats.get("stable", 0) or 0)
    removed_pixels = max(wc_pixels - stable_pixels, 0)
    retention_pct = round(stable_pixels / wc_pixels * 100.0, 2) if wc_pixels > 0 else 0.0

    return {
        "scale_m": scale,
        "start_year": start_year,
        "end_year": end_year,
        "min_veg_ratio": min_veg_ratio,
        "worldcover_veg_pixels": wc_pixels,
        "stable_veg_pixels": stable_pixels,
        "removed_pixels": removed_pixels,
        "retention_pct": retention_pct,
        "removed_pct": round(100.0 - retention_pct, 2),
    }


def build_topo_zones_image(roi: "ee.Geometry") -> "ee.Image":
    """基于 SRTM 30m DEM 构建组合地形分区波段 topo_code（elev_id * 10 + aspect_id）。

    海拔编码 elev_id：1(<150m)、2(150-350m)、3(>350m)。
    坡向编码 aspect_id：1(阳坡 135°-225°)、2(阴坡 315°-45°)、3(东西坡)、0(平地 <5°)。
    """
    import ee

    elev = ee.Image("USGS/SRTMGL1_003").select("elevation").clip(roi)
    slope = ee.Terrain.slope(elev)
    aspect = ee.Terrain.aspect(elev)

    elev_id = (
        ee.Image.constant(1)
        .where(elev.gte(150).And(elev.lte(350)), 2)
        .where(elev.gt(350), 3)
    )

    is_steep = slope.gte(5)
    is_south = is_steep.And(aspect.gte(135)).And(aspect.lte(225))
    is_north = is_steep.And(aspect.gte(315).Or(aspect.lte(45)))
    is_ew = is_steep.And(is_south.Not()).And(is_north.Not())

    aspect_id = (
        ee.Image.constant(0)
        .where(is_south, 1)
        .where(is_north, 2)
        .where(is_ew, 3)
    )

    return elev_id.multiply(10).add(aspect_id).rename("topo_code").toInt16()


def _load_hansen_gfc_image() -> "ee.Image":
    """加载最新版 Hansen 全球森林变化图层，按版本从新到旧回退。"""
    import ee

    candidates = [
        "UMD/hansen/global_forest_change_2025_v1_13",
        "UMD/hansen/global_forest_change_2024_v1_12",
        "UMD/hansen/global_forest_change_2023_v1_11",
    ]
    for asset_id in candidates:
        try:
            ee.data.getAsset(asset_id)
            return ee.Image(asset_id)
        except Exception:
            continue
    return ee.Image(candidates[0])


def _build_early_landsat_ndvi_image(roi: "ee.Geometry") -> "ee.Image":
    """构建 2000-2002 年（云洞区域用 2000-2003 兜底）Landsat 5/7 生长季中值 NDVI。"""
    import ee

    def _l57_ndvi(img: ee.Image) -> ee.Image:
        qa = img.select("QA_PIXEL")
        radsat = img.select("QA_RADSAT")
        # 剔除填充、膨胀云、卷云、云、云阴影、冰雪及辐射饱和像元
        clear = (
            qa.bitwiseAnd(1 << 0).eq(0)
            .And(qa.bitwiseAnd(1 << 1).eq(0))
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
            .And(qa.bitwiseAnd(1 << 5).eq(0))
            .And(radsat.eq(0))
        )
        red = img.select("SR_B3").multiply(0.0000275).add(-0.2)
        nir = img.select("SR_B4").multiply(0.0000275).add(-0.2)
        valid_sr = red.gt(0.0).And(red.lt(1.0)).And(nir.gt(0.0)).And(nir.lt(1.0))
        ndvi = nir.subtract(red).divide(nir.add(red).max(1e-5)).rename("NDVI")
        return ndvi.updateMask(clear.And(valid_sr)).toFloat().copyProperties(img, ["system:time_start"])

    l5 = ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterBounds(roi)
    l7 = ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").filterBounds(roi)
    merged = l5.merge(l7)

    # 先取 2000-2002 每年 5-10 月生长季合成，并用 2000-2003 兜底补全局部云洞
    col_00_02 = merged.filterDate("2000-01-01", "2003-01-01").filter(
        ee.Filter.calendarRange(5, 10, "month")
    ).map(_l57_ndvi)
    col_00_03 = merged.filterDate("2000-01-01", "2004-01-01").filter(
        ee.Filter.calendarRange(5, 10, "month")
    ).map(_l57_ndvi)

    ndvi_00_02 = col_00_02.median()
    ndvi_00_03 = col_00_03.median()
    return ndvi_00_02.unmask(ndvi_00_03).rename("early_ndvi").clip(roi)


def build_longterm_stable_veg_mask(
    roi: "ee.Geometry",
    start_year: int = 2000,
    end_year: int = 2025,
    min_dw_veg_ratio: float = 0.85,
) -> tuple["ee.Image", "ee.Image"]:
    """构建覆盖 2000-2025 全周期的五重锁定长期稳定自然植被掩膜。

    五重锁定条件：
    1) ESA WorldCover v200 基准自然植被（10 林地、20 灌丛、30 草地、95 红树林）；
    2) Hansen 全球森林变化（2001-2024 无森林损失 loss==0 且为有效陆地 datamask==1）；
    3) JRC 地表水发生率 < 20%（红树林 95 豁免潮间带水体剔除）；
    4) Dynamic World（2016-end_year）多年稳定无建设开发或裸露干扰；
    5) 2000-2002（兜底 2003）Landsat 5/7 生长季中值 NDVI >= 0.35（红树林 >= 0.25）。
    """
    import ee

    lc_wc, wc_mask = build_worldcover_veg_image(roi)

    # 条件 2：Hansen GFC 剔除 2001-2024 森林损毁/开发像元
    hansen = _load_hansen_gfc_image().clip(roi)
    no_forest_loss = (
        hansen.select("loss").unmask(0).eq(0)
        .And(hansen.select("datamask").unmask(1).eq(1))
    )

    # 条件 3：JRC 永久/高频率水体剔除（红树林豁免）
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").clip(roi)
    not_water = jrc.unmask(0).lt(20).Or(lc_wc.eq(95))

    # 条件 4：2016-2025 Dynamic World 无近期开发/裸地扰动
    dw_start = max(2016, start_year) if end_year >= 2016 else 2016
    dw_end = max(end_year, 2019)
    _, dw_stable_mask = build_stable_veg_mask(
        roi=roi,
        start_year=dw_start,
        end_year=dw_end,
        min_veg_ratio=min_dw_veg_ratio,
    )

    # 条件 5：2000-2002 年早期 Landsat 5/7 基线绿色植被锁定
    early_ndvi = _build_early_landsat_ndvi_image(roi)
    early_veg_ok = early_ndvi.gte(0.35).Or(lc_wc.eq(95).And(early_ndvi.gte(0.25)))

    longterm_all_veg_mask = (
        wc_mask
        .And(no_forest_loss)
        .And(not_water)
        .And(dw_stable_mask)
        .And(early_veg_ok)
    )
    longterm_lc_veg = lc_wc.updateMask(longterm_all_veg_mask).rename("lc")
    return longterm_lc_veg, longterm_all_veg_mask


def compute_longterm_mask_retention_stats(
    roi: "ee.Geometry",
    scale: int = 60,
    start_year: int = 2000,
    end_year: int = 2025,
) -> dict[str, float | int]:
    """在固定分辨率下统计静态 WorldCover、近期 DW 掩膜与 26 年五重长期稳定掩膜的像元保留与分项剔除比例。"""
    import ee

    lc_wc, wc_mask = build_worldcover_veg_image(roi)
    _, dw_mask_2019 = build_stable_veg_mask(roi, start_year=2019, end_year=end_year, min_veg_ratio=0.85)
    hansen = _load_hansen_gfc_image().clip(roi)
    no_loss = hansen.select("loss").unmask(0).eq(0).And(hansen.select("datamask").unmask(1).eq(1))
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").clip(roi)
    not_water = jrc.unmask(0).lt(20).Or(lc_wc.eq(95))
    early_ndvi = _build_early_landsat_ndvi_image(roi)
    early_ok = early_ndvi.gte(0.35).Or(lc_wc.eq(95).And(early_ndvi.gte(0.25)))
    _, longterm_mask = build_longterm_stable_veg_mask(roi, start_year=start_year, end_year=end_year)

    stack = ee.Image.cat(
        [
            wc_mask.selfMask().rename("wc"),
            dw_mask_2019.selfMask().rename("dw_2019_2025"),
            wc_mask.And(no_loss).selfMask().rename("wc_no_hansen_loss"),
            wc_mask.And(not_water).selfMask().rename("wc_not_water"),
            wc_mask.And(early_ok).selfMask().rename("wc_early_veg"),
            longterm_mask.selfMask().rename("longterm_2000_2025"),
        ]
    )
    stats = stack.reduceRegion(
        reducer=ee.Reducer.count(),
        geometry=roi,
        scale=scale,
        maxPixels=1e10,
        tileScale=8,
        bestEffort=False,
    ).getInfo()

    wc_pix = int(stats.get("wc", 0) or 0)
    dw_pix = int(stats.get("dw_2019_2025", 0) or 0)
    no_loss_pix = int(stats.get("wc_no_hansen_loss", 0) or 0)
    not_water_pix = int(stats.get("wc_not_water", 0) or 0)
    early_pix = int(stats.get("wc_early_veg", 0) or 0)
    lt_pix = int(stats.get("longterm_2000_2025", 0) or 0)

    def _pct(num: int) -> float:
        return round(num / wc_pix * 100.0, 2) if wc_pix > 0 else 0.0

    return {
        "scale_m": scale,
        "worldcover_pixels": wc_pix,
        "dw_2019_2025_pixels": dw_pix,
        "dw_retention_pct": _pct(dw_pix),
        "hansen_loss_removed_pct": round(100.0 - _pct(no_loss_pix), 2),
        "jrc_water_removed_pct": round(100.0 - _pct(not_water_pix), 2),
        "early_2000_nonveg_removed_pct": round(100.0 - _pct(early_pix), 2),
        "longterm_2000_2025_pixels": lt_pix,
        "longterm_retention_pct": _pct(lt_pix),
        "longterm_removed_pct": round(100.0 - _pct(lt_pix), 2),
    }
