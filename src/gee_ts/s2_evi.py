"""Sentinel-2 L2A Cloud Score+ 去云、EVI 计算与逐年区域时序提取模块。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd

from gee_ts.roi import (
    ASPECT_CODE_MAP,
    ELEV_CODE_MAP,
    VEG_CLASS_MAP,
    build_stable_veg_mask,
    build_topo_zones_image,
    build_worldcover_veg_image,
)

# 专家阶段多指数集合与中文标签
INDEX_LIST: list[str] = ["EVI", "kNDVI", "NDRE", "CIre"]
INDEX_LABELS_ZH: dict[str, str] = {
    "EVI": "EVI（增强型植被指数）",
    "kNDVI": "kNDVI（核归一化植被指数）",
    "NDRE": "NDRE（红边归一化指数）",
    "CIre": "CIre（红边叶绿素指数）",
}

if TYPE_CHECKING:
    import ee


def get_s2_sr_collection(
    roi: "ee.Geometry",
    start_date: str,
    end_date: str,
    cs_threshold: float = 0.60,
    cs_band: str = "cs_cdf",
) -> "ee.ImageCollection":
    """加载 Sentinel-2 L2A 影像并结合 Cloud Score+ 执行去云与 EVI 计算。

    Args:
        roi: 研究区几何边界。
        start_date: 起始日期（含），格式 YYYY-MM-DD。
        end_date: 结束日期（不含），格式 YYYY-MM-DD。
        cs_threshold: Cloud Score+ 晴空置信度阈值（0~1），推荐 0.55~0.65。
        cs_band: Cloud Score+ 质量波段，默认 "cs_cdf"。

    Returns:
        包含 "EVI" 单波段且保留 "system:time_start" 的 ee.ImageCollection。
    """
    import ee

    s2_sr = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    cs_plus = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )

    linked = s2_sr.linkCollection(cs_plus, [cs_band])

    def _mask_and_evi(image: ee.Image) -> ee.Image:
        clear_mask = image.select(cs_band).gte(cs_threshold)
        blue = image.select("B2").divide(10000.0)
        red = image.select("B4").divide(10000.0)
        nir = image.select("B8").divide(10000.0)

        # 标准 EVI 计算公式，对分母与物理范围做合理约束以剔除极端异常值
        evi = nir.subtract(red).divide(
            nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0)
        ).multiply(2.5).rename("EVI")

        valid_evi = evi.gte(-0.2).And(evi.lte(1.0))
        return (
            evi.updateMask(clear_mask)
            .updateMask(valid_evi)
            .toFloat()
            .copyProperties(image, ["system:time_start"])
        )

    return linked.map(_mask_and_evi)


def detect_s2_date_range(roi: "ee.Geometry") -> tuple[str, str]:
    """查询研究区内 COPERNICUS/S2_SR_HARMONIZED 最早与最晚可用日期。"""
    import ee

    col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(roi)
    min_ms = col.aggregate_min("system:time_start").getInfo()
    max_ms = col.aggregate_max("system:time_start").getInfo()

    if min_ms is None or max_ms is None:
        raise RuntimeError("在指定研究区内未检索到任何 COPERNICUS/S2_SR_HARMONIZED 影像。")

    start_str = datetime.fromtimestamp(min_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    # 结束日期加 1 天，确保 filterDate 闭区间涵盖最后一景影像
    end_str = (
        datetime.fromtimestamp(max_ms / 1000.0, tz=timezone.utc) + timedelta(days=1)
    ).strftime("%Y-%m-%d")
    return start_str, end_str


def _build_year_windows(
    year: int,
    composite_days: int,
    min_start_date: Optional[str] = None,
    max_end_date: Optional[str] = None,
) -> list[dict[str, str]]:
    """生成指定年份的固定步长合成时间窗口列表。"""
    year_start = datetime(year, 1, 1)
    year_end = datetime(year + 1, 1, 1)

    bound_start = datetime.strptime(min_start_date, "%Y-%m-%d") if min_start_date else year_start
    bound_end = datetime.strptime(max_end_date, "%Y-%m-%d") if max_end_date else year_end

    windows: list[dict[str, str]] = []
    cur = year_start
    while cur < year_end:
        nxt = min(cur + timedelta(days=composite_days), year_end)
        # 仅保留与有效起止日期有交集的窗口
        eff_start = max(cur, bound_start)
        eff_end = min(nxt, bound_end)
        if eff_start < eff_end:
            center = eff_start + (eff_end - eff_start) / 2
            windows.append(
                {
                    "start": eff_start.strftime("%Y-%m-%d"),
                    "end": eff_end.strftime("%Y-%m-%d"),
                    "center": center.strftime("%Y-%m-%d"),
                }
            )
        cur = nxt
    return windows


def extract_hk_evi_timeseries_by_year(
    roi: "ee.Geometry",
    start_year: int,
    end_year: int,
    composite_days: int = 16,
    scale: int = 30,
    cs_threshold: float = 0.60,
    min_start_date: Optional[str] = None,
    max_end_date: Optional[str] = None,
) -> pd.DataFrame:
    """按年份逐年提取研究区各自然植被类型的合成 EVI 时序数据。

    每期窗口内执行 Cloud Score+ 去云后中值合成，并按 ESA WorldCover v200
    自然植被类别（林地、灌丛、草地、红树林）分组统计均值与像元数，再加权得到 all_veg。
    """
    import ee

    lc_veg, all_veg_mask = build_worldcover_veg_image(roi)
    grouped_reducer = (
        ee.Reducer.mean()
        .combine(ee.Reducer.count(), sharedInputs=True)
        .group(groupField=1, groupName="lc")
    )

    records: list[dict] = []

    for year in range(start_year, end_year + 1):
        windows = _build_year_windows(
            year=year,
            composite_days=composite_days,
            min_start_date=min_start_date,
            max_end_date=max_end_date,
        )
        if not windows:
            continue

        year_start = windows[0]["start"]
        year_end = windows[-1]["end"]
        print(f"正在提取 {year} 年（{year_start} ~ {year_end}，共 {len(windows)} 个合成窗口）...")

        s2_year = get_s2_sr_collection(
            roi=roi,
            start_date=year_start,
            end_date=year_end,
            cs_threshold=cs_threshold,
        )

        # 按小批次提交，避免单次触发过多并发 reduceRegion 导致 GEE 429 限流
        batch_size = 4
        all_features: list[dict] = []
        for idx in range(0, len(windows), batch_size):
            win_batch = windows[idx : idx + batch_size]
            ee_windows = ee.List(win_batch)

            def _process_window(win_obj: ee.Dictionary) -> ee.Feature:
                win = ee.Dictionary(win_obj)
                w_start = win.getString("start")
                w_end = win.getString("end")
                w_center = win.getString("center")

                sub_col = s2_year.filterDate(w_start, w_end)
                img_count = sub_col.size()

                def _compute_stats() -> ee.Feature:
                    composite = (
                        sub_col.median()
                        .select("EVI")
                        .updateMask(all_veg_mask)
                        .addBands(lc_veg)
                    )
                    stats = composite.reduceRegion(
                        reducer=grouped_reducer,
                        geometry=roi,
                        scale=scale,
                        maxPixels=1e9,
                        tileScale=4,
                        bestEffort=True,
                    )
                    return ee.Feature(
                        None,
                        {
                            "empty": 0,
                            "period_start": w_start,
                            "period_end": w_end,
                            "center_date": w_center,
                            "image_count": img_count,
                            "groups": stats.get("groups"),
                        },
                    )

                return ee.Feature(
                    ee.Algorithms.If(
                        img_count.gt(0),
                        _compute_stats(),
                        ee.Feature(None, {"empty": 1}),
                    )
                )

            fc = ee.FeatureCollection(ee_windows.map(_process_window)).filter(ee.Filter.neq("empty", 1))
            batch_info = None
            for attempt in range(4):
                try:
                    batch_info = fc.getInfo()
                    break
                except ee.EEException as exc:
                    if "Too many concurrent" in str(exc) or "429" in str(exc):
                        wait_sec = 4 * (attempt + 1)
                        print(f"    [限流重试] {year} 年批次 {idx // batch_size + 1} 触发并发限制，等待 {wait_sec}s 重试...")
                        time.sleep(wait_sec)
                    else:
                        raise
            if batch_info is None:
                raise RuntimeError(f"{year} 年批次 {idx // batch_size + 1} 在多次重试后仍被 GEE 限流。")
            all_features.extend(batch_info.get("features", []))

        year_valid_rows = 0
        for feat in all_features:
            props = feat.get("properties", {})
            groups = props.get("groups") or []
            if not groups:
                continue

            center_dt = pd.to_datetime(props["center_date"])
            doy = int(center_dt.day_of_year)
            img_count = int(props.get("image_count", 0))

            weighted_sum = 0.0
            total_pixels = 0

            for g in groups:
                lc_code = int(g.get("lc", -1))
                veg_name = VEG_CLASS_MAP.get(lc_code)
                mean_val = g.get("mean")
                cnt_val = int(g.get("count", 0))
                if veg_name is None or mean_val is None or cnt_val <= 0:
                    continue

                records.append(
                    {
                        "date": center_dt,
                        "year": int(center_dt.year),
                        "doy": doy,
                        "period_start": props["period_start"],
                        "period_end": props["period_end"],
                        "veg_type": veg_name,
                        "evi": float(mean_val),
                        "valid_pixels": cnt_val,
                        "image_count": img_count,
                    }
                )
                weighted_sum += float(mean_val) * cnt_val
                total_pixels += cnt_val
                year_valid_rows += 1

            # 用各植被类型有效像元数加权计算全部自然植被综合 EVI
            if total_pixels > 0:
                records.append(
                    {
                        "date": center_dt,
                        "year": int(center_dt.year),
                        "doy": doy,
                        "period_start": props["period_start"],
                        "period_end": props["period_end"],
                        "veg_type": "all_veg",
                        "evi": float(weighted_sum / total_pixels),
                        "valid_pixels": total_pixels,
                        "image_count": img_count,
                    }
                )

        print(f"  -> {year} 年提取完成，获得 {year_valid_rows} 条分地类有效记录。")

    if not records:
        return pd.DataFrame(
            columns=[
                "date",
                "year",
                "doy",
                "period_start",
                "period_end",
                "veg_type",
                "evi",
                "valid_pixels",
                "image_count",
            ]
        )

    df = pd.DataFrame(records)
    df = df.sort_values(["veg_type", "date"]).reset_index(drop=True)
    return df


def get_s2_multi_index_collection(
    roi: "ee.Geometry",
    start_date: str,
    end_date: str,
    cs_threshold: float = 0.60,
    cs_band: str = "cs_cdf",
) -> "ee.ImageCollection":
    """加载 Sentinel-2 L2A 并计算去云后的 4 波段植被指数（EVI / kNDVI / NDRE / CIre）。"""
    import ee

    s2_sr = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    cs_plus = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )

    linked = s2_sr.linkCollection(cs_plus, [cs_band])

    def _compute_indices(image: ee.Image) -> ee.Image:
        clear_mask = image.select(cs_band).gte(cs_threshold)
        b2 = image.select("B2").divide(10000.0)
        b4 = image.select("B4").divide(10000.0)
        b5 = image.select("B5").divide(10000.0)
        b7 = image.select("B7").divide(10000.0)
        b8 = image.select("B8").divide(10000.0)

        evi = (
            b8.subtract(b4)
            .divide(b8.add(b4.multiply(6.0)).subtract(b2.multiply(7.5)).add(1.0))
            .multiply(2.5)
            .rename("EVI")
        )
        evi = evi.updateMask(clear_mask.And(evi.gte(-0.2)).And(evi.lte(1.0)))

        ndvi = b8.subtract(b4).divide(b8.add(b4).max(1e-5)).max(0.0)
        kndvi = ndvi.pow(2.0).tanh().rename("kNDVI")
        kndvi = kndvi.updateMask(clear_mask.And(kndvi.gte(0.0)).And(kndvi.lte(0.8)))

        ndre = b8.subtract(b5).divide(b8.add(b5).max(1e-5)).rename("NDRE")
        ndre = ndre.updateMask(clear_mask.And(ndre.gte(-0.2)).And(ndre.lte(1.0)))

        cire = b7.divide(b5.max(0.001)).subtract(1.0).rename("CIre")
        cire = cire.updateMask(clear_mask.And(b5.gt(0.001)).And(cire.gte(0.0)).And(cire.lte(8.0)))

        return (
            ee.Image.cat([evi, kndvi, ndre, cire])
            .toFloat()
            .copyProperties(image, ["system:time_start"])
        )

    return linked.map(_compute_indices)


def _aggregate_group_indices(groups: list[dict], key_field: str, code_mapper: dict[int, str]) -> dict[str, dict]:
    """按有效像元数加权合并同一分组代码下的多指数均值。"""
    acc: dict[str, dict] = {}
    for g in groups:
        code = int(g.get(key_field, -999))
        name = code_mapper.get(code)
        if name is None:
            continue

        if name not in acc:
            acc[name] = {
                "weighted_sums": {idx: 0.0 for idx in INDEX_LIST},
                "counts": {idx: 0 for idx in INDEX_LIST},
            }
        for idx in INDEX_LIST:
            m_val = g.get(f"{idx}_mean")
            c_val = int(g.get(f"{idx}_count", 0) or 0)
            if m_val is not None and c_val > 0:
                acc[name]["weighted_sums"][idx] += float(m_val) * c_val
                acc[name]["counts"][idx] += c_val

    out: dict[str, dict] = {}
    for name, payload in acc.items():
        row: dict[str, float | int | None] = {}
        max_cnt = 0
        for idx in INDEX_LIST:
            cnt = payload["counts"][idx]
            max_cnt = max(max_cnt, cnt)
            row[idx] = float(payload["weighted_sums"][idx] / cnt) if cnt > 0 else None
        row["valid_pixels"] = max_cnt
        if max_cnt > 0:
            out[name] = row
    return out


def extract_hk_multi_index_timeseries(
    roi: "ee.Geometry",
    start_year: int = 2019,
    end_year: int = 2026,
    composite_days: int = 16,
    scale: int = 50,
    cs_threshold: float = 0.60,
    max_end_date: Optional[str] = None,
    checkpoint_veg_csv: Optional[Path] = None,
    checkpoint_topo_csv: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """基于多年稳定自然植被掩膜提取 4 指数（EVI/kNDVI/NDRE/CIre）分植被与地形分层时序。

    支持按年增量落盘断点续传，每批 4 个窗口并内置 GEE 429 并发限流退避重试。
    """
    import ee

    stable_lc_veg, stable_all_veg_mask = build_stable_veg_mask(
        roi=roi,
        start_year=start_year,
        end_year=end_year,
    )
    topo_code_img = build_topo_zones_image(roi).updateMask(stable_all_veg_mask)

    base_reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True).forEach(INDEX_LIST)
    lc_reducer = base_reducer.group(groupField=len(INDEX_LIST), groupName="lc")
    topo_reducer = base_reducer.group(groupField=len(INDEX_LIST), groupName="topo_code")

    veg_records: list[dict] = []
    topo_records: list[dict] = []
    done_years: set[int] = set()

    if checkpoint_veg_csv and checkpoint_veg_csv.exists() and checkpoint_topo_csv and checkpoint_topo_csv.exists():
        prev_veg = pd.read_csv(checkpoint_veg_csv, parse_dates=["date"])
        prev_topo = pd.read_csv(checkpoint_topo_csv, parse_dates=["date"])
        if not prev_veg.empty and not prev_topo.empty:
            veg_records.extend(prev_veg.to_dict(orient="records"))
            topo_records.extend(prev_topo.to_dict(orient="records"))
            done_years = set(prev_veg["year"].dropna().astype(int).unique().tolist())
            print(f"检测到已完成年份缓存：{sorted(done_years)}，将跳过已提取年份。")

    for year in range(start_year, end_year + 1):
        if year in done_years:
            continue

        windows = _build_year_windows(
            year=year,
            composite_days=composite_days,
            max_end_date=max_end_date,
        )
        if not windows:
            continue

        year_start = windows[0]["start"]
        year_end = windows[-1]["end"]
        print(f"[多指数+地形] 正在提取 {year} 年（{year_start} ~ {year_end}，共 {len(windows)} 个窗口）...")

        s2_year = get_s2_multi_index_collection(
            roi=roi,
            start_date=year_start,
            end_date=year_end,
            cs_threshold=cs_threshold,
        )

        batch_size = 4
        all_features: list[dict] = []
        for idx in range(0, len(windows), batch_size):
            win_batch = windows[idx : idx + batch_size]
            ee_windows = ee.List(win_batch)

            def _process_window(win_obj: ee.Dictionary) -> ee.Feature:
                win = ee.Dictionary(win_obj)
                w_start = win.getString("start")
                w_end = win.getString("end")
                w_center = win.getString("center")

                sub_col = s2_year.filterDate(w_start, w_end)
                img_count = sub_col.size()

                def _compute_stats() -> ee.Feature:
                    median_idx = sub_col.median().select(INDEX_LIST).updateMask(stable_all_veg_mask)
                    lc_stats = median_idx.addBands(stable_lc_veg).reduceRegion(
                        reducer=lc_reducer,
                        geometry=roi,
                        scale=scale,
                        maxPixels=1e9,
                        tileScale=4,
                        bestEffort=True,
                    )
                    topo_stats = median_idx.addBands(topo_code_img).reduceRegion(
                        reducer=topo_reducer,
                        geometry=roi,
                        scale=scale,
                        maxPixels=1e9,
                        tileScale=4,
                        bestEffort=True,
                    )
                    return ee.Feature(
                        None,
                        {
                            "empty": 0,
                            "period_start": w_start,
                            "period_end": w_end,
                            "center_date": w_center,
                            "image_count": img_count,
                            "lc_groups": lc_stats.get("groups"),
                            "topo_groups": topo_stats.get("groups"),
                        },
                    )

                return ee.Feature(
                    ee.Algorithms.If(
                        img_count.gt(0),
                        _compute_stats(),
                        ee.Feature(None, {"empty": 1}),
                    )
                )

            fc = ee.FeatureCollection(ee_windows.map(_process_window)).filter(ee.Filter.neq("empty", 1))
            batch_info = None
            for attempt in range(4):
                try:
                    batch_info = fc.getInfo()
                    break
                except ee.EEException as exc:
                    if "Too many concurrent" in str(exc) or "429" in str(exc):
                        wait_sec = 5 * (attempt + 1)
                        print(f"    [限流重试] {year} 年批次 {idx // batch_size + 1} 等待 {wait_sec}s 重试...")
                        time.sleep(wait_sec)
                    else:
                        raise
            if batch_info is None:
                raise RuntimeError(f"{year} 年批次 {idx // batch_size + 1} 在多次重试后仍被 GEE 限流。")
            all_features.extend(batch_info.get("features", []))

        year_veg_cnt = 0
        for feat in all_features:
            props = feat.get("properties", {})
            center_dt = pd.to_datetime(props["center_date"])
            doy = int(center_dt.day_of_year)
            img_count = int(props.get("image_count", 0))
            base_meta = {
                "date": center_dt,
                "year": int(center_dt.year),
                "doy": doy,
                "period_start": props["period_start"],
                "period_end": props["period_end"],
                "image_count": img_count,
            }

            # 1. 解析植被分类统计，并加权合成 all_veg
            lc_groups = props.get("lc_groups") or []
            veg_agg = _aggregate_group_indices(lc_groups, "lc", VEG_CLASS_MAP)
            if veg_agg:
                all_w_sums = {ix: 0.0 for ix in INDEX_LIST}
                all_cnts = {ix: 0 for ix in INDEX_LIST}
                for veg_name, vals in veg_agg.items():
                    veg_records.append({**base_meta, "veg_type": veg_name, **vals})
                    year_veg_cnt += 1
                    vp = int(vals["valid_pixels"])
                    for ix in INDEX_LIST:
                        if vals[ix] is not None:
                            all_w_sums[ix] += float(vals[ix]) * vp
                            all_cnts[ix] += vp

                max_all_vp = max(all_cnts.values()) if all_cnts else 0
                if max_all_vp > 0:
                    all_row = {
                        ix: (float(all_w_sums[ix] / all_cnts[ix]) if all_cnts[ix] > 0 else None)
                        for ix in INDEX_LIST
                    }
                    all_row["valid_pixels"] = max_all_vp
                    veg_records.append({**base_meta, "veg_type": "all_veg", **all_row})

            # 2. 解析 topo_code 统计，分别聚合海拔带与南北坡向带
            topo_groups = props.get("topo_groups") or []
            if topo_groups:
                elev_groups = []
                aspect_groups = []
                for tg in topo_groups:
                    tcode = int(tg.get("topo_code", -1))
                    if tcode < 0:
                        continue
                    elev_id = tcode // 10
                    aspect_id = tcode % 10
                    elev_groups.append({**tg, "elev_id": elev_id})
                    if aspect_id in (1, 2):
                        aspect_groups.append({**tg, "aspect_id": aspect_id})

                for zone_name, vals in _aggregate_group_indices(elev_groups, "elev_id", ELEV_CODE_MAP).items():
                    topo_records.append({**base_meta, "group_kind": "elevation", "zone_name": zone_name, **vals})
                for zone_name, vals in _aggregate_group_indices(aspect_groups, "aspect_id", ASPECT_CODE_MAP).items():
                    topo_records.append({**base_meta, "group_kind": "aspect", "zone_name": zone_name, **vals})

        print(f"  -> {year} 年完成，新增 {year_veg_cnt} 条分植被记录。")

        # 每年增量保存 checkpoint，防止长任务中途受网络波动影响
        if checkpoint_veg_csv and veg_records:
            checkpoint_veg_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(veg_records).sort_values(["veg_type", "date"]).to_csv(
                checkpoint_veg_csv, index=False, encoding="utf-8-sig"
            )
        if checkpoint_topo_csv and topo_records:
            checkpoint_topo_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(topo_records).sort_values(["group_kind", "zone_name", "date"]).to_csv(
                checkpoint_topo_csv, index=False, encoding="utf-8-sig"
            )

    veg_df = (
        pd.DataFrame(veg_records).sort_values(["veg_type", "date"]).reset_index(drop=True)
        if veg_records
        else pd.DataFrame()
    )
    topo_df = (
        pd.DataFrame(topo_records).sort_values(["group_kind", "zone_name", "date"]).reset_index(drop=True)
        if topo_records
        else pd.DataFrame()
    )
    return veg_df, topo_df


def _run_gee_with_retry(ee_obj, label: str, max_attempts: int = 5):
    """对 GEE .getInfo() 请求执行带指数退避的 429/并发限流重试。"""
    import ee

    for attempt in range(max_attempts):
        try:
            return ee_obj.getInfo()
        except ee.EEException as exc:
            msg = str(exc)
            if "Too many concurrent" in msg or "429" in msg or "timed out" in msg.lower():
                wait_sec = 5 * (attempt + 1)
                print(f"    [限流/超时重试] {label} 等待 {wait_sec}s 后重试（第 {attempt + 1}/{max_attempts} 次）...")
                time.sleep(wait_sec)
            else:
                raise
    raise RuntimeError(f"{label} 在多次重试后仍无法完成 GEE 计算。")


def apply_scsc_topographic_correction(
    image: "ee.Image",
    dem: "ee.Image",
    bands: Optional[list[str]] = None,
    c_value: float = 0.25,
) -> "ee.Image":
    """基于 SRTM DEM 对 Sentinel-2 光学波段执行 SCS+C 地形辐射校正。

    仅对坡度 >= 5° 的山地像元生效；局部入射角余弦 cos(i) 下界钳位 0.15 以防悬崖过曝。
    """
    import ee

    target_bands = bands or ["B2", "B4", "B5", "B7", "B8"]
    slope_deg = ee.Terrain.slope(dem)
    aspect_rad = ee.Terrain.aspect(dem).multiply(math.pi / 180.0)
    slope_rad = slope_deg.multiply(math.pi / 180.0)

    sz_rad = ee.Number(image.get("MEAN_SOLAR_ZENITH_ANGLE")).multiply(math.pi / 180.0)
    sa_rad = ee.Number(image.get("MEAN_SOLAR_AZIMUTH_ANGLE")).multiply(math.pi / 180.0)

    cos_i = (
        slope_rad.cos()
        .multiply(sz_rad.cos())
        .add(slope_rad.sin().multiply(sz_rad.sin()).multiply(aspect_rad.subtract(sa_rad).cos()))
    ).max(0.15)

    factor = slope_rad.cos().multiply(sz_rad.cos()).add(c_value).divide(cos_i.add(c_value))
    eff_factor = ee.Image.constant(1.0).where(slope_deg.gte(5.0), factor)

    corrected = image.select(target_bands).multiply(eff_factor).toFloat()
    return ee.Image(
        image.addBands(corrected, overwrite=True).copyProperties(
            image, ["system:time_start", "SPACECRAFT_NAME", "MEAN_SOLAR_ZENITH_ANGLE", "MEAN_SOLAR_AZIMUTH_ANGLE"]
        )
    )


def get_s2_scsc_index_collection(
    roi: "ee.Geometry",
    start_date: str,
    end_date: str,
    cs_threshold: float = 0.60,
    cs_band: str = "cs_cdf",
    apply_scsc: bool = True,
    c_value: float = 0.25,
) -> "ee.ImageCollection":
    """加载 Sentinel-2 L2A，可选执行 SCS+C 地形校正后计算去云四波段植被指数。"""
    import ee

    s2_sr = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    cs_plus = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    linked = s2_sr.linkCollection(cs_plus, [cs_band])
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation").clip(roi.bounds().buffer(1000))

    def _process(image: ee.Image) -> ee.Image:
        work_img = (
            apply_scsc_topographic_correction(image, dem, c_value=c_value)
            if apply_scsc
            else image
        )
        clear_mask = work_img.select(cs_band).gte(cs_threshold)
        b2 = work_img.select("B2").divide(10000.0)
        b4 = work_img.select("B4").divide(10000.0)
        b5 = work_img.select("B5").divide(10000.0)
        b7 = work_img.select("B7").divide(10000.0)
        b8 = work_img.select("B8").divide(10000.0)

        evi = (
            b8.subtract(b4)
            .divide(b8.add(b4.multiply(6.0)).subtract(b2.multiply(7.5)).add(1.0))
            .multiply(2.5)
            .rename("EVI")
        )
        evi = evi.updateMask(clear_mask.And(evi.gte(-0.2)).And(evi.lte(1.0)))

        ndvi = b8.subtract(b4).divide(b8.add(b4).max(1e-5)).max(0.0)
        kndvi = ndvi.pow(2.0).tanh().rename("kNDVI")
        kndvi = kndvi.updateMask(clear_mask.And(kndvi.gte(0.0)).And(kndvi.lte(0.8)))

        ndre = b8.subtract(b5).divide(b8.add(b5).max(1e-5)).rename("NDRE")
        ndre = ndre.updateMask(clear_mask.And(ndre.gte(-0.2)).And(ndre.lte(1.0)))

        cire = b7.divide(b5.max(0.001)).subtract(1.0).rename("CIre")
        cire = cire.updateMask(clear_mask.And(b5.gt(0.001)).And(cire.gte(0.0)).And(cire.lte(8.0)))

        return (
            ee.Image.cat([evi, kndvi, ndre, cire])
            .toFloat()
            .copyProperties(image, ["system:time_start"])
        )

    return linked.map(_process)


def build_pixel_harmonic_phenology_image(
    s2_single_val_col: "ee.ImageCollection",
    year: int,
    index_name: str = "EVI",
    threshold: float = 0.20,
) -> "ee.Image":
    """在 GEE 云端基于单年去云指数集合（波段名 VAL）拟合 2 阶谐波并提取 8 波段逐像元物候。

    返回波段：SOS_doy, POS_doy, EOS_doy, LOS_days, Index_max, Index_amp, fit_R2, n_clear_obs。
    """
    import ee

    start_date = f"{year}-01-01"
    year_start_ms = ee.Date(start_date).millis()
    independents = ["constant", "cos1", "sin1", "cos2", "sin2"]

    def _add_harmonics(img: ee.Image) -> ee.Image:
        t_years = img.date().millis().subtract(year_start_ms).divide(365.25 * 86400.0 * 1000.0)
        omega = t_years.multiply(2.0 * math.pi)
        return (
            img.addBands(ee.Image.constant(1.0).rename("constant"))
            .addBands(ee.Image.constant(omega.cos()).rename("cos1"))
            .addBands(ee.Image.constant(omega.sin()).rename("sin1"))
            .addBands(ee.Image.constant(omega.multiply(2.0).cos()).rename("cos2"))
            .addBands(ee.Image.constant(omega.multiply(2.0).sin()).rename("sin2"))
            .toFloat()
        )

    harmonic_col = s2_single_val_col.map(_add_harmonics)
    regression = harmonic_col.select(independents + ["VAL"]).reduce(
        ee.Reducer.linearRegression(numX=5, numY=1)
    )
    coefs = regression.select("coefficients").arrayProject([0]).arrayFlatten([independents])

    fit_rmse = regression.select("residuals").arrayGet([0]).toFloat()
    obs_var = s2_single_val_col.reduce(ee.Reducer.variance()).toFloat()
    fit_r2 = (
        ee.Image.constant(1.0)
        .subtract(fit_rmse.pow(2.0).divide(obs_var.max(1e-6)))
        .clamp(0.0, 1.0)
        .toFloat()
        .rename("fit_R2")
    )
    n_clear_obs = s2_single_val_col.count().toFloat().rename("n_clear_obs")

    # 生成全年 37 期（每 10 天）谐波预测序列，兼顾光滑精度与云端计算效率
    doy_list = ee.List.sequence(1, 361, 10)
    min_clip = 0.0 if index_name == "CIre" else -0.2
    max_clip = 8.0 if index_name == "CIre" else 1.0

    def _predict_doy(doy_num) -> ee.Image:
        doy_ee = ee.Number(doy_num)
        omega = doy_ee.subtract(1).divide(365.0).multiply(2.0 * math.pi)
        pred = (
            coefs.select("constant")
            .add(coefs.select("cos1").multiply(omega.cos()))
            .add(coefs.select("sin1").multiply(omega.sin()))
            .add(coefs.select("cos2").multiply(omega.multiply(2.0).cos()))
            .add(coefs.select("sin2").multiply(omega.multiply(2.0).sin()))
            .clamp(min_clip, max_clip)
            .rename("VAL")
        )
        doy_band = ee.Image.constant(doy_ee).toFloat().rename("doy")
        neg_val = pred.multiply(-1.0).rename("neg_VAL")
        return pred.addBands(doy_band).addBands(neg_val).toFloat()

    fitted_col = ee.ImageCollection.fromImages(doy_list.map(_predict_doy))

    idx_max = fitted_col.select("VAL").max().rename("Index_max")
    idx_min_global = fitted_col.select("VAL").min()
    idx_amp = idx_max.subtract(idx_min_global).rename("Index_amp")
    pos_doy = fitted_col.qualityMosaic("VAL").select("doy").rename("POS_doy")

    # 分别提取峰值左右两侧谷底及其所在日期，消除元旦初冬季高值引发的 SOS=1.0 伪影
    left_col = fitted_col.map(lambda img: img.updateMask(img.select("doy").lte(pos_doy)))
    right_col = fitted_col.map(lambda img: img.updateMask(img.select("doy").gte(pos_doy)))

    left_min_img = left_col.qualityMosaic("neg_VAL")
    evi_min_left = left_min_img.select("VAL")
    min_left_doy = left_min_img.select("doy")

    right_min_img = right_col.qualityMosaic("neg_VAL")
    evi_min_right = right_min_img.select("VAL")
    min_right_doy = right_min_img.select("doy")

    thr_left = evi_min_left.add(idx_max.subtract(evi_min_left).multiply(threshold))
    thr_right = evi_min_right.add(idx_max.subtract(evi_min_right).multiply(threshold))

    before_pos_col = fitted_col.map(
        lambda img: img.select("doy").updateMask(
            img.select("VAL")
            .gte(thr_left)
            .And(img.select("doy").gte(min_left_doy))
            .And(img.select("doy").lte(pos_doy))
        )
    )
    after_pos_col = fitted_col.map(
        lambda img: img.select("doy").updateMask(
            img.select("VAL")
            .gte(thr_right)
            .And(img.select("doy").gte(pos_doy))
            .And(img.select("doy").lte(min_right_doy))
        )
    )

    sos_doy = before_pos_col.min().unmask(pos_doy).rename("SOS_doy")
    eos_doy = after_pos_col.max().unmask(pos_doy).rename("EOS_doy")
    los_days = eos_doy.subtract(sos_doy).rename("LOS_days")

    return ee.Image.cat(
        [sos_doy, pos_doy, eos_doy, los_days, idx_max, idx_amp, fit_r2, n_clear_obs]
    ).toFloat()


def extract_pixel_first_phenology_stats(
    roi: "ee.Geometry",
    start_year: int = 2019,
    end_year: int = 2025,
    index_name: str = "EVI",
    scale: int = 50,
    cs_threshold: float = 0.60,
    min_r2: float = 0.30,
    min_clear_obs: int = 12,
    apply_scsc: bool = False,
    checkpoint_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """像元级先行物候统计：先逐像元谐波拟合与质控过滤，再在固定分辨率下空间聚合。

    彻底消除区域平均时的“像元组成逐期漂移”，并禁用 bestEffort=True 确保空间尺度一致。
    """
    import ee

    stable_lc_veg, stable_all_veg_mask = build_stable_veg_mask(
        roi=roi,
        start_year=min(start_year, 2019),
        end_year=max(end_year, 2026),
    )

    # 先统计稳定植被总像元数（质控前分母）
    total_cnt_info = _run_gee_with_retry(
        stable_all_veg_mask.selfMask()
        .rename("tot")
        .reduceRegion(
            reducer=ee.Reducer.count(),
            geometry=roi,
            scale=scale,
            maxPixels=1e10,
            tileScale=8,
            bestEffort=False,
        ),
        label="像元级统计稳定植被基线总数",
    )
    total_stable_pixels = int(total_cnt_info.get("tot", 0) or 0)

    pheno_bands = ["SOS_doy", "POS_doy", "EOS_doy", "LOS_days", "Index_max", "Index_amp", "fit_R2", "n_clear_obs"]
    multi_reducer = (
        ee.Reducer.mean()
        .combine(ee.Reducer.median(), sharedInputs=True)
        .combine(ee.Reducer.percentile([25, 75]), sharedInputs=True)
        .combine(ee.Reducer.count(), sharedInputs=True)
        .forEach(pheno_bands)
    )
    lc_reducer = multi_reducer.group(groupField=len(pheno_bands), groupName="lc")

    records: list[dict] = []
    done_years: set[int] = set()
    if checkpoint_csv and checkpoint_csv.exists():
        prev_df = pd.read_csv(checkpoint_csv)
        if not prev_df.empty:
            records.extend(prev_df.to_dict(orient="records"))
            done_years = set(prev_df["year"].dropna().astype(int).unique().tolist())
            print(f"[像元先行] 检测到已完成年份缓存：{sorted(done_years)}，将跳过。")

    for year in range(start_year, end_year + 1):
        if year in done_years:
            continue
        print(f"[像元先行] 正在计算 {year} 年（scale={scale}m, R²>={min_r2}, obs>={min_clear_obs}, scsc={apply_scsc}）...")

        s2_idx = get_s2_scsc_index_collection(
            roi=roi,
            start_date=f"{year}-01-01",
            end_date=f"{year + 1}-01-01",
            cs_threshold=cs_threshold,
            apply_scsc=apply_scsc,
        ).select([index_name], ["VAL"])

        pheno_img = build_pixel_harmonic_phenology_image(s2_idx, year=year, index_name=index_name)
        qc_mask = (
            stable_all_veg_mask.And(pheno_img.select("fit_R2").gte(min_r2))
            .And(pheno_img.select("n_clear_obs").gte(min_clear_obs))
        )
        pheno_qc = pheno_img.updateMask(qc_mask).clip(roi)

        all_stats = _run_gee_with_retry(
            pheno_qc.reduceRegion(
                reducer=multi_reducer,
                geometry=roi,
                scale=scale,
                maxPixels=1e10,
                tileScale=8,
                bestEffort=False,
            ),
            label=f"像元先行 {year} 年全植被统计",
        )
        lc_stats = _run_gee_with_retry(
            pheno_qc.addBands(stable_lc_veg).reduceRegion(
                reducer=lc_reducer,
                geometry=roi,
                scale=scale,
                maxPixels=1e10,
                tileScale=8,
                bestEffort=False,
            ),
            label=f"像元先行 {year} 年分地类统计",
        )

        # 解析全植被记录
        all_cnt = int(all_stats.get("SOS_doy_count", 0) or 0)
        qc_ret_pct = round(all_cnt / total_stable_pixels * 100.0, 2) if total_stable_pixels > 0 else 0.0
        if all_cnt > 0:
            row_all = {
                "year": year,
                "index_name": index_name,
                "veg_type": "all_veg",
                "valid_pixels": all_cnt,
                "total_stable_pixels": total_stable_pixels,
                "qc_retention_pct": qc_ret_pct,
                "is_complete_year": True,
            }
            for b in pheno_bands:
                row_all[f"{b}_mean"] = all_stats.get(f"{b}_mean")
                row_all[f"{b}_median"] = all_stats.get(f"{b}_median")
                row_all[f"{b}_p25"] = all_stats.get(f"{b}_p25")
                row_all[f"{b}_p75"] = all_stats.get(f"{b}_p75")
            records.append(row_all)

        # 解析分地类记录
        for g in lc_stats.get("groups") or []:
            veg_name = VEG_CLASS_MAP.get(int(g.get("lc", -1)))
            cnt = int(g.get("SOS_doy_count", 0) or 0)
            if veg_name is None or cnt <= 0:
                continue
            row_v = {
                "year": year,
                "index_name": index_name,
                "veg_type": veg_name,
                "valid_pixels": cnt,
                "total_stable_pixels": total_stable_pixels,
                "qc_retention_pct": np.nan,
                "is_complete_year": True,
            }
            for b in pheno_bands:
                row_v[f"{b}_mean"] = g.get(f"{b}_mean")
                row_v[f"{b}_median"] = g.get(f"{b}_median")
                row_v[f"{b}_p25"] = g.get(f"{b}_p25")
                row_v[f"{b}_p75"] = g.get(f"{b}_p75")
            records.append(row_v)

        print(f"  -> {year} 年像元先行统计完成：全稳定植被有效像元 {all_cnt}/{total_stable_pixels}（质控保留率 {qc_ret_pct}%）。")

        if checkpoint_csv and records:
            checkpoint_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).sort_values(["veg_type", "year"]).to_csv(
                checkpoint_csv, index=False, encoding="utf-8-sig"
            )

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(["veg_type", "year"]).reset_index(drop=True)


def extract_spacecraft_calibration_check(
    roi: "ee.Geometry",
    start_year: int = 2019,
    end_year: int = 2026,
    scale: int = 50,
    cs_threshold: float = 0.60,
    checkpoint_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """按 Sentinel-2 卫星平台（S2A/S2B/S2C）逐年检验香港稳定植被 EVI 跨星定标偏差与单星趋势。"""
    import ee

    _, stable_mask = build_stable_veg_mask(roi, min(start_year, 2019), max(end_year, 2026))
    spacecrafts = ["Sentinel-2A", "Sentinel-2B", "Sentinel-2C"]

    records: list[dict] = []
    done_years: set[int] = set()
    if checkpoint_csv and checkpoint_csv.exists():
        prev_df = pd.read_csv(checkpoint_csv)
        if not prev_df.empty:
            records.extend(prev_df.to_dict(orient="records"))
            done_years = set(prev_df["year"].dropna().astype(int).unique().tolist())
            print(f"[跨星定标] 检测到已完成年份缓存：{sorted(done_years)}，将跳过。")

    for year in range(start_year, end_year + 1):
        if year in done_years:
            continue
        print(f"[跨星定标] 正在检验 {year} 年各颗 Sentinel-2 卫星响应...")

        s2_sr = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(roi)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        )
        cs_plus = (
            ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
            .filterBounds(roi)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        )
        linked = s2_sr.linkCollection(cs_plus, ["cs_cdf"])

        def _calc_evi(image: ee.Image) -> ee.Image:
            clear_mask = image.select("cs_cdf").gte(cs_threshold)
            b2 = image.select("B2").divide(10000.0)
            b4 = image.select("B4").divide(10000.0)
            b8 = image.select("B8").divide(10000.0)
            evi = (
                b8.subtract(b4)
                .divide(b8.add(b4.multiply(6.0)).subtract(b2.multiply(7.5)).add(1.0))
                .multiply(2.5)
                .rename("EVI")
            )
            return (
                evi.updateMask(clear_mask.And(evi.gte(-0.2)).And(evi.lte(1.0)))
                .toFloat()
                .copyProperties(image, ["system:time_start", "SPACECRAFT_NAME"])
            )

        evi_col = linked.map(_calc_evi)
        hist = _run_gee_with_retry(
            evi_col.aggregate_histogram("SPACECRAFT_NAME"),
            label=f"查询 {year} 年卫星列表",
        ) or {}

        for sc in spacecrafts:
            sc_count = int(hist.get(sc, 0) or 0)
            if sc_count == 0:
                continue

            sub_sc = evi_col.filter(ee.Filter.eq("SPACECRAFT_NAME", sc))
            sub_summer = sub_sc.filterDate(f"{year}-06-01", f"{year}-10-01")
            summer_cnt = int(_run_gee_with_retry(sub_summer.size(), label=f"{year} {sc} 夏季景数") or 0)

            p90_img = (
                sub_sc.reduce(ee.Reducer.percentile([90]))
                .rename("p90_evi")
                .updateMask(stable_mask)
            )
            p90_stats = _run_gee_with_retry(
                p90_img.reduceRegion(
                    reducer=ee.Reducer.median().combine(ee.Reducer.mean(), sharedInputs=True).combine(ee.Reducer.count(), sharedInputs=True),
                    geometry=roi,
                    scale=scale,
                    maxPixels=1e10,
                    tileScale=8,
                    bestEffort=False,
                ),
                label=f"{year} {sc} p90 统计",
            )

            summer_med = np.nan
            if summer_cnt > 0:
                sum_img = sub_summer.median().select("EVI").updateMask(stable_mask)
                sum_stats = _run_gee_with_retry(
                    sum_img.reduceRegion(
                        reducer=ee.Reducer.median(),
                        geometry=roi,
                        scale=scale,
                        maxPixels=1e10,
                        tileScale=8,
                        bestEffort=False,
                    ),
                    label=f"{year} {sc} 夏季中值统计",
                )
                if sum_stats.get("EVI") is not None:
                    summer_med = float(sum_stats["EVI"])

            records.append(
                {
                    "year": year,
                    "spacecraft": sc,
                    "scene_count": sc_count,
                    "summer_scene_count": summer_cnt,
                    "p90_evi_median": round(float(p90_stats["p90_evi_median"]), 5) if p90_stats.get("p90_evi_median") is not None else np.nan,
                    "p90_evi_mean": round(float(p90_stats["p90_evi_mean"]), 5) if p90_stats.get("p90_evi_mean") is not None else np.nan,
                    "summer_median_evi": round(summer_med, 5) if not np.isnan(summer_med) else np.nan,
                    "valid_pixels": int(p90_stats.get("p90_evi_count", 0) or 0),
                }
            )

        if checkpoint_csv and records:
            checkpoint_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).sort_values(["year", "spacecraft"]).to_csv(
                checkpoint_csv, index=False, encoding="utf-8-sig"
            )

    return pd.DataFrame(records).sort_values(["year", "spacecraft"]).reset_index(drop=True) if records else pd.DataFrame()


def extract_landsat_modis_validation(
    roi: "ee.Geometry",
    start_year: int = 2019,
    end_year: int = 2025,
    checkpoint_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """提取独立卫星传感器数据（Landsat 8/9 C2 L2、MODIS MOD13Q1 与 MCD12Q2 物候产品）进行交叉验证。"""
    import ee

    _, stable_mask = build_stable_veg_mask(roi, min(start_year, 2019), max(end_year, 2026))
    records: list[dict] = []
    done_years: set[int] = set()
    if checkpoint_csv and checkpoint_csv.exists():
        prev_df = pd.read_csv(checkpoint_csv)
        if not prev_df.empty:
            records.extend(prev_df.to_dict(orient="records"))
            done_years = set(prev_df["year"].dropna().astype(int).unique().tolist())
            print(f"[多源验证] 检测到已完成年份缓存：{sorted(done_years)}，将跳过。")

    def _mask_and_evi_landsat(img: ee.Image) -> ee.Image:
        qa = img.select("QA_PIXEL")
        # 剔除 bit 1(膨胀云), bit 2(卷云), bit 3(云), bit 4(云阴影), bit 5(雪)
        clear = (
            qa.bitwiseAnd(1 << 1).eq(0)
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0))
        )
        blue = img.select("SR_B2").multiply(0.0000275).add(-0.2)
        red = img.select("SR_B4").multiply(0.0000275).add(-0.2)
        nir = img.select("SR_B5").multiply(0.0000275).add(-0.2)
        evi = (
            nir.subtract(red)
            .divide(nir.add(red.multiply(6.0)).subtract(blue.multiply(7.5)).add(1.0))
            .multiply(2.5)
            .rename("EVI")
        )
        return evi.updateMask(clear.And(evi.gte(-0.2)).And(evi.lte(1.0))).toFloat().copyProperties(
            img, ["system:time_start"]
        )

    def _mask_mod13q1(img: ee.Image) -> ee.Image:
        qa_ok = img.select("SummaryQA").lte(1)
        evi = img.select("EVI").multiply(0.0001).rename("EVI")
        return evi.updateMask(qa_ok.And(evi.gte(-0.2)).And(evi.lte(1.0))).toFloat().copyProperties(
            img, ["system:time_start"]
        )

    for year in range(start_year, end_year + 1):
        if year in done_years:
            continue
        print(f"[多源验证] 正在提取 {year} 年 Landsat 8/9 + MODIS MOD13Q1 + MCD12Q2...")

        # 1. Landsat 8/9 C2 L2
        l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(roi).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(roi).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        l_col = l8.merge(l9).map(_mask_and_evi_landsat)
        l_summer = l_col.filterDate(f"{year}-05-01", f"{year}-10-01")

        l_p90_val = np.nan
        l_sum_val = np.nan
        l_cnt = int(_run_gee_with_retry(l_col.size(), label=f"{year} Landsat 景数") or 0)
        if l_cnt > 0:
            l_p90_stat = _run_gee_with_retry(
                l_col.reduce(ee.Reducer.percentile([90])).rename("EVI_p90").updateMask(stable_mask).reduceRegion(
                    reducer=ee.Reducer.median(),
                    geometry=roi,
                    scale=60,
                    maxPixels=1e10,
                    tileScale=8,
                    bestEffort=False,
                ),
                label=f"{year} Landsat p90",
            )
            if l_p90_stat.get("EVI_p90") is not None:
                l_p90_val = float(l_p90_stat["EVI_p90"])
            if int(_run_gee_with_retry(l_summer.size(), label=f"{year} Landsat 夏季景数") or 0) > 0:
                l_sum_stat = _run_gee_with_retry(
                    l_summer.median().updateMask(stable_mask).reduceRegion(
                        reducer=ee.Reducer.median(),
                        geometry=roi,
                        scale=60,
                        maxPixels=1e10,
                        tileScale=8,
                        bestEffort=False,
                    ),
                    label=f"{year} Landsat 夏季中值",
                )
                if l_sum_stat.get("EVI") is not None:
                    l_sum_val = float(l_sum_stat["EVI"])

        # 2. MODIS MOD13Q1 (250m)
        m13_col = (
            ee.ImageCollection("MODIS/061/MOD13Q1")
            .filterBounds(roi)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
            .map(_mask_mod13q1)
        )
        m13_p90_val = np.nan
        m13_sum_val = np.nan
        m13_sum_col = m13_col.filterDate(f"{year}-05-01", f"{year}-10-01")
        if int(_run_gee_with_retry(m13_col.size(), label=f"{year} MOD13Q1 期数") or 0) > 0:
            m13_p90_stat = _run_gee_with_retry(
                m13_col.reduce(ee.Reducer.percentile([90])).rename("EVI_p90").updateMask(stable_mask).reduceRegion(
                    reducer=ee.Reducer.median(),
                    geometry=roi,
                    scale=250,
                    maxPixels=1e9,
                    bestEffort=False,
                ),
                label=f"{year} MOD13Q1 p90",
            )
            if m13_p90_stat.get("EVI_p90") is not None:
                m13_p90_val = float(m13_p90_stat["EVI_p90"])
            if int(_run_gee_with_retry(m13_sum_col.size(), label=f"{year} MOD13Q1 夏季期数") or 0) > 0:
                m13_sum_stat = _run_gee_with_retry(
                    m13_sum_col.median().updateMask(stable_mask).reduceRegion(
                        reducer=ee.Reducer.median(),
                        geometry=roi,
                        scale=250,
                        maxPixels=1e9,
                        bestEffort=False,
                    ),
                    label=f"{year} MOD13Q1 夏季中值",
                )
                if m13_sum_stat.get("EVI") is not None:
                    m13_sum_val = float(m13_sum_stat["EVI"])

        # 3. MODIS MCD12Q2 (500m 全球物候产品)
        mcd_col = (
            ee.ImageCollection("MODIS/061/MCD12Q2")
            .filterBounds(roi)
            .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        )
        mcd_greenup, mcd_peak, mcd_dormancy, mcd_amp = np.nan, np.nan, np.nan, np.nan
        if int(_run_gee_with_retry(mcd_col.size(), label=f"{year} MCD12Q2 期数") or 0) > 0:
            mcd_img = mcd_col.first().updateMask(stable_mask)
            days_1970_jan1 = (datetime(year, 1, 1) - datetime(1970, 1, 1)).days
            mcd_stats = _run_gee_with_retry(
                mcd_img.select(["Greenup_1", "Peak_1", "Dormancy_1", "EVI_Amplitude_1"]).reduceRegion(
                    reducer=ee.Reducer.median(),
                    geometry=roi,
                    scale=500,
                    maxPixels=1e9,
                    bestEffort=False,
                ),
                label=f"{year} MCD12Q2 物候统计",
            )
            if mcd_stats.get("Greenup_1") is not None:
                mcd_greenup = round(float(mcd_stats["Greenup_1"]) - days_1970_jan1 + 1.0, 1)
            if mcd_stats.get("Peak_1") is not None:
                mcd_peak = round(float(mcd_stats["Peak_1"]) - days_1970_jan1 + 1.0, 1)
            if mcd_stats.get("Dormancy_1") is not None:
                mcd_dormancy = round(float(mcd_stats["Dormancy_1"]) - days_1970_jan1 + 1.0, 1)
            if mcd_stats.get("EVI_Amplitude_1") is not None:
                mcd_amp = round(float(mcd_stats["EVI_Amplitude_1"]) * 0.0001, 5)

        records.append(
            {
                "year": year,
                "landsat_scenes": l_cnt,
                "landsat_p90_evi": round(l_p90_val, 5) if not np.isnan(l_p90_val) else np.nan,
                "landsat_summer_evi": round(l_sum_val, 5) if not np.isnan(l_sum_val) else np.nan,
                "modis_p90_evi": round(m13_p90_val, 5) if not np.isnan(m13_p90_val) else np.nan,
                "modis_summer_evi": round(m13_sum_val, 5) if not np.isnan(m13_sum_val) else np.nan,
                "mcd12q2_greenup_doy": mcd_greenup,
                "mcd12q2_peak_doy": mcd_peak,
                "mcd12q2_dormancy_doy": mcd_dormancy,
                "mcd12q2_evi_amp": mcd_amp,
            }
        )
        print(f"  -> {year} 年多源验证完成：Landsat p90={l_p90_val:.4f} | MOD13Q1 p90={m13_p90_val:.4f} | MCD12Q2 Greenup={mcd_greenup}")

        if checkpoint_csv and records:
            checkpoint_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).sort_values("year").to_csv(
                checkpoint_csv, index=False, encoding="utf-8-sig"
            )

    return pd.DataFrame(records).sort_values("year").reset_index(drop=True) if records else pd.DataFrame()


def extract_forest_topo_scsc_comparison(
    roi: "ee.Geometry",
    year: int = 2024,
    scale: int = 50,
    cs_threshold: float = 0.60,
    checkpoint_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """严格限定在稳定林地 (forest) 内部，对比 SCS+C 地形校正前后的海拔梯度与阴阳坡效应。"""
    import ee

    if checkpoint_csv and checkpoint_csv.exists():
        prev = pd.read_csv(checkpoint_csv)
        if not prev.empty:
            print(f"[纯林地地形校正对比] 直接加载缓存：{checkpoint_csv}")
            return prev

    stable_lc_veg, stable_all_veg = build_stable_veg_mask(roi, 2019, 2026)
    forest_mask = stable_all_veg.And(stable_lc_veg.eq(10))
    topo_code_img = build_topo_zones_image(roi).updateMask(forest_mask)

    # 同时构造仅坡度 >= 10° 的陡坡林地南北坡分组（用于更锐利检验地形阴影效应）
    elev = ee.Image("USGS/SRTMGL1_003").select("elevation").clip(roi)
    slope = ee.Terrain.slope(elev)
    aspect = ee.Terrain.aspect(elev)
    steep_south = forest_mask.And(slope.gte(10)).And(aspect.gte(135)).And(aspect.lte(225))
    steep_north = forest_mask.And(slope.gte(10)).And(aspect.gte(315).Or(aspect.lte(45)))
    steep_aspect_band = (
        ee.Image.constant(0)
        .where(steep_south, 1)
        .where(steep_north, 2)
        .updateMask(steep_south.Or(steep_north))
        .rename("steep_aspect")
        .toInt16()
    )

    records: list[dict] = []
    for corr_label, use_scsc in [("未校正 (Raw)", False), ("SCS+C 地形校正", True)]:
        print(f"[纯林地地形对比] 正在提取 {year} 年 {corr_label} 林地海拔与南北坡指标...")
        s2_col = get_s2_scsc_index_collection(
            roi=roi,
            start_date=f"{year}-01-01",
            end_date=f"{year + 1}-01-01",
            cs_threshold=cs_threshold,
            apply_scsc=use_scsc,
        ).select(["EVI"], ["VAL"])

        winter_img = s2_col.filter(
            ee.Filter.Or(
                ee.Filter.date(f"{year}-01-01", f"{year}-03-01"),
                ee.Filter.date(f"{year}-12-01", f"{year + 1}-01-01"),
            )
        ).median().rename("winter_EVI")
        summer_img = s2_col.filterDate(f"{year}-06-01", f"{year}-09-01").median().rename("summer_EVI")
        pheno_img = build_pixel_harmonic_phenology_image(s2_col, year=year, index_name="EVI")
        pheno_qc = pheno_img.updateMask(pheno_img.select("fit_R2").gte(0.30).And(pheno_img.select("n_clear_obs").gte(12)))

        stack = ee.Image.cat(
            [
                winter_img,
                summer_img,
                pheno_qc.select(["SOS_doy", "EOS_doy", "LOS_days", "Index_max"]),
            ]
        ).updateMask(forest_mask)
        stat_bands = ["winter_EVI", "summer_EVI", "SOS_doy", "EOS_doy", "LOS_days", "Index_max"]
        base_red = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True).forEach(stat_bands)

        # 1. 海拔带统计（纯林地内）
        elev_only = topo_code_img.divide(10).floor().toInt16().rename("elev_id")
        elev_res = _run_gee_with_retry(
            stack.addBands(elev_only).reduceRegion(
                reducer=base_red.group(groupField=len(stat_bands), groupName="elev_id"),
                geometry=roi,
                scale=scale,
                maxPixels=1e10,
                tileScale=8,
                bestEffort=False,
            ),
            label=f"纯林地 {corr_label} 海拔统计",
        )
        for g in elev_res.get("groups") or []:
            zname = ELEV_CODE_MAP.get(int(g.get("elev_id", -1)))
            if zname is None:
                continue
            records.append(
                {
                    "year": year,
                    "correction": corr_label,
                    "group_kind": "elevation",
                    "zone_name": zname,
                    "valid_pixels": int(g.get("SOS_doy_count", 0) or 0),
                    **{b: round(float(g[f"{b}_mean"]), 4) if g.get(f"{b}_mean") is not None else np.nan for b in stat_bands},
                }
            )

        # 2. 陡坡南北坡统计（纯林地且坡度 >= 10°）
        asp_res = _run_gee_with_retry(
            stack.addBands(steep_aspect_band).reduceRegion(
                reducer=base_red.group(groupField=len(stat_bands), groupName="steep_aspect"),
                geometry=roi,
                scale=scale,
                maxPixels=1e10,
                tileScale=8,
                bestEffort=False,
            ),
            label=f"纯林地 {corr_label} 南北坡统计",
        )
        for g in asp_res.get("groups") or []:
            zname = ASPECT_CODE_MAP.get(int(g.get("steep_aspect", -1)))
            if zname not in ("aspect_south", "aspect_north"):
                continue
            records.append(
                {
                    "year": year,
                    "correction": corr_label,
                    "group_kind": "aspect",
                    "zone_name": zname,
                    "valid_pixels": int(g.get("SOS_doy_count", 0) or 0),
                    **{b: round(float(g[f"{b}_mean"]), 4) if g.get(f"{b}_mean") is not None else np.nan for b in stat_bands},
                }
            )

    df = pd.DataFrame(records)
    if checkpoint_csv and not df.empty:
        checkpoint_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(checkpoint_csv, index=False, encoding="utf-8-sig")
    return df
