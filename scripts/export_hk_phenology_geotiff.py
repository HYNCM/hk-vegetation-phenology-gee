"""香港像元级年度物候（含质控波段）与月度指数 GeoTIFF 批量导出至 Google Drive 脚本（支持 2000–2025 Landsat+S2 跨代融合）。"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

from gee_ts.config import init_gee
from gee_ts.landsat_fusion import (
    DEFAULT_RMA_CALIB_PARAMS,
    _build_year_halfmonths,
    get_harmonized_oli_evi_collection,
)
from gee_ts.roi import (
    build_longterm_stable_veg_mask,
    build_stable_veg_mask,
    build_worldcover_veg_image,
    load_roi_geometry,
)
from gee_ts.s2_evi import INDEX_LIST, get_s2_multi_index_collection, get_s2_scsc_index_collection


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="批量导出香港像元级 2000-2025 Landsat+S2 跨代融合 10 波段年度物候（3天精度+QA）或 12 波段月度指数 GeoTIFF"
    )
    parser.add_argument("--geojson", type=Path, default=Path("data/hong_kong.geojson"), help="香港边界文件路径")
    parser.add_argument("--start-year", type=int, default=2000, help="起始导出年份，默认 2000")
    parser.add_argument("--end-year", type=int, default=2025, help="结束导出年份，默认 2025")
    parser.add_argument(
        "--sensor-mode",
        choices=["fused", "landsat", "s2"],
        default="fused",
        help="传感器模式：fused（L5/7/8/9+S2跨代融合，默认）、landsat（纯Landsat）或 s2（仅Sentinel-2）",
    )
    parser.add_argument(
        "--mode",
        choices=["phenology", "monthly_index", "monthly_evi"],
        default="phenology",
        help="导出模式：phenology（10波段年度物候+QA）或 monthly_index/monthly_evi（12波段月度指数）",
    )
    parser.add_argument(
        "--index",
        choices=INDEX_LIST,
        default="EVI",
        help="待计算的植被指数，EVI 支持 2000-2025 全跨代融合；kNDVI/NDRE/CIre 仅支持 S2 (2019+)",
    )
    parser.add_argument(
        "--mask-mode",
        choices=["longterm_stable", "stable_dw", "worldcover"],
        default="longterm_stable",
        help="植被掩膜策略：longterm_stable（2000-2025五重长期稳定掩膜，默认）、stable_dw 或 worldcover",
    )
    parser.add_argument("--scale", type=int, default=30, help="导出像元空间分辨率（米），默认 30")
    parser.add_argument("--cs-threshold", type=float, default=0.60, help="Cloud Score+ 晴空阈值，默认 0.60")
    parser.add_argument("--threshold", type=float, default=0.20, help="动态阈值法比例，默认 0.20")
    parser.add_argument(
        "--calib-csv",
        type=Path,
        default=Path("outputs/hk_phenology/01_longterm_mask_and_sensor_harmonization.csv"),
        help="跨代分位数 RMA 校准参数表路径（存在时自动读取 L5/L7/S2 一阶线性变换参数）",
    )
    parser.add_argument("--drive-folder", type=str, default="GEE_HK_Phenology", help="Google Drive 目标文件夹")
    parser.add_argument("--scsc", action="store_true", help="仅 S2 模式下启用 SCS+C 地形辐射校正")
    parser.add_argument(
        "--sample-check",
        action="store_true",
        help="在示例林地点抽样打印 10 波段数值用于验证云端表达式计算正确性",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="实际提交导出任务到 GEE 后台（不加此参数时仅执行预览与构图校验）",
    )
    parser.add_argument("--status", action="store_true", help="查询当前 GEE 账号最近的任务状态")
    return parser.parse_args()


def _load_calibrated_rma_params(calib_csv: Path) -> dict[str, float]:
    """从本地校准摘要表自动读取 L5/L7/S2 对 OLI 的一阶分位数 RMA 校准参数。"""
    params = dict(DEFAULT_RMA_CALIB_PARAMS)
    if not calib_csv.exists():
        return params
    try:
        df = pd.read_csv(calib_csv)
        if "rma_slope" not in df.columns or "rma_intercept" not in df.columns:
            return params
        sub = df.loc[df["calibration_stage"].astype(str).str.contains("RMA", na=False)]
        for pattern, key in [("Landsat 5", "l5"), ("Landsat 7", "l7"), ("Sentinel-2", "s2")]:
            row = sub.loc[sub["item"].astype(str).str.contains(pattern, na=False)]
            if not row.empty:
                params[f"{key}_scale"] = float(row["rma_slope"].iloc[0])
                params[f"{key}_offset"] = float(row["rma_intercept"].iloc[0])
        return params
    except Exception:
        return params


def _resolve_veg_mask(roi, mask_mode: str, start_year: int, end_year: int):
    """根据掩膜策略获取目标自然植被掩膜。"""
    if mask_mode == "longterm_stable":
        _, veg_mask = build_longterm_stable_veg_mask(
            roi=roi,
            start_year=min(start_year, 2000),
            end_year=max(end_year, 2025),
        )
    elif mask_mode == "stable_dw":
        _, veg_mask = build_stable_veg_mask(
            roi=roi,
            start_year=max(start_year, 2016),
            end_year=max(end_year, 2025),
        )
    else:
        _, veg_mask = build_worldcover_veg_image(roi)
    return veg_mask


def build_annual_phenology_image(
    roi,
    year: int,
    cs_threshold: float,
    threshold: float,
    index_name: str = "EVI",
    mask_mode: str = "longterm_stable",
    sensor_mode: str = "fused",
    calib_params: dict[str, float] | None = None,
    apply_scsc: bool = False,
):
    """在 GEE 云端基于与主流程统一的跨年 32 期标准半月窗口谐波回归与 3 天网格计算 10 波段年度物候栅格。

    输出波段：SOS_doy, POS_doy, EOS_doy, LOS_days, Index_max, Index_amp,
             fit_R2, fit_RMSE, n_clear_obs, max_gap_days。
    """
    import ee

    veg_mask = _resolve_veg_mask(roi, mask_mode, year, year)
    win_defs = _build_year_halfmonths(year - 1)[20:24] + _build_year_halfmonths(year) + _build_year_halfmonths(year + 1)[0:4]
    win_start_str = str(win_defs[0]["start"])
    win_end_str = str(win_defs[-1]["end"])
    t0_ms = ee.Date(f"{year}-01-01").millis()
    next_t0_ms = ee.Date(f"{year + 1}-01-01").millis()

    if index_name == "EVI":
        raw_col = get_harmonized_oli_evi_collection(
            roi=roi,
            start_date=win_start_str,
            end_date=win_end_str,
            sensor_mode=sensor_mode,
            calib_params=calib_params,
            cs_threshold=cs_threshold,
        ).select(["EVI"], ["VAL"])
    else:
        raw_col = get_s2_scsc_index_collection(
            roi, win_start_str, win_end_str, cs_threshold=cs_threshold, apply_scsc=apply_scsc
        ).select([index_name], ["VAL"])

    # 将观测聚合至与主流程一致的 32 个标准半月窗口
    win_imgs = []
    for wd in win_defs:
        ws = ee.Date(wd["start"])
        we = ee.Date(wd["end"])
        wc = ws.advance(we.difference(ws, "day").divide(2.0), "day")
        sub = raw_col.filterDate(ws, we)
        cnt = sub.size()

        def _valid_w(sub_col=sub, wc_dt=wc) -> ee.Image:
            med = sub_col.median().select("VAL")
            px_ok = med.mask().unmask(0).toFloat()
            wc_ms = wc_dt.millis()
            t_years = wc_ms.subtract(t0_ms).divide(365.25 * 86400.0 * 1000.0)
            omega = t_years.multiply(2.0 * math.pi)
            m_num = ee.Number.parse(wc_dt.format("M"))

            in_target_yr = wc_ms.gte(t0_ms).And(wc_ms.lt(next_t0_ms))
            is_s1 = m_num.lte(3).Or(m_num.gte(11))
            is_s2 = m_num.gte(4).And(m_num.lte(7))
            is_s3 = m_num.gte(8).And(m_num.lte(10))

            return (
                med.addBands(ee.Image.constant(1.0).rename("constant"))
                .addBands(ee.Image.constant(omega.cos()).rename("cos1"))
                .addBands(ee.Image.constant(omega.sin()).rename("sin1"))
                .addBands(ee.Image.constant(omega.multiply(2.0).cos()).rename("cos2"))
                .addBands(ee.Image.constant(omega.multiply(2.0).sin()).rename("sin2"))
                .addBands(px_ok.rename("obs_flag"))
                .addBands(px_ok.multiply(ee.Image.constant(in_target_yr).toFloat()).rename("yr_flag"))
                .addBands(px_ok.multiply(ee.Image.constant(is_s1).toFloat()).rename("s1_flag"))
                .addBands(px_ok.multiply(ee.Image.constant(is_s2).toFloat()).rename("s2_flag"))
                .addBands(px_ok.multiply(ee.Image.constant(is_s3).toFloat()).rename("s3_flag"))
                .toFloat()
                .set("has_obs", 1)
                .set("system:time_start", wc_ms)
            )

        empty_img = (
            ee.Image.constant([0] * 11)
            .rename(["VAL", "constant", "cos1", "sin1", "cos2", "sin2", "obs_flag", "yr_flag", "s1_flag", "s2_flag", "s3_flag"])
            .toFloat()
            .set("has_obs", 0)
        )
        win_imgs.append(ee.Image(ee.Algorithms.If(cnt.gt(0), _valid_w(), empty_img)))

    win_col = ee.ImageCollection.fromImages(win_imgs).filter(ee.Filter.eq("has_obs", 1))
    n_win = win_col.select("obs_flag").sum().toFloat()
    n_clear_obs = win_col.select("yr_flag").sum().toFloat().rename("n_clear_obs")
    n_seasons = (
        win_col.select("s1_flag").sum().gt(0)
        .add(win_col.select("s2_flag").sum().gt(0))
        .add(win_col.select("s3_flag").sum().gt(0))
    )

    ind2 = ["constant", "cos1", "sin1", "cos2", "sin2"]
    reg2 = win_col.select(ind2 + ["VAL"]).reduce(ee.Reducer.linearRegression(numX=5, numY=1))
    coef2 = reg2.select("coefficients").arrayProject([0]).arrayFlatten([ind2])
    rmse2 = reg2.select("residuals").arrayGet([0]).toFloat()

    ind1 = ["constant", "cos1", "sin1"]
    reg1 = win_col.select(ind1 + ["VAL"]).reduce(ee.Reducer.linearRegression(numX=3, numY=1))
    coef1 = reg1.select("coefficients").arrayProject([0]).arrayFlatten([ind1])
    rmse1 = reg1.select("residuals").arrayGet([0]).toFloat()

    use_ord2 = n_win.gte(10).And(n_seasons.gte(3))
    use_ord1 = use_ord2.Not().And(n_win.gte(6)).And(n_seasons.gte(2))
    valid_fit = use_ord2.Or(use_ord1)

    coefs = ee.Image.cat(
        [
            coef2.select("constant").where(use_ord1, coef1.select("constant")).rename("constant"),
            coef2.select("cos1").where(use_ord1, coef1.select("cos1")).rename("cos1"),
            coef2.select("sin1").where(use_ord1, coef1.select("sin1")).rename("sin1"),
            coef2.select("cos2").where(use_ord1, 0.0).rename("cos2"),
            coef2.select("sin2").where(use_ord1, 0.0).rename("sin2"),
        ]
    ).updateMask(valid_fit)
    fit_rmse = rmse2.where(use_ord1, rmse1).rename("fit_RMSE")
    obs_var = win_col.select("VAL").reduce(ee.Reducer.variance()).toFloat()
    fit_r2 = (
        ee.Image.constant(1.0)
        .subtract(fit_rmse.pow(2.0).divide(obs_var.max(1e-6)))
        .clamp(0.0, 1.0)
        .toFloat()
        .rename("fit_R2")
    )

    # 逐像元累计目标自然年内 23 个 16 天窗口的最大连续无晴空观测天数
    yr_base = ee.Date(f"{year}-01-01")
    zero_img = ee.Image.constant(0).toInt16()
    init_state = ee.Dictionary({"cur": zero_img, "max": zero_img})

    def _step_gap(win_idx, state_obj):
        state = ee.Dictionary(state_obj)
        cur_img = ee.Image(state.get("cur"))
        max_img = ee.Image(state.get("max"))
        w_start = yr_base.advance(ee.Number(win_idx).multiply(16), "day")
        w_end = w_start.advance(16, "day")
        has_obs = raw_col.filterDate(w_start, w_end).count().gt(0).unmask(0)
        cur_next = cur_img.add(1).where(has_obs.eq(1), 0).toInt16()
        max_next = max_img.max(cur_next).toInt16()
        return ee.Dictionary({"cur": cur_next, "max": max_next})

    final_state = ee.Dictionary(ee.List.sequence(0, 22).iterate(_step_gap, init_state))
    max_gap_days = ee.Image(final_state.get("max")).multiply(16.0).toFloat().rename("max_gap_days")

    # 2. 在扩展跨年连续 3 天网格 [-30, 396]（共 143 期）上反演物候，消除 10 天格点台阶
    doy_list = ee.List.sequence(-30, 396, 3)
    min_clip = 0.0 if index_name == "CIre" else -0.2
    max_clip = 8.0 if index_name == "CIre" else 1.0

    def _predict_doy(doy_num) -> ee.Image:
        doy_ee = ee.Number(doy_num)
        omega = doy_ee.subtract(1).divide(365.25).multiply(2.0 * math.pi)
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
    core_col = fitted_col.map(lambda img: img.updateMask(img.select("doy").gte(20).And(img.select("doy").lte(355))))

    idx_max = core_col.select("VAL").max().rename("Index_max")
    pos_doy = core_col.qualityMosaic("VAL").select("doy").rename("POS_doy")

    left_col = fitted_col.map(lambda img: img.updateMask(img.select("doy").lte(pos_doy)))
    right_col = fitted_col.map(lambda img: img.updateMask(img.select("doy").gte(pos_doy)))

    left_min_img = left_col.qualityMosaic("neg_VAL")
    evi_min_left = left_min_img.select("VAL")
    min_left_doy = left_min_img.select("doy")

    right_min_img = right_col.qualityMosaic("neg_VAL")
    evi_min_right = right_min_img.select("VAL")
    min_right_doy = right_min_img.select("doy")

    idx_amp = idx_max.subtract(evi_min_left.add(evi_min_right).multiply(0.5)).rename("Index_amp")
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

    return (
        ee.Image.cat(
            [sos_doy, pos_doy, eos_doy, los_days, idx_max, idx_amp, fit_r2, fit_rmse, n_clear_obs, max_gap_days]
        )
        .toFloat()
        .updateMask(veg_mask.And(valid_fit))
        .clip(roi)
    )


def build_monthly_index_image(
    roi,
    year: int,
    cs_threshold: float,
    index_name: str = "EVI",
    mask_mode: str = "longterm_stable",
    sensor_mode: str = "fused",
    calib_params: dict[str, float] | None = None,
):
    """在 GEE 云端构建指定年份的 12 波段月度中值合成指数栅格。"""
    import ee

    veg_mask = _resolve_veg_mask(roi, mask_mode, year, year)
    bands = []
    for month in range(1, 13):
        m_start = ee.Date.fromYMD(year, month, 1)
        m_end = m_start.advance(1, "month")
        band_name = f"{index_name}_M{month:02d}"

        if index_name == "EVI":
            sub = get_harmonized_oli_evi_collection(
                roi=roi,
                start_date=m_start,
                end_date=m_end,
                sensor_mode=sensor_mode,
                calib_params=calib_params,
                cs_threshold=cs_threshold,
            ).select(["EVI"])
        else:
            sub = get_s2_multi_index_collection(roi, m_start, m_end, cs_threshold=cs_threshold).select([index_name])

        empty_img = ee.Image.constant(0).selfMask().rename(band_name).toFloat()
        m_img = ee.Image(
            ee.Algorithms.If(
                sub.size().gt(0),
                sub.median().select(index_name).rename(band_name).toFloat(),
                empty_img,
            )
        )
        bands.append(m_img)

    return ee.Image.cat(bands).toFloat().updateMask(veg_mask).clip(roi)


def show_recent_tasks(limit: int = 10) -> None:
    """打印当前账号下最近的 GEE 后台任务状态。"""
    import ee

    tasks = ee.batch.Task.list()[:limit]
    if not tasks:
        print("当前账号暂无 GEE 后台导出任务记录。")
        return

    print(f"=== 最近 {len(tasks)} 条 GEE 任务状态 ===")
    for t in tasks:
        st = t.status()
        desc = st.get("description", "-")
        state = st.get("state", "-")
        err = st.get("error_message", "")
        msg = f"- {desc} | 状态: {state}"
        if err:
            msg += f" | 错误: {err}"
        print(msg)


def main() -> int:
    """构建像元级空间栅格并执行校验或提交导出到 Google Drive。"""
    args = parse_args()

    if args.index != "EVI" and args.sensor_mode != "s2":
        print(f"[提示] 指数 {args.index} 需要红边波段，已自动切换为 --sensor-mode s2（仅限 2019 年起）。")
        args.sensor_mode = "s2"

    try:
        settings = init_gee()
    except Exception as exc:
        print(f"[GEE 初始化失败] {exc}")
        return 1

    print(f"GEE 初始化成功（Project: {settings.project_id}）")
    if args.status:
        show_recent_tasks()
        return 0

    import ee

    roi = load_roi_geometry(args.geojson)
    region_geom = roi.bounds()
    calib_params = _load_calibrated_rma_params(args.calib_csv)
    if args.index == "EVI":
        print(
            f"已加载跨代分位数 RMA 校准参数：L5=({calib_params['l5_scale']:.4f}, {calib_params['l5_offset']:+.4f}), "
            f"L7=({calib_params['l7_scale']:.4f}, {calib_params['l7_offset']:+.4f}), "
            f"S2=({calib_params['s2_scale']:.4f}, {calib_params['s2_offset']:+.4f})"
        )

    for year in range(args.start_year, args.end_year + 1):
        if args.mode == "phenology":
            out_img = build_annual_phenology_image(
                roi=roi,
                year=year,
                cs_threshold=args.cs_threshold,
                threshold=args.threshold,
                index_name=args.index,
                mask_mode=args.mask_mode,
                sensor_mode=args.sensor_mode,
                calib_params=calib_params,
                apply_scsc=args.scsc,
            )
            desc = f"HK_{args.sensor_mode.upper()}_{args.index}_Phenology_{args.mask_mode}_{year}_{args.scale}m"
        else:
            out_img = build_monthly_index_image(
                roi=roi,
                year=year,
                cs_threshold=args.cs_threshold,
                index_name=args.index,
                mask_mode=args.mask_mode,
                sensor_mode=args.sensor_mode,
                calib_params=calib_params,
            )
            desc = f"HK_{args.sensor_mode.upper()}_{args.index}_Monthly_{args.mask_mode}_{year}_{args.scale}m"

        bands = out_img.bandNames().getInfo()
        print(f"[{year}] 模式={args.mode} | 传感器={args.sensor_mode} | 掩膜={args.mask_mode} | 波段校验通过：{bands}")

        if args.sample_check:
            # 抽样大帽山南麓典型林地像元，检验实际云端表达式计算值
            sample_pt = ee.Geometry.Point([114.123, 22.408])
            sample_vals = out_img.reduceRegion(
                reducer=ee.Reducer.first(),
                geometry=sample_pt,
                scale=args.scale,
                maxPixels=1e6,
            ).getInfo()
            print(f"  -> 示例林地像元抽样值：{sample_vals}")

        if args.submit:
            task = ee.batch.Export.image.toDrive(
                image=out_img,
                description=desc,
                folder=args.drive_folder,
                fileNamePrefix=desc,
                region=region_geom,
                scale=args.scale,
                crs="EPSG:32650",
                maxPixels=1e10,
                fileFormat="GeoTIFF",
            )
            task.start()
            print(f"  -> 已提交导出任务至 Google Drive/{args.drive_folder}/{desc}.tif（Task ID: {task.id}）")
        else:
            print("  -> [干跑预览] 未提交导出。如需提交，请附加 --submit 参数。")

    return 0


if __name__ == "__main__":
    sys.exit(main())
