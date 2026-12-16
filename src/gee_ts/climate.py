"""ERA5-Land 月度气象数据提取、物理单位换算与季节窗口特征聚合模块。"""

from __future__ import annotations

import calendar
import io
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
import requests
from scipy.stats import kendalltau, pearsonr, theilslopes

from gee_ts.config import load_settings

if TYPE_CHECKING:
    import ee

CLIMATE_VARS: list[str] = ["temp_c", "precip_mm", "ssr_wm2", "vpd_kpa", "soil_moisture"]

CLIMATE_LABELS_ZH: dict[str, str] = {
    "temp_c": "气温 (°C)",
    "precip_mm": "降水量 (mm)",
    "ssr_wm2": "下行短波辐射 (W/m²)",
    "vpd_kpa": "饱和水汽压差 VPD (kPa)",
    "soil_moisture": "表层土壤含水量 (m³/m³)",
}

SEASON_LABELS_ZH: dict[str, str] = {
    "winter_pre": "前冬冷激期 (12-2月)",
    "spring_pre": "春季返青期 (1-4月)",
    "growing_peak": "夏季生长旺季 (4-9月)",
    "autumn_pre": "秋季衰老期 (8-11月)",
}


def compute_vpd_kpa(temp_c: float | np.ndarray, dewpoint_c: float | np.ndarray) -> float | np.ndarray:
    """基于 Magnus-Tetens 公式由气温与露点温度计算饱和水汽压差 VPD (kPa)。"""
    es = 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = 0.6108 * np.exp((17.27 * dewpoint_c) / (dewpoint_c + 237.3))
    return np.maximum(es - ea, 0.0)


def extract_era5_monthly_hk(
    roi: "ee.Geometry",
    start_date: str = "1999-12-01",
    end_date: str = "2026-03-01",
    scale: int = 11132,
    land_buffer_m: int = 1500,
) -> pd.DataFrame:
    """从 GEE 提取香港区域 ERA5-Land 月度气象数据并计算气候态距平。

    Args:
        roi: 研究区几何范围（仅基于香港边界精确缓冲 1.5km，避免外包矩形混入深圳主城区）。
        start_date: 起始日期，默认 "1999-12-01"（支撑 2000 年前冬窗口）。
        end_date: 结束日期，默认 "2026-03-01"。
        scale: 空间分辨率（米），ERA5-Land 约为 11132m（0.1°）。
        land_buffer_m: 海岸线微调缓冲距离（米），默认 1500m。

    Returns:
        按时间升序排列的月度气象 DataFrame。
    """
    import ee

    # 基于香港真实多边形边界仅微幅缓冲，防止粗糙外包矩形混入邻近大都市热岛网格
    buffered_roi = roi.buffer(land_buffer_m)
    bands = [
        "temperature_2m",
        "dewpoint_temperature_2m",
        "total_precipitation_sum",
        "surface_solar_radiation_downwards_sum",
        "volumetric_soil_water_layer_1",
    ]

    col = (
        ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
        .filterBounds(buffered_roi)
        .filterDate(start_date, end_date)
        .select(bands)
    )

    def _reduce_month(img: ee.Image) -> ee.Feature:
        stats = img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=buffered_roi,
            scale=scale,
            maxPixels=1e8,
            bestEffort=True,
        )
        return ee.Feature(
            None,
            {
                "timestamp": img.get("system:time_start"),
                "temperature_2m": stats.get("temperature_2m"),
                "dewpoint_temperature_2m": stats.get("dewpoint_temperature_2m"),
                "total_precipitation_sum": stats.get("total_precipitation_sum"),
                "surface_solar_radiation_downwards_sum": stats.get("surface_solar_radiation_downwards_sum"),
                "volumetric_soil_water_layer_1": stats.get("volumetric_soil_water_layer_1"),
            },
        )

    fc = col.map(_reduce_month).filter(ee.Filter.notNull(["temperature_2m", "timestamp"]))
    raw_info = fc.getInfo()

    records: list[dict] = []
    for feat in raw_info.get("features", []):
        props = feat.get("properties", {})
        ts = props.get("timestamp")
        t2m_k = props.get("temperature_2m")
        d2m_k = props.get("dewpoint_temperature_2m")
        tp_m = props.get("total_precipitation_sum")
        ssr_j = props.get("surface_solar_radiation_downwards_sum")
        swvl1 = props.get("volumetric_soil_water_layer_1")
        if ts is None or t2m_k is None or d2m_k is None:
            continue

        dt = pd.to_datetime(ts, unit="ms").normalize()
        year = int(dt.year)
        month = int(dt.month)
        days_in_m = calendar.monthrange(year, month)[1]

        temp_c = float(t2m_k) - 273.15
        dewpoint_c = float(d2m_k) - 273.15
        vpd_kpa = float(compute_vpd_kpa(temp_c, dewpoint_c))
        precip_mm = float(tp_m) * 1000.0 if tp_m is not None else np.nan
        ssr_wm2 = float(ssr_j) / (days_in_m * 86400.0) if ssr_j is not None else np.nan
        soil_moisture = float(swvl1) if swvl1 is not None else np.nan

        records.append(
            {
                "date": dt,
                "year": year,
                "month": month,
                "temp_c": round(temp_c, 4),
                "dewpoint_c": round(dewpoint_c, 4),
                "vpd_kpa": round(vpd_kpa, 5),
                "precip_mm": round(precip_mm, 3) if not np.isnan(precip_mm) else np.nan,
                "ssr_wm2": round(ssr_wm2, 3) if not np.isnan(ssr_wm2) else np.nan,
                "soil_moisture": round(soil_moisture, 5) if not np.isnan(soil_moisture) else np.nan,
            }
        )

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)

    # 按月气候态计算绝对距平与 Z-score 标准化距平
    for base_col, short in [("temp_c", "temp"), ("precip_mm", "precip"), ("ssr_wm2", "ssr"), ("vpd_kpa", "vpd")]:
        clim_mean = df.groupby("month")[base_col].transform("mean")
        clim_std = df.groupby("month")[base_col].transform("std").replace(0.0, np.nan)
        df[f"{short}_anom"] = (df[base_col] - clim_mean).round(4)
        df[f"{short}_z"] = ((df[base_col] - clim_mean) / clim_std).round(4)

    return df


def compute_seasonal_climate_features(climate_df: pd.DataFrame) -> pd.DataFrame:
    """按物候敏感季前/生长窗口聚合逐年气候特征。

    窗口定义：
    - winter_pre: 前一年 12 月至当年 2 月（需满 3 个月）
    - spring_pre: 当年 1 至 4 月（需满 4 个月）
    - growing_peak: 当年 4 至 9 月（需满 6 个月）
    - autumn_pre: 当年 8 至 11 月（至少 3 个月，避免最新一年末滞后导致偏差）
    """
    if climate_df.empty:
        return pd.DataFrame()

    work = climate_df.copy()
    work["year"] = work["year"].astype(int)
    work["month"] = work["month"].astype(int)

    all_years = sorted(work["year"].unique().tolist())
    rows: list[dict] = []

    for yr in all_years:
        # 构造前冬窗口（前一年 12 月 + 当年 1~2 月）
        win_mask = ((work["year"] == yr - 1) & (work["month"] == 12)) | (
            (work["year"] == yr) & (work["month"].isin([1, 2]))
        )
        season_specs = [
            ("winter_pre", work.loc[win_mask], 3),
            ("spring_pre", work.loc[(work["year"] == yr) & (work["month"].isin([1, 2, 3, 4]))], 4),
            ("growing_peak", work.loc[(work["year"] == yr) & (work["month"].isin([4, 5, 6, 7, 8, 9]))], 6),
            ("autumn_pre", work.loc[(work["year"] == yr) & (work["month"].isin([8, 9, 10, 11]))], 3),
        ]

        for s_name, sub_df, min_months in season_specs:
            n_m = int(len(sub_df))
            if n_m < min_months:
                continue

            rows.append(
                {
                    "year": yr,
                    "season": s_name,
                    "season_desc": SEASON_LABELS_ZH.get(s_name, s_name),
                    "n_months": n_m,
                    "temp_c": round(float(sub_df["temp_c"].mean()), 4),
                    "precip_mm": round(float(sub_df["precip_mm"].sum()), 2),
                    "ssr_wm2": round(float(sub_df["ssr_wm2"].mean()), 3),
                    "vpd_kpa": round(float(sub_df["vpd_kpa"].mean()), 5),
                    "soil_moisture": round(float(sub_df["soil_moisture"].mean()), 5),
                }
            )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["season", "year"]).reset_index(drop=True)


def compute_climate_trends(
    seasonal_df: pd.DataFrame,
    start_year: int = 2019,
    end_year: int = 2026,
) -> pd.DataFrame:
    """计算指定研究时段内香港各季节窗口气候因子的 Theil-Sen 斜率与 Kendall 检验。"""
    if seasonal_df.empty:
        return pd.DataFrame()

    sub = seasonal_df.loc[
        (seasonal_df["year"] >= start_year) & (seasonal_df["year"] <= end_year)
    ].copy()

    rows: list[dict] = []
    for season, grp in sub.groupby("season", sort=False):
        grp = grp.sort_values("year")
        years = grp["year"].to_numpy(dtype=float)

        for var in CLIMATE_VARS:
            vals = grp[var].to_numpy(dtype=float)
            valid = ~np.isnan(vals)
            x = years[valid]
            y = vals[valid]
            if len(x) < 3:
                continue

            res = theilslopes(y, x)
            tau, p_val = kendalltau(x, y)
            if np.isnan(p_val):
                sig = "序列无变化"
            elif p_val < 0.05:
                sig = "显著上升" if res.slope > 0 else "显著下降"
            elif p_val < 0.10:
                sig = "弱上升 (p<0.10)" if res.slope > 0 else "弱下降 (p<0.10)"
            else:
                sig = "变化不显著"

            rows.append(
                {
                    "season": season,
                    "season_desc": SEASON_LABELS_ZH.get(str(season), str(season)),
                    "variable": var,
                    "variable_desc": CLIMATE_LABELS_ZH.get(var, var),
                    "n_years": int(len(x)),
                    "year_start": int(x.min()),
                    "year_end": int(x.max()),
                    "mean_val": round(float(np.mean(y)), 4),
                    "sen_slope": round(float(res.slope), 5),
                    "kendall_tau": round(float(tau), 4) if not np.isnan(tau) else np.nan,
                    "p_value": round(float(p_val), 5) if not np.isnan(p_val) else np.nan,
                    "trend_summary": sig,
                }
            )

    return pd.DataFrame(rows)


def load_hko_or_era5_monthly(
    era5_csv: Path,
    hko_csv: Optional[Path] = None,
) -> tuple[pd.DataFrame, str]:
    """优先加载香港天文台 (HKO) 本地站点月度观测，若不存在则加载 ERA5-Land 并标注来源。

    HKO 站点 CSV 需包含列：year, month, temp_c, precip_mm（可选 vpd_kpa, ssr_wm2, soil_moisture）。
    """
    if hko_csv is not None and Path(hko_csv).exists():
        df = pd.read_csv(hko_csv)
        req = {"year", "month", "temp_c", "precip_mm"}
        if req.issubset(df.columns):
            df["date"] = pd.to_datetime(
                df["year"].astype(int).astype(str) + "-" + df["month"].astype(int).astype(str).str.zfill(2) + "-01"
            )
            for col in CLIMATE_VARS:
                if col not in df.columns:
                    df[col] = np.nan
            for base_col, short in [("temp_c", "temp"), ("precip_mm", "precip"), ("ssr_wm2", "ssr"), ("vpd_kpa", "vpd")]:
                clim_mean = df.groupby("month")[base_col].transform("mean")
                clim_std = df.groupby("month")[base_col].transform("std").replace(0.0, np.nan)
                df[f"{short}_anom"] = (df[base_col] - clim_mean).round(4)
                df[f"{short}_z"] = ((df[base_col] - clim_mean) / clim_std).round(4)
            return df.sort_values("date").reset_index(drop=True), "HKO_Station"

    df_era5 = pd.read_csv(era5_csv, parse_dates=["date"])
    return df_era5, "ERA5_Land"


def _download_hko_daily_csv(url: str, value_name: str, proxies: Optional[dict[str, str]] = None) -> pd.DataFrame:
    """下载并解析香港天文台官方开放数据日值 CSV（含 Trace 置零与缺测过滤）。"""
    resp = None
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.get(url, proxies=proxies, timeout=30)
            resp.raise_for_status()
            break
        except Exception as exc:
            last_exc = exc
            time.sleep(2 * (attempt + 1))
    if resp is None:
        raise RuntimeError(f"下载香港天文台气象文件失败（{url}）：{last_exc}")

    resp.encoding = "utf-8-sig"
    df_raw = pd.read_csv(io.StringIO(resp.text), skiprows=2)
    if df_raw.shape[1] < 4:
        raise ValueError(f"HKO CSV 格式异常（{url}），列数不足 4 列。")

    df = df_raw.iloc[:, :4].copy()
    df.columns = ["year", "month", "day", value_name]
    for col in ["year", "month", "day"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["year", "month", "day"]).copy()
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["day"] = df["day"].astype(int)

    # 雨量“微量/Trace”按 0.0 mm 处理，缺测符 *** 或非数值记为 NaN
    val_str = df[value_name].astype(str).str.strip()
    val_str = val_str.replace({"Trace": "0.0", "trace": "0.0", "微量": "0.0"})
    df[value_name] = pd.to_numeric(val_str, errors="coerce")
    return df


def fetch_hko_official_monthly(
    output_csv: Optional[Path] = None,
    start_ym: str = "1999-12",
    end_ym: str = "2026-02",
    proxies: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """从香港天文台开放数据平台拉取总部及京士柏站实测日值并聚合为月度气候序列。

    数据来源（data.weather.gov.hk）：
    - 天文台总部日均温 (TEMP)、日雨量 (RF)、日均相对湿度 (RH) -> 逐日计算实测 VPD (kPa)
    - 京士柏气象站日太阳总辐射 (GSR, MJ/m²) -> 换算为日均下行短波辐射 (W/m²)
    """
    if proxies is None:
        settings = load_settings()
        p: dict[str, str] = {}
        if settings.http_proxy:
            p["http"] = settings.http_proxy
        if settings.https_proxy:
            p["https"] = settings.https_proxy
        proxies = p or None

    urls = {
        "temp_c": "https://data.weather.gov.hk/weatherAPI/cis/csvfile/HKO/ALL/daily_HKO_TEMP_ALL.csv",
        "precip_mm": "https://data.weather.gov.hk/weatherAPI/cis/csvfile/HKO/ALL/daily_HKO_RF_ALL.csv",
        "rh_pct": "https://data.weather.gov.hk/weatherAPI/cis/csvfile/HKO/ALL/daily_HKO_RH_ALL.csv",
        "gsr_mjm2": "https://data.weather.gov.hk/weatherAPI/cis/csvfile/KP/ALL/daily_KP_GSR_ALL.csv",
    }

    print("[HKO 实测气象] 正在拉取香港天文台官方百年日值观测（TEMP/RF/RH/GSR）...", flush=True)
    df_t = _download_hko_daily_csv(urls["temp_c"], "temp_c", proxies=proxies)
    df_r = _download_hko_daily_csv(urls["precip_mm"], "precip_mm", proxies=proxies)
    df_h = _download_hko_daily_csv(urls["rh_pct"], "rh_pct", proxies=proxies)
    df_g = _download_hko_daily_csv(urls["gsr_mjm2"], "gsr_mjm2", proxies=proxies)

    daily = df_t.merge(df_r, on=["year", "month", "day"], how="outer")
    daily = daily.merge(df_h, on=["year", "month", "day"], how="outer")
    daily = daily.merge(df_g, on=["year", "month", "day"], how="outer")

    daily["date"] = pd.to_datetime(
        dict(year=daily["year"], month=daily["month"], day=daily["day"]), errors="coerce"
    )
    daily = daily.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # 限定时间范围，留出少许冗余再精确截取起止年月
    s_yr, s_mo = [int(x) for x in start_ym.split("-")]
    e_yr, e_mo = [int(x) for x in end_ym.split("-")]
    ym_int = daily["year"] * 100 + daily["month"]
    daily = daily.loc[(ym_int >= s_yr * 100 + s_mo) & (ym_int <= e_yr * 100 + e_mo)].copy()

    # 基于日均温与日均相对湿度计算实测饱和水汽压差 VPD (kPa)
    es = 0.6108 * np.exp((17.27 * daily["temp_c"]) / (daily["temp_c"] + 237.3))
    ea = es * np.clip(daily["rh_pct"] / 100.0, 0.0, 1.0)
    daily["vpd_kpa"] = np.maximum(es - ea, 0.0)
    # 太阳总辐射 MJ/m²/day 换算为平均功率 W/m²
    daily["ssr_wm2"] = daily["gsr_mjm2"] * (1_000_000.0 / 86400.0)

    # 月度质控聚合：平均型要素至少 22 个有效日，降水累计至少 25 个有效日
    grp = daily.groupby(["year", "month"], as_index=False)
    rows: list[dict] = []
    for (yr, mo), sub in grp:
        n_t = int(sub["temp_c"].notna().sum())
        n_p = int(sub["precip_mm"].notna().sum())
        n_s = int(sub["ssr_wm2"].notna().sum())
        n_v = int(sub["vpd_kpa"].notna().sum())
        rows.append(
            {
                "date": pd.Timestamp(year=int(yr), month=int(mo), day=1),
                "year": int(yr),
                "month": int(mo),
                "temp_c": round(float(sub["temp_c"].mean()), 4) if n_t >= 22 else np.nan,
                "precip_mm": round(float(sub["precip_mm"].sum()), 2) if n_p >= 25 else np.nan,
                "ssr_wm2": round(float(sub["ssr_wm2"].mean()), 3) if n_s >= 22 else np.nan,
                "vpd_kpa": round(float(sub["vpd_kpa"].mean()), 5) if n_v >= 22 else np.nan,
                "soil_moisture": np.nan,
                "rh_pct": round(float(sub["rh_pct"].mean()), 2) if int(sub["rh_pct"].notna().sum()) >= 22 else np.nan,
            }
        )

    out_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    for base_col, short in [("temp_c", "temp"), ("precip_mm", "precip"), ("ssr_wm2", "ssr"), ("vpd_kpa", "vpd")]:
        clim_mean = out_df.groupby("month")[base_col].transform("mean")
        clim_std = out_df.groupby("month")[base_col].transform("std").replace(0.0, np.nan)
        out_df[f"{short}_anom"] = (out_df[base_col] - clim_mean).round(4)
        out_df[f"{short}_z"] = ((out_df[base_col] - clim_mean) / clim_std).round(4)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"  -> HKO 月度实测序列提取完成，共 {len(out_df)} 个月（{out_df['year'].min()}-{out_df['month'].iloc[0]:02d} 至 {out_df['year'].max()}-{out_df['month'].iloc[-1]:02d}）", flush=True)
    return out_df


def validate_era5_against_hko(
    era5_df: pd.DataFrame,
    hko_df: pd.DataFrame,
    start_year: int = 2000,
    end_year: int = 2025,
) -> pd.DataFrame:
    """定量对比 2000-2025 年 ERA5-Land 格网气象与香港天文台实测数据的一致性与长期趋势差异。"""
    if era5_df.empty or hko_df.empty:
        return pd.DataFrame()

    vars_chk = ["temp_c", "precip_mm", "ssr_wm2", "vpd_kpa"]
    e_sub = era5_df.loc[(era5_df["year"] >= start_year) & (era5_df["year"] <= end_year)].copy()
    h_sub = hko_df.loc[(hko_df["year"] >= start_year) & (hko_df["year"] <= end_year)].copy()

    rows: list[dict] = []

    def _detrend(x_yr: np.ndarray, vals: np.ndarray) -> np.ndarray:
        sl, ic = np.polyfit(x_yr, vals, 1)
        return vals - (sl * x_yr + ic)

    # 1. 月度全序列对比（约 312 个月）
    mg_m = pd.merge(e_sub, h_sub, on=["year", "month"], suffixes=("_era5", "_hko"))
    t_dec = mg_m["year"].to_numpy(float) + (mg_m["month"].to_numpy(float) - 0.5) / 12.0
    for var in vars_chk:
        sub = mg_m.dropna(subset=[f"{var}_era5", f"{var}_hko"])
        if len(sub) < 12:
            continue
        ev = sub[f"{var}_era5"].to_numpy(float)
        hv = sub[f"{var}_hko"].to_numpy(float)
        tv = (sub["year"] + (sub["month"] - 0.5) / 12.0).to_numpy(float)
        r_val, _ = pearsonr(ev, hv)
        r_det, _ = pearsonr(_detrend(tv, ev), _detrend(tv, hv))
        diff = ev - hv
        rows.append(
            {
                "scale": "monthly_all",
                "season_desc": "月度全序列 (2000-2025)",
                "variable": var,
                "variable_desc": CLIMATE_LABELS_ZH.get(var, var),
                "n_samples": int(len(sub)),
                "pearson_r": round(float(r_val), 4),
                "detrend_r": round(float(r_det), 4),
                "mbe_era5_minus_hko": round(float(np.mean(diff)), 4),
                "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
                "era5_sen_slope": round(float(theilslopes(ev, tv).slope), 5),
                "era5_p_value": round(float(kendalltau(tv, ev)[1]), 5),
                "hko_sen_slope": round(float(theilslopes(hv, tv).slope), 5),
                "hko_p_value": round(float(kendalltau(tv, hv)[1]), 5),
            }
        )

    # 2. 分物候敏感季节对比（n = 26 年）
    s_era5 = compute_seasonal_climate_features(era5_df)
    s_hko = compute_seasonal_climate_features(hko_df)
    for season in ["winter_pre", "spring_pre", "growing_peak", "autumn_pre"]:
        se = s_era5.loc[(s_era5["season"] == season) & (s_era5["year"] >= start_year) & (s_era5["year"] <= end_year)]
        sh = s_hko.loc[(s_hko["season"] == season) & (s_hko["year"] >= start_year) & (s_hko["year"] <= end_year)]
        mg_s = pd.merge(se, sh, on="year", suffixes=("_era5", "_hko")).sort_values("year")
        for var in vars_chk:
            sub = mg_s.dropna(subset=[f"{var}_era5", f"{var}_hko"])
            if len(sub) < 8:
                continue
            yrs = sub["year"].to_numpy(float)
            ev = sub[f"{var}_era5"].to_numpy(float)
            hv = sub[f"{var}_hko"].to_numpy(float)
            r_val, _ = pearsonr(ev, hv)
            r_det, _ = pearsonr(_detrend(yrs, ev), _detrend(yrs, hv))
            diff = ev - hv
            rows.append(
                {
                    "scale": season,
                    "season_desc": SEASON_LABELS_ZH.get(season, season),
                    "variable": var,
                    "variable_desc": CLIMATE_LABELS_ZH.get(var, var),
                    "n_samples": int(len(sub)),
                    "pearson_r": round(float(r_val), 4),
                    "detrend_r": round(float(r_det), 4),
                    "mbe_era5_minus_hko": round(float(np.mean(diff)), 4),
                    "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 4),
                    "era5_sen_slope": round(float(theilslopes(ev, yrs).slope), 5),
                    "era5_p_value": round(float(kendalltau(yrs, ev)[1]), 5),
                    "hko_sen_slope": round(float(theilslopes(hv, yrs).slope), 5),
                    "hko_p_value": round(float(kendalltau(yrs, hv)[1]), 5),
                }
            )

    return pd.DataFrame(rows)
