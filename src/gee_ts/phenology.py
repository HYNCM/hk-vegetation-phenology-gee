"""遥感时序重构、年度物候关键期提取、多年趋势检验与可视化模块。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from scipy.stats import kendalltau, spearmanr, theilslopes

from gee_ts.roi import ASPECT_LABELS_ZH, ELEV_LABELS_ZH, VEG_LABELS_ZH


def _configure_cn_font() -> None:
    """配置 matplotlib 中文字体，防止保存图表时中文字符乱码。"""
    matplotlib.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Heiti TC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _trapezoid_integrate(y: np.ndarray, x: np.ndarray) -> float:
    """兼容 NumPy 1.x 与 2.x 的梯形数值积分。"""
    if len(y) < 2:
        return float(np.sum(y))
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz_fn(y, x=x))


def reconstruct_daily_evi(
    df_series: pd.DataFrame,
    method: str = "savgol_envelope",
    window_days: int = 61,
    polyorder: int = 2,
    n_iter: int = 3,
    value_col: str = "evi",
) -> pd.DataFrame:
    """将离散合成周期的遥感指数观测序列重构为连续逐日平滑曲线。

    Args:
        df_series: 单一植被或地形分区的时序表，需包含 date 与指定的 value_col 列。
        method: 重构方法，支持 "savgol_envelope"（迭代上包络滤波）或 "harmonic"（谐波拟合）。
        window_days: Savitzky-Golay 滤波窗口长度（天数，需为奇数）。
        polyorder: 多项式拟合阶数。
        n_iter: 上包络迭代次数，用于抑制夏季残云引起的异常低值。
        value_col: 待重构的数值列名，默认 "evi"。

    Returns:
        包含 date、year、doy、evi_interp、evi_smooth 列的逐日 DataFrame。
    """
    if df_series.empty or value_col not in df_series.columns:
        return pd.DataFrame(columns=["date", "year", "doy", "evi_interp", "evi_smooth"])

    clean = (
        df_series.assign(date=pd.to_datetime(df_series["date"]).dt.normalize())
        .dropna(subset=["date", value_col])
        .groupby("date", as_index=False)[value_col]
        .mean()
        .sort_values("date")
        .reset_index(drop=True)
    )
    if clean.empty:
        return pd.DataFrame(columns=["date", "year", "doy", "evi_interp", "evi_smooth"])

    daily_index = pd.date_range(clean["date"].min(), clean["date"].max(), freq="D")
    series = clean.set_index("date")[value_col].reindex(daily_index)
    evi_interp = series.interpolate(method="time").bfill().ffill().to_numpy(dtype=float)

    n_points = len(evi_interp)
    if method == "harmonic":
        t_years = np.arange(n_points, dtype=float) / 365.25
        two_pi_t = 2.0 * np.pi * t_years
        design = np.column_stack(
            [
                np.ones(n_points),
                t_years,
                np.cos(two_pi_t),
                np.sin(two_pi_t),
                np.cos(2.0 * two_pi_t),
                np.sin(2.0 * two_pi_t),
            ]
        )
        coef, *_ = np.linalg.lstsq(design, evi_interp, rcond=None)
        evi_smooth = design @ coef
    elif method == "savgol_envelope":
        eff_win = min(window_days, n_points)
        if eff_win % 2 == 0:
            eff_win -= 1

        if eff_win < 5:
            evi_smooth = evi_interp.copy()
        else:
            eff_order = min(polyorder, eff_win - 1)
            y_work = evi_interp.copy()
            # 迭代上包络滤波：每次用局部拟合结果抬升被残云拉低的凹陷点
            for _ in range(max(1, n_iter)):
                y_fit = savgol_filter(y_work, window_length=eff_win, polyorder=eff_order)
                y_work = np.maximum(y_work, y_fit)
            evi_smooth = savgol_filter(y_work, window_length=eff_win, polyorder=eff_order)
    else:
        raise ValueError(f"不支持的时序重构方法：{method}，可选 savgol_envelope 或 harmonic")

    # 针对 CIre 与归一化类指数分别施加物理边界约束
    if value_col.lower() == "cire":
        evi_smooth = np.clip(evi_smooth, 0.0, 10.0)
    else:
        evi_smooth = np.clip(evi_smooth, -0.2, 1.0)

    out = pd.DataFrame(
        {
            "date": daily_index,
            "year": daily_index.year.astype(int),
            "doy": daily_index.day_of_year.astype(int),
            "evi_interp": evi_interp,
            "evi_smooth": evi_smooth,
        }
    )
    return out


def _extract_single_veg_annual(
    daily_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    veg_type: str,
    threshold: float,
    min_valid_periods: int,
    min_span_days: int,
) -> list[dict]:
    """提取单一植被类型的逐年物候关键期参数。"""
    rows: list[dict] = []
    if daily_df.empty:
        return rows

    daily_work = daily_df.copy()
    daily_work["date"] = pd.to_datetime(daily_work["date"])

    raw_work = raw_df.copy()
    if not raw_work.empty:
        raw_work["date"] = pd.to_datetime(raw_work["date"])
        if "veg_type" in raw_work.columns:
            raw_work = raw_work.loc[raw_work["veg_type"] == veg_type]

    for year, grp in daily_work.groupby("year"):
        grp = grp.sort_values("doy").reset_index(drop=True)
        vals = grp["evi_smooth"].to_numpy(dtype=float)
        doys = grp["doy"].to_numpy(dtype=int)
        dates = grp["date"].to_numpy()

        raw_year = raw_work.loc[raw_work["date"].dt.year == int(year)] if not raw_work.empty else pd.DataFrame()
        valid_periods = int(len(raw_year))
        span_days = int((raw_year["date"].max() - raw_year["date"].min()).days) if valid_periods > 0 else 0
        is_complete = bool(
            valid_periods >= min_valid_periods
            and span_days >= min_span_days
            and len(grp) >= min_span_days
        )

        # 峰值物候期 POS（Peak of Season）
        pos_idx = int(np.argmax(vals))
        pos_doy = int(doys[pos_idx])
        pos_date = pd.Timestamp(dates[pos_idx]).strftime("%Y-%m-%d")
        evi_max = float(vals[pos_idx])

        # 左右两侧生长季基线
        left_slice = vals[: pos_idx + 1]
        right_slice = vals[pos_idx:]
        min_left_rel = int(np.argmin(left_slice))
        min_right_rel = int(np.argmin(right_slice))
        min_right_idx = pos_idx + min_right_rel

        evi_base_left = float(left_slice[min_left_rel])
        evi_base_right = float(right_slice[min_right_rel])
        evi_base = 0.5 * (evi_base_left + evi_base_right)
        amplitude = float(evi_max - evi_base)

        # 动态阈值法提取 SOS（从左侧最低谷到峰值段搜索首次突破阈值位置）
        thr_left = evi_base_left + threshold * max(evi_max - evi_base_left, 0.0)
        sos_candidates = np.where(vals[min_left_rel : pos_idx + 1] >= thr_left)[0]
        sos_idx = min_left_rel + int(sos_candidates[0]) if len(sos_candidates) > 0 else min_left_rel

        # 动态阈值法提取 EOS（从峰值到右侧最低谷段搜索首次回落至阈值位置）
        thr_right = evi_base_right + threshold * max(evi_max - evi_base_right, 0.0)
        eos_candidates = np.where(vals[pos_idx : min_right_idx + 1] <= thr_right)[0]
        eos_idx = pos_idx + int(eos_candidates[0]) if len(eos_candidates) > 0 else min_right_idx

        sos_doy = int(doys[sos_idx])
        eos_doy = int(doys[eos_idx])
        sos_date = pd.Timestamp(dates[sos_idx]).strftime("%Y-%m-%d")
        eos_date = pd.Timestamp(dates[eos_idx]).strftime("%Y-%m-%d")
        los_days = int(max(eos_doy - sos_doy, 0))

        # 生长季大积分（总面积）与小积分（净增面积）
        season_vals = vals[sos_idx : eos_idx + 1]
        season_doys = doys[sos_idx : eos_idx + 1]
        large_integral = _trapezoid_integrate(season_vals, season_doys)
        small_integral = _trapezoid_integrate(np.maximum(season_vals - evi_base, 0.0), season_doys)

        rows.append(
            {
                "veg_type": veg_type,
                "year": int(year),
                "SOS_doy": sos_doy,
                "SOS_date": sos_date,
                "POS_doy": pos_doy,
                "POS_date": pos_date,
                "EOS_doy": eos_doy,
                "EOS_date": eos_date,
                "LOS_days": los_days,
                "EVI_max": round(evi_max, 5),
                "Index_max": round(evi_max, 5),
                "EVI_base_left": round(evi_base_left, 5),
                "EVI_base_right": round(evi_base_right, 5),
                "EVI_base": round(evi_base, 5),
                "Amplitude": round(amplitude, 5),
                "Large_Integral": round(large_integral, 4),
                "Small_Integral": round(small_integral, 4),
                "valid_periods": valid_periods,
                "span_days": span_days,
                "is_complete_year": is_complete,
            }
        )

    return rows


def extract_annual_phenology(
    daily_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    threshold: float = 0.20,
    min_valid_periods: int = 10,
    min_span_days: int = 260,
) -> pd.DataFrame:
    """按年份与植被类型提取年度物候关键期参数。

    若 daily_df 包含 veg_type 列，将自动分组提取并合并结果；否则按单一植被序列处理。
    """
    if daily_df.empty:
        return pd.DataFrame()

    all_rows: list[dict] = []
    if "veg_type" in daily_df.columns:
        for veg_type, sub_daily in daily_df.groupby("veg_type", sort=False):
            all_rows.extend(
                _extract_single_veg_annual(
                    daily_df=sub_daily,
                    raw_df=raw_df,
                    veg_type=str(veg_type),
                    threshold=threshold,
                    min_valid_periods=min_valid_periods,
                    min_span_days=min_span_days,
                )
            )
    else:
        default_veg = "all_veg"
        if not raw_df.empty and "veg_type" in raw_df.columns:
            unique_vegs = raw_df["veg_type"].dropna().unique().tolist()
            if len(unique_vegs) == 1:
                default_veg = str(unique_vegs[0])
        all_rows.extend(
            _extract_single_veg_annual(
                daily_df=daily_df,
                raw_df=raw_df,
                veg_type=default_veg,
                threshold=threshold,
                min_valid_periods=min_valid_periods,
                min_span_days=min_span_days,
            )
        )

    return pd.DataFrame(all_rows).sort_values(["veg_type", "year"]).reset_index(drop=True)


def compute_phenology_trends(
    annual_df: pd.DataFrame,
    index_name: Optional[str] = None,
) -> pd.DataFrame:
    """对完整年份的年度物候参数执行 Theil-Sen 斜率估算与 Mann-Kendall 趋势检验。"""
    if annual_df.empty:
        return pd.DataFrame()

    resolved_idx = index_name
    if resolved_idx is None and "index_name" in annual_df.columns:
        u_idx = annual_df["index_name"].dropna().unique().tolist()
        if len(u_idx) == 1:
            resolved_idx = str(u_idx[0])
    resolved_idx = resolved_idx or "EVI"

    peak_col = "Index_max" if "Index_max" in annual_df.columns else "EVI_max"
    metrics = [
        ("SOS_doy", "生长季开始期 SOS (天/年)"),
        ("POS_doy", "生长季峰值期 POS (天/年)"),
        ("EOS_doy", "生长季结束期 EOS (天/年)"),
        ("LOS_days", "生长季长度 LOS (天/年)"),
        (peak_col, f"峰值 {resolved_idx} (单位/年)"),
        ("Amplitude", "季节振幅 (单位/年)"),
        ("Large_Integral", "生长季总积分 (单位/年)"),
    ]

    complete_df = annual_df.loc[annual_df["is_complete_year"] == True].copy()  # noqa: E712
    records: list[dict] = []

    for veg_type, grp in complete_df.groupby("veg_type", sort=False):
        grp = grp.sort_values("year")
        years = grp["year"].to_numpy(dtype=float)

        for col, desc in metrics:
            vals = grp[col].to_numpy(dtype=float)
            valid_mask = ~np.isnan(vals)
            x = years[valid_mask]
            y = vals[valid_mask]

            if len(x) < 3:
                records.append(
                    {
                        "veg_type": veg_type,
                        "metric": col,
                        "metric_desc": desc,
                        "n_years": int(len(x)),
                        "year_start": int(x.min()) if len(x) else None,
                        "year_end": int(x.max()) if len(x) else None,
                        "sen_slope": np.nan,
                        "intercept": np.nan,
                        "kendall_tau": np.nan,
                        "p_value": np.nan,
                        "trend_summary": "完整年份不足 3 年，暂不计算趋势",
                    }
                )
                continue

            res = theilslopes(y, x)
            tau, p_val = kendalltau(x, y)

            if np.isnan(p_val):
                summary = "序列无变化"
            elif p_val < 0.05:
                direction = "显著上升/推迟" if res.slope > 0 else "显著下降/提前"
                summary = f"{direction} (p<0.05)"
            elif p_val < 0.10:
                direction = "弱上升/推迟" if res.slope > 0 else "弱下降/提前"
                summary = f"{direction} (p<0.10)"
            else:
                summary = "变化趋势不显著"

            records.append(
                {
                    "veg_type": veg_type,
                    "metric": col,
                    "metric_desc": desc,
                    "n_years": int(len(x)),
                    "year_start": int(x.min()),
                    "year_end": int(x.max()),
                    "sen_slope": round(float(res.slope), 5),
                    "intercept": round(float(res.intercept), 5),
                    "kendall_tau": round(float(tau), 4) if not np.isnan(tau) else np.nan,
                    "p_value": round(float(p_val), 5) if not np.isnan(p_val) else np.nan,
                    "trend_summary": summary,
                }
            )

    return pd.DataFrame(records)


def plot_hk_evi_timeseries(
    raw_df: pd.DataFrame,
    daily_dict: dict[str, pd.DataFrame],
    output_path: Path,
    annual_df: Optional[pd.DataFrame] = None,
) -> Path:
    """绘制香港全植被多年原始 EVI 散点、上包络重构曲线及 SOS/POS/EOS 关键点。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    target_veg = "all_veg" if "all_veg" in daily_dict else next(iter(daily_dict))
    daily = daily_dict[target_veg]
    raw_sub = raw_df.loc[raw_df["veg_type"] == target_veg].copy()
    raw_sub["date"] = pd.to_datetime(raw_sub["date"])

    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=160)
    ax.scatter(
        raw_sub["date"],
        raw_sub["evi"],
        s=22,
        alpha=0.55,
        color="#6c757d",
        label="16天合成原始 EVI（Cloud Score+ 去云）",
        zorder=2,
    )
    ax.plot(
        daily["date"],
        daily["evi_smooth"],
        color="#1b7837",
        linewidth=2.2,
        label=f"{VEG_LABELS_ZH.get(target_veg, target_veg)} 上包络重构曲线",
        zorder=3,
    )

    if annual_df is not None and not annual_df.empty:
        ann_sub = annual_df.loc[
            (annual_df["veg_type"] == target_veg) & (annual_df["is_complete_year"] == True)  # noqa: E712
        ]
        if not ann_sub.empty:
            sos_dates = pd.to_datetime(ann_sub["SOS_date"])
            pos_dates = pd.to_datetime(ann_sub["POS_date"])
            eos_dates = pd.to_datetime(ann_sub["EOS_date"])

            daily_map = daily.set_index("date")["evi_smooth"]
            ax.scatter(
                sos_dates,
                daily_map.reindex(sos_dates).to_numpy(),
                marker="^",
                s=65,
                color="#2b8cbe",
                label="生长季开始 (SOS)",
                zorder=4,
            )
            ax.scatter(
                pos_dates,
                daily_map.reindex(pos_dates).to_numpy(),
                marker="*",
                s=110,
                color="#d95f02",
                label="生长季峰值 (POS)",
                zorder=5,
            )
            ax.scatter(
                eos_dates,
                daily_map.reindex(eos_dates).to_numpy(),
                marker="v",
                s=65,
                color="#7570b3",
                label="生长季结束 (EOS)",
                zorder=4,
            )

    ax.set_title("香港自然植被 Sentinel-2 L2A 长时间序列 EVI 与关键物候期", fontsize=14, pad=10)
    ax.set_xlabel("年份 / 日期", fontsize=11)
    ax.set_ylabel("EVI", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", ncol=3, frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_veg_type_seasonality(
    daily_dict: dict[str, pd.DataFrame],
    output_path: Path,
) -> Path:
    """按年积日（DOY 1–365）绘制香港不同植被类型多年平均季节曲线与标准差带。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    palette = {
        "all_veg": "#212529",
        "forest": "#1b7837",
        "shrub": "#66a61e",
        "grass": "#e6ab02",
        "mangrove": "#1f78b4",
    }

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=160)
    for veg_type, df in daily_dict.items():
        if df.empty:
            continue
        sub = df.loc[df["doy"] <= 365]
        stats = sub.groupby("doy")["evi_smooth"].agg(["mean", "std"]).reset_index()
        color = palette.get(veg_type, "#555555")
        label = VEG_LABELS_ZH.get(veg_type, veg_type)
        lw = 2.4 if veg_type == "all_veg" else 1.8

        ax.plot(stats["doy"], stats["mean"], color=color, linewidth=lw, label=label)
        std_vals = stats["std"].fillna(0.0)
        ax.fill_between(
            stats["doy"],
            stats["mean"] - std_vals,
            stats["mean"] + std_vals,
            color=color,
            alpha=0.12,
        )

    ax.set_title("香港不同自然植被类型多年平均 EVI 物候季节动态（均值 ± 1 标准差）", fontsize=13, pad=10)
    ax.set_xlabel("年积日 (DOY)", fontsize=11)
    ax.set_ylabel("重构 EVI", fontsize=11)
    ax.set_xlim(1, 365)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_phenology_trends(annual_df: pd.DataFrame, output_path: Path) -> Path:
    """绘制完整年份全植被及林地 SOS、POS、EOS、LOS 与 EVI_max 的年际演变趋势。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    complete = annual_df.loc[annual_df["is_complete_year"] == True].copy()  # noqa: E712
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160, sharex=True)

    panels = [
        (axes[0, 0], "SOS_doy", "生长季开始期 SOS (DOY)"),
        (axes[0, 1], "POS_doy", "生长季峰值期 POS (DOY)"),
        (axes[1, 0], "EOS_doy", "生长季结束期 EOS (DOY)"),
        (axes[1, 1], "EVI_max", "年度峰值 EVI (EVI_max)"),
    ]

    veg_styles = [
        ("all_veg", "#212529", "o", "-"),
        ("forest", "#1b7837", "s", "--"),
        ("shrub", "#66a61e", "^", "-."),
        ("grass", "#e6ab02", "d", ":"),
    ]

    for ax, col, title in panels:
        for veg_type, color, marker, ls in veg_styles:
            sub = complete.loc[complete["veg_type"] == veg_type].sort_values("year")
            if sub.empty:
                continue
            ax.plot(
                sub["year"],
                sub[col],
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=1.7,
                markersize=5,
                label=VEG_LABELS_ZH.get(veg_type, veg_type),
            )
            # 为全植被叠加 Theil-Sen 线性趋势虚线
            if veg_type == "all_veg" and len(sub) >= 3:
                x = sub["year"].to_numpy(dtype=float)
                y = sub[col].to_numpy(dtype=float)
                slope, intercept, _, _ = theilslopes(y, x)
                ax.plot(
                    x,
                    intercept + slope * x,
                    color="#d95f02",
                    linewidth=1.5,
                    linestyle="--",
                    label=f"全植被趋势 ({slope:+.2f}/年)",
                )

        ax.set_title(title, fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8, loc="best")

    axes[1, 0].set_xlabel("年份", fontsize=11)
    axes[1, 1].set_xlabel("年份", fontsize=11)
    fig.suptitle("香港植被年度物候参数年际变化与趋势（仅统计完整观测年份）", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def _double_logistic_fn(t: np.ndarray, w_min: float, amp: float, m_s: float, s: float, m_a: float, a: float) -> np.ndarray:
    """6 参数双逻辑斯蒂物候拟合函数（采用基线+振幅参数化以防止边界交叉）。"""
    g1 = 1.0 / (1.0 + np.exp(np.clip(-m_s * (t - s), -50.0, 50.0)))
    g2 = 1.0 / (1.0 + np.exp(np.clip(m_a * (t - a), -50.0, 50.0)))
    return w_min + amp * (g1 + g2 - 1.0)


def fit_double_logistic_annual(
    daily_year_df: pd.DataFrame,
    value_col: str = "evi_interp",
) -> dict:
    """对单年逐日序列拟合双逻辑斯蒂曲线，并基于曲率变化率提取四个物候转折点。

    四个拐点定义（Zhang et al., 2003）：
    - Greenup_doy：返青期（上升段曲率变化率极大值）
    - Maturity_doy：成熟期（上升段曲率变化率极小值）
    - Senescence_doy：衰老期（下降段曲率变化率极小值）
    - Dormancy_doy：休眠期（下降段曲率变化率极大值）
    """
    empty_res = {
        "fit_ok": False,
        "fit_R2": np.nan,
        "fit_RMSE": np.nan,
        "DL_SOS_doy": np.nan,
        "DL_POS_doy": np.nan,
        "DL_EOS_doy": np.nan,
        "DL_LOS_days": np.nan,
        "Greenup_doy": np.nan,
        "Maturity_doy": np.nan,
        "Senescence_doy": np.nan,
        "Dormancy_doy": np.nan,
        "Maturity_to_Senescence_days": np.nan,
        "doy": np.array([], dtype=int),
        "y_fit": np.array([], dtype=float),
    }
    if daily_year_df.empty or len(daily_year_df) < 120 or value_col not in daily_year_df.columns:
        return empty_res

    work = daily_year_df.sort_values("doy").reset_index(drop=True)
    t = work["doy"].to_numpy(dtype=float)
    y = work[value_col].to_numpy(dtype=float)
    if np.isnan(y).all() or np.ptp(y) < 1e-4:
        return empty_res

    w_min0 = float(np.percentile(y, 10))
    w_max0 = float(np.percentile(y, 92))
    amp0 = max(w_max0 - w_min0, 0.05)
    y_min, y_max = float(np.min(y)), float(np.max(y))
    span = max(y_max - y_min, 0.05)

    p0 = [w_min0, amp0, 0.06, 95.0, 0.06, 305.0]
    lower = [y_min - 0.3 * span, 0.005, 0.015, 15.0, 0.015, 185.0]
    upper = [y_max, 2.0 * span, 0.35, 195.0, 0.35, 362.0]

    try:
        popt, _ = curve_fit(
            _double_logistic_fn,
            t,
            y,
            p0=p0,
            bounds=(lower, upper),
            maxfev=8000,
        )
    except (RuntimeError, ValueError):
        return empty_res

    y_fit = _double_logistic_fn(t, *popt)
    ss_res = float(np.sum((y - y_fit) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y - y_fit) ** 2)))

    if r2 < 0.10:
        return empty_res

    # 在连续平滑曲线上提取 20% 动态阈值 SOS/EOS 及 POS
    pos_idx = int(np.argmax(y_fit))
    dl_pos_doy = int(t[pos_idx])
    fit_max = float(y_fit[pos_idx])
    fit_min_left = float(np.min(y_fit[: pos_idx + 1]))
    fit_min_right = float(np.min(y_fit[pos_idx:]))

    thr_l = fit_min_left + 0.20 * max(fit_max - fit_min_left, 0.0)
    sos_cands = np.where(y_fit[: pos_idx + 1] >= thr_l)[0]
    dl_sos_doy = int(t[sos_cands[0]]) if len(sos_cands) > 0 else int(t[0])

    thr_r = fit_min_right + 0.20 * max(fit_max - fit_min_right, 0.0)
    eos_cands = np.where(y_fit[pos_idx:] <= thr_r)[0]
    dl_eos_doy = int(t[pos_idx + eos_cands[0]]) if len(eos_cands) > 0 else int(t[-1])

    # 在扩展时间网格 [-30, 395] 上计算曲率变化率 K'(t)，彻底消除 1 日与 365 日端点差分伪影
    t_ext = np.arange(-30.0, 396.0)
    y_ext = _double_logistic_fn(t_ext, *popt)
    y_norm = (y_ext - np.min(y_ext)) / max(np.ptp(y_ext), 1e-6)
    tau = t_ext / 30.0
    dy = np.gradient(y_norm, tau)
    d2y = np.gradient(dy, tau)
    curvature = d2y / np.power(1.0 + dy ** 2, 1.5)
    k_prime_ext = np.gradient(curvature, tau)

    # 切回 [1, 365/366] 有效日期范围
    in_year = (t_ext >= t[0]) & (t_ext <= t[-1])
    k_prime = k_prime_ext[in_year]

    # 根据拟合参数 s（春季半高点）与 a（秋季半高点）定位 Zhang et al. (2003) 四个标准拐点：
    # 上升段：Greenup（[1, s] 内 K' 极大值），Maturity（[s, POS] 内 K' 极大值）
    # 下降段：Senescence（[POS, a] 内 K' 极小值），Dormancy（[a, end] 内 K' 极小值）
    s_param = float(popt[3])
    a_param = float(popt[5])

    up_left_mask = (t <= min(s_param, t[pos_idx]))
    up_right_mask = (t >= s_param) & (t <= t[pos_idx])
    greenup_idx = int(np.argmax(np.where(up_left_mask, k_prime, -np.inf))) if up_left_mask.any() else 0
    maturity_idx = int(np.argmax(np.where(up_right_mask, k_prime, -np.inf))) if up_right_mask.any() else pos_idx

    down_left_mask = (t >= t[pos_idx]) & (t <= a_param)
    down_right_mask = (t >= max(a_param, t[pos_idx]))
    senescence_idx = int(np.argmin(np.where(down_left_mask, k_prime, np.inf))) if down_left_mask.any() else pos_idx
    dormancy_idx = int(np.argmin(np.where(down_right_mask, k_prime, np.inf))) if down_right_mask.any() else len(t) - 1

    greenup_doy = int(t[greenup_idx])
    maturity_doy = int(max(t[maturity_idx], greenup_doy))
    senescence_doy = int(max(t[senescence_idx], maturity_doy))
    dormancy_doy = int(max(t[dormancy_idx], senescence_doy))

    return {
        "fit_ok": True,
        "fit_R2": round(r2, 4),
        "fit_RMSE": round(rmse, 5),
        "DL_SOS_doy": dl_sos_doy,
        "DL_POS_doy": dl_pos_doy,
        "DL_EOS_doy": dl_eos_doy,
        "DL_LOS_days": int(max(dl_eos_doy - dl_sos_doy, 0)),
        "Greenup_doy": greenup_doy,
        "Maturity_doy": maturity_doy,
        "Senescence_doy": senescence_doy,
        "Dormancy_doy": dormancy_doy,
        "Maturity_to_Senescence_days": int(max(senescence_doy - maturity_doy, 0)),
        "doy": t.astype(int),
        "y_fit": y_fit,
    }


def fit_double_logistic_cross_year(
    daily_df: pd.DataFrame,
    target_year: int,
    value_col: str = "evi_interp",
    pre_days: int = 60,
    post_days: int = 60,
) -> dict:
    """采用跨年窗口（前一年11月~次年3月）拟合双逻辑斯蒂曲线并提取 Zhang 四拐点。

    解决亚热带常绿林冬季谷底横跨元旦导致单自然年 Dormancy 贴死年末边界的问题。
    """
    empty_res = {
        "fit_ok": False,
        "fit_R2": np.nan,
        "fit_RMSE": np.nan,
        "DL_SOS_doy": np.nan,
        "DL_POS_doy": np.nan,
        "DL_EOS_doy": np.nan,
        "DL_LOS_days": np.nan,
        "Greenup_doy": np.nan,
        "Maturity_doy": np.nan,
        "Senescence_doy": np.nan,
        "Dormancy_doy": np.nan,
        "Maturity_to_Senescence_days": np.nan,
        "doy": np.array([], dtype=int),
        "y_fit": np.array([], dtype=float),
    }
    if daily_df.empty or value_col not in daily_df.columns:
        return empty_res

    work = daily_df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    jan1 = pd.Timestamp(f"{target_year}-01-01")
    next_jan1 = pd.Timestamp(f"{target_year + 1}-01-01")
    year_len = int((next_jan1 - jan1).days)

    work["rel_doy"] = (work["date"] - jan1).dt.days + 1
    win = work.loc[(work["rel_doy"] >= 1 - pre_days) & (work["rel_doy"] <= year_len + post_days)].sort_values("rel_doy")
    in_yr = win.loc[(win["rel_doy"] >= 1) & (win["rel_doy"] <= year_len)]
    if len(in_yr) < 120:
        return empty_res

    t_win = win["rel_doy"].to_numpy(dtype=float)
    y_win = win[value_col].to_numpy(dtype=float)
    t_yr = in_yr["rel_doy"].to_numpy(dtype=float)
    y_yr = in_yr[value_col].to_numpy(dtype=float)

    if np.isnan(y_win).all() or np.ptp(y_win) < 1e-4:
        return empty_res

    w_min0 = float(np.percentile(y_win, 10))
    w_max0 = float(np.percentile(y_win, 92))
    amp0 = max(w_max0 - w_min0, 0.05)
    y_min, y_max = float(np.min(y_win)), float(np.max(y_win))
    span = max(y_max - y_min, 0.05)

    p0 = [w_min0, amp0, 0.06, 95.0, 0.06, 315.0]
    lower = [y_min - 0.3 * span, 0.005, 0.015, 10.0, 0.015, 195.0]
    upper = [y_max, 2.0 * span, 0.35, 195.0, 0.35, 420.0]

    try:
        popt, _ = curve_fit(
            _double_logistic_fn,
            t_win,
            y_win,
            p0=p0,
            bounds=(lower, upper),
            maxfev=8000,
        )
    except (RuntimeError, ValueError):
        return empty_res

    y_yr_fit = _double_logistic_fn(t_yr, *popt)
    ss_res = float(np.sum((y_yr - y_yr_fit) ** 2))
    ss_tot = float(np.sum((y_yr - np.mean(y_yr)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y_yr - y_yr_fit) ** 2)))
    if r2 < 0.10:
        return empty_res

    # 在连续跨年网格 [-60, 440] 上计算光滑曲率变化率 K'(t)，允许 Dormancy 自然跨越元旦
    t_ext = np.arange(-60.0, 441.0)
    y_ext = _double_logistic_fn(t_ext, *popt)
    y_norm = (y_ext - np.min(y_ext)) / max(np.ptp(y_ext), 1e-6)
    tau = t_ext / 30.0
    dy = np.gradient(y_norm, tau)
    d2y = np.gradient(dy, tau)
    curvature = d2y / np.power(1.0 + dy ** 2, 1.5)
    k_prime_ext = np.gradient(curvature, tau)

    # 限制分析搜索域在 [-30, 425] 以远离两端扩展边界
    valid_grid = (t_ext >= -30.0) & (t_ext <= 425.0)
    t_g = t_ext[valid_grid]
    y_g = y_ext[valid_grid]
    kp_g = k_prime_ext[valid_grid]

    pos_idx_g = int(np.argmax(y_g))
    dl_pos_doy = int(t_g[pos_idx_g])
    fit_max = float(y_g[pos_idx_g])
    fit_min_left = float(np.min(y_g[: pos_idx_g + 1]))
    fit_min_right = float(np.min(y_g[pos_idx_g:]))

    thr_l = fit_min_left + 0.20 * max(fit_max - fit_min_left, 0.0)
    sos_cands = np.where(y_g[: pos_idx_g + 1] >= thr_l)[0]
    dl_sos_doy = int(t_g[sos_cands[0]]) if len(sos_cands) > 0 else int(t_g[0])

    thr_r = fit_min_right + 0.20 * max(fit_max - fit_min_right, 0.0)
    eos_cands = np.where(y_g[pos_idx_g:] <= thr_r)[0]
    dl_eos_doy = int(t_g[pos_idx_g + eos_cands[0]]) if len(eos_cands) > 0 else int(t_g[-1])

    s_param = float(popt[3])
    a_param = float(popt[5])

    up_left_mask = (t_g >= -15) & (t_g <= min(s_param, t_g[pos_idx_g]))
    up_right_mask = (t_g >= s_param) & (t_g <= t_g[pos_idx_g])
    greenup_idx = int(np.argmax(np.where(up_left_mask, kp_g, -np.inf))) if up_left_mask.any() else 0
    maturity_idx = int(np.argmax(np.where(up_right_mask, kp_g, -np.inf))) if up_right_mask.any() else pos_idx_g

    down_left_mask = (t_g >= t_g[pos_idx_g]) & (t_g <= a_param)
    down_right_mask = (t_g >= max(a_param, t_g[pos_idx_g])) & (t_g <= 415)
    senescence_idx = int(np.argmin(np.where(down_left_mask, kp_g, np.inf))) if down_left_mask.any() else pos_idx_g
    dormancy_idx = int(np.argmin(np.where(down_right_mask, kp_g, np.inf))) if down_right_mask.any() else len(t_g) - 1

    greenup_doy = int(t_g[greenup_idx])
    maturity_doy = int(max(t_g[maturity_idx], greenup_doy))
    senescence_doy = int(max(t_g[senescence_idx], maturity_doy))
    dormancy_doy = int(max(t_g[dormancy_idx], senescence_doy))

    return {
        "fit_ok": True,
        "fit_R2": round(r2, 4),
        "fit_RMSE": round(rmse, 5),
        "DL_SOS_doy": dl_sos_doy,
        "DL_POS_doy": dl_pos_doy,
        "DL_EOS_doy": dl_eos_doy,
        "DL_LOS_days": int(max(dl_eos_doy - dl_sos_doy, 0)),
        "Greenup_doy": greenup_doy,
        "Maturity_doy": maturity_doy,
        "Senescence_doy": senescence_doy,
        "Dormancy_doy": dormancy_doy,
        "Maturity_to_Senescence_days": int(max(senescence_doy - maturity_doy, 0)),
        "doy": t_yr.astype(int),
        "y_fit": y_yr_fit,
    }


def extract_ensemble_phenology(
    raw_df: pd.DataFrame,
    value_col: str = "EVI",
    veg_type: str = "all_veg",
    min_valid_periods: int = 10,
    min_span_days: int = 260,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """针对指定指数与植被类型执行同定义物候集合反演并单独输出 50% 阈值中点。

    修正说明（v2.0）：
    - SOS_mean/SOS_std、EOS_mean/EOS_std 仅聚合相同 20% 动态阈值定义下的 3 种平滑/拟合算法：
      savgol_20、harmonic_20、double_logistic_20；
    - savgol_50 单独作为 Mid_Greenup_doy / Mid_Senescence_doy 输出，不混入 20% 集合标准差；
    - Double Logistic 使用跨年窗口避免 Dormancy 贴死年末边界。
    """
    work_raw = raw_df.copy()
    if "veg_type" in work_raw.columns:
        work_raw = work_raw.loc[work_raw["veg_type"] == veg_type].copy()

    work_raw = work_raw.dropna(subset=["date", value_col]).copy()
    if work_raw.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    daily_sg = reconstruct_daily_evi(work_raw, method="savgol_envelope", value_col=value_col)
    daily_hm = reconstruct_daily_evi(work_raw, method="harmonic", value_col=value_col)

    ann_sg20 = extract_annual_phenology(
        daily_sg, work_raw, threshold=0.20, min_valid_periods=min_valid_periods, min_span_days=min_span_days
    )
    ann_sg50 = extract_annual_phenology(
        daily_sg, work_raw, threshold=0.50, min_valid_periods=min_valid_periods, min_span_days=min_span_days
    )
    ann_hm20 = extract_annual_phenology(
        daily_hm, work_raw, threshold=0.20, min_valid_periods=min_valid_periods, min_span_days=min_span_days
    )

    ann_sg20["method"] = "savgol_20"
    ann_sg50["method"] = "savgol_50"
    ann_hm20["method"] = "harmonic_20"

    dl_rows: list[dict] = []
    dl_curves: dict[int, pd.DataFrame] = {}
    for year, grp in daily_sg.groupby("year"):
        dl_res = fit_double_logistic_cross_year(daily_sg, target_year=int(year), value_col="evi_interp")
        meta = ann_sg20.loc[ann_sg20["year"] == int(year)]
        is_comp = bool(meta["is_complete_year"].iloc[0]) if not meta.empty else False

        dl_rows.append(
            {
                "veg_type": veg_type,
                "year": int(year),
                "SOS_doy": dl_res["DL_SOS_doy"],
                "POS_doy": dl_res["DL_POS_doy"],
                "EOS_doy": dl_res["DL_EOS_doy"],
                "LOS_days": dl_res["DL_LOS_days"],
                "Greenup_doy": dl_res["Greenup_doy"],
                "Maturity_doy": dl_res["Maturity_doy"],
                "Senescence_doy": dl_res["Senescence_doy"],
                "Dormancy_doy": dl_res["Dormancy_doy"],
                "Maturity_to_Senescence_days": dl_res["Maturity_to_Senescence_days"],
                "DL_R2": dl_res["fit_R2"],
                "DL_RMSE": dl_res["fit_RMSE"],
                "is_complete_year": is_comp,
                "method": "double_logistic_20",
            }
        )
        if dl_res["fit_ok"]:
            dl_curves[int(year)] = pd.DataFrame(
                {
                    "date": pd.to_datetime(grp["date"]).to_numpy(),
                    "doy": dl_res["doy"],
                    "y_dl": dl_res["y_fit"],
                }
            )

    ann_dl = pd.DataFrame(dl_rows)
    base_cols = ["veg_type", "year", "SOS_doy", "POS_doy", "EOS_doy", "LOS_days", "is_complete_year", "method"]
    # 仅将同一 20% 阈值定义下的 3 种方法纳入集合统计
    detail_20_df = pd.concat(
        [ann_sg20[base_cols], ann_hm20[base_cols], ann_dl[base_cols]],
        ignore_index=True,
    )
    detail_20_df["index_name"] = value_col

    summary_rows: list[dict] = []
    for year, grp in detail_20_df.groupby("year"):
        comp = bool(grp["is_complete_year"].iloc[0])
        dl_info = ann_dl.loc[ann_dl["year"] == int(year)].iloc[0]
        sg20_info = ann_sg20.loc[ann_sg20["year"] == int(year)].iloc[0]
        sg50_info = ann_sg50.loc[ann_sg50["year"] == int(year)].iloc[0]

        sos_vals = grp["SOS_doy"].dropna().to_numpy(dtype=float)
        pos_vals = grp["POS_doy"].dropna().to_numpy(dtype=float)
        eos_vals = grp["EOS_doy"].dropna().to_numpy(dtype=float)
        los_vals = grp["LOS_days"].dropna().to_numpy(dtype=float)

        summary_rows.append(
            {
                "index_name": value_col,
                "veg_type": veg_type,
                "year": int(year),
                "is_complete_year": comp,
                "SOS_mean": round(float(np.mean(sos_vals)), 1) if len(sos_vals) else np.nan,
                "SOS_std": round(float(np.std(sos_vals)), 1) if len(sos_vals) else np.nan,
                "POS_mean": round(float(np.mean(pos_vals)), 1) if len(pos_vals) else np.nan,
                "EOS_mean": round(float(np.mean(eos_vals)), 1) if len(eos_vals) else np.nan,
                "EOS_std": round(float(np.std(eos_vals)), 1) if len(eos_vals) else np.nan,
                "LOS_mean": round(float(np.mean(los_vals)), 1) if len(los_vals) else np.nan,
                "LOS_std": round(float(np.std(los_vals)), 1) if len(los_vals) else np.nan,
                "Mid_Greenup_doy": int(sg50_info["SOS_doy"]),
                "Mid_Senescence_doy": int(sg50_info["EOS_doy"]),
                "Index_max_sg": sg20_info["EVI_max"],
                "Amplitude_sg": sg20_info["Amplitude"],
                "Greenup_doy": dl_info["Greenup_doy"],
                "Maturity_doy": dl_info["Maturity_doy"],
                "Senescence_doy": dl_info["Senescence_doy"],
                "Dormancy_doy": dl_info["Dormancy_doy"],
                "Maturity_to_Senescence_days": dl_info["Maturity_to_Senescence_days"],
                "DL_R2": dl_info["DL_R2"],
                "DL_RMSE": dl_info["DL_RMSE"],
            }
        )

    ensemble_summary_df = pd.DataFrame(summary_rows).sort_values("year").reset_index(drop=True)
    detail_all_df = pd.concat([detail_20_df, ann_sg50[base_cols].assign(index_name=value_col)], ignore_index=True)
    curves_dict = {
        "raw": work_raw,
        "daily_sg": daily_sg,
        "daily_hm": daily_hm,
        "dl_curves": dl_curves,
    }
    return detail_all_df, ensemble_summary_df, curves_dict


def run_sampling_sensitivity_analysis(raw_evi_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """定量检验 2017-2026（含早期稀疏采样）与 2019-2026（稳定期）的趋势一致性及采样偏差相关性。"""
    work = raw_evi_df.copy()
    work["date"] = pd.to_datetime(work["date"])

    val_col = "evi" if "evi" in work.columns else "EVI"
    veg_types = [v for v in ["all_veg", "forest", "shrub", "grass", "mangrove"] if v in work["veg_type"].unique()]

    annual_frames: list[pd.DataFrame] = []
    for veg in veg_types:
        sub = work.loc[work["veg_type"] == veg]
        daily = reconstruct_daily_evi(sub, method="savgol_envelope", value_col=val_col)
        daily["veg_type"] = veg
        ann = extract_annual_phenology(daily, sub, threshold=0.20)
        annual_frames.append(ann)

    annual_full_df = pd.concat(annual_frames, ignore_index=True)
    complete = annual_full_df.loc[annual_full_df["is_complete_year"] == True].copy()  # noqa: E712

    report_rows: list[dict] = []
    for veg in veg_types:
        sub_veg = complete.loc[complete["veg_type"] == veg].sort_values("year")
        for period_label, min_yr in [("2017-2026 (含早期稀疏期)", 2017), ("2019-2026 (双星稳定期)", 2019)]:
            sub_p = sub_veg.loc[sub_veg["year"] >= min_yr]
            if len(sub_p) < 3:
                continue

            x = sub_p["year"].to_numpy(dtype=float)
            obs_n = sub_p["valid_periods"].to_numpy(dtype=float)

            for metric in ["SOS_doy", "POS_doy", "EOS_doy", "LOS_days", "EVI_max"]:
                y = sub_p[metric].to_numpy(dtype=float)
                res = theilslopes(y, x)
                tau, p_val = kendalltau(x, y)

                # 计算该指标与年内有效采样期数之间的 Spearman 相关性，判断采样密度是否系统性扭曲指标
                if np.ptp(obs_n) > 0 and np.ptp(y) > 0:
                    sp_rho, sp_p = spearmanr(obs_n, y)
                else:
                    sp_rho, sp_p = np.nan, np.nan

                report_rows.append(
                    {
                        "veg_type": veg,
                        "period": period_label,
                        "n_years": int(len(sub_p)),
                        "metric": metric,
                        "sen_slope": round(float(res.slope), 4),
                        "kendall_tau": round(float(tau), 4) if not np.isnan(tau) else np.nan,
                        "p_value": round(float(p_val), 5) if not np.isnan(p_val) else np.nan,
                        "is_sig_005": bool(p_val < 0.05) if not np.isnan(p_val) else False,
                        "obs_spearman_rho": round(float(sp_rho), 4) if not np.isnan(sp_rho) else np.nan,
                        "obs_spearman_p": round(float(sp_p), 5) if not np.isnan(sp_p) else np.nan,
                    }
                )

    sensitivity_df = pd.DataFrame(report_rows)
    return annual_full_df, sensitivity_df


def plot_sampling_sensitivity(
    annual_full_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """绘制采样密度敏感性核查图：对比 2017-2026 与 2019-2026 SOS 趋势及观测期数偏差。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sub = annual_full_df.loc[
        (annual_full_df["veg_type"] == "all_veg") & (annual_full_df["is_complete_year"] == True)  # noqa: E712
    ].sort_values("year")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=160)

    # 左图：全期 vs 稳定期 SOS 年际趋势对比
    ax1.plot(sub["year"], sub["SOS_doy"], "o-", color="#212529", lw=2, label="全自然植被 SOS_doy")
    for yr, val, n_obs in zip(sub["year"], sub["SOS_doy"], sub["valid_periods"]):
        ax1.annotate(f"n={int(n_obs)}", (yr, val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    for label, min_yr, color, ls in [
        ("2017-2026 (含早期稀疏期)", 2017, "#d95f02", "--"),
        ("2019-2026 (双星稳定期)", 2019, "#1b7837", "-."),
    ]:
        sp = sub.loc[sub["year"] >= min_yr]
        if len(sp) >= 3:
            x = sp["year"].to_numpy(dtype=float)
            y = sp["SOS_doy"].to_numpy(dtype=float)
            res = theilslopes(y, x)
            _, p_val = kendalltau(x, y)
            ax1.plot(
                x,
                res.intercept + res.slope * x,
                color=color,
                linestyle=ls,
                lw=2,
                label=f"{label}: {res.slope:+.2f}天/年 (p={p_val:.3f})",
            )

    ax1.axvspan(2016.7, 2018.5, color="#ffe8cc", alpha=0.5, label="早期单星稀疏采样区")
    ax1.set_title("敏感性对比：2017-2026 与 2019-2026 SOS 趋势", fontsize=12)
    ax1.set_xlabel("年份", fontsize=10)
    ax1.set_ylabel("生长季开始期 SOS (DOY)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5, loc="lower right")

    # 右图：年内有效观测期数 vs SOS_doy
    x_obs = sub["valid_periods"].to_numpy(dtype=float)
    y_sos = sub["SOS_doy"].to_numpy(dtype=float)
    colors = ["#d95f02" if yr < 2019 else "#1b7837" for yr in sub["year"]]
    ax2.scatter(x_obs, y_sos, c=colors, s=75, edgecolors="k", linewidths=0.6, zorder=3)
    for yr, xv, yv in zip(sub["year"], x_obs, y_sos):
        ax2.annotate(str(int(yr)), (xv, yv), textcoords="offset points", xytext=(5, 4), fontsize=8.5)

    if len(x_obs) >= 3 and np.ptp(x_obs) > 0:
        rho, sp_p = spearmanr(x_obs, y_sos)
        coef = np.polyfit(x_obs, y_sos, 1)
        x_line = np.linspace(x_obs.min(), x_obs.max(), 50)
        ax2.plot(
            x_line,
            coef[0] * x_line + coef[1],
            color="#495057",
            linestyle="--",
            lw=1.6,
            label=f"Spearman ρ={rho:+.2f} (p={sp_p:.3f})",
        )
        ax2.legend(fontsize=9, loc="lower right")

    ax2.set_title("观测密度偏差诊断：有效合成期数 vs SOS_doy", fontsize=12)
    ax2.set_xlabel("当年有效 16 天合成期数 (valid_periods)", fontsize=10)
    ax2.set_ylabel("生长季开始期 SOS (DOY)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle("香港 Sentinel-2 采样密度偏差敏感性核查（2017-2026）", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_multi_index_seasonality(veg_df: pd.DataFrame, output_path: Path) -> Path:
    """绘制 4 指数（EVI/kNDVI/NDRE/CIre）分植被多年平均季节动态与归一化相位对比。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    indices = ["EVI", "kNDVI", "NDRE", "CIre"]
    veg_palette = {
        "all_veg": "#212529",
        "forest": "#1b7837",
        "shrub": "#66a61e",
        "grass": "#e6ab02",
        "mangrove": "#1f78b4",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160, sharex=True)
    axes_flat = axes.ravel()

    # 同步收集全部自然植被在四指数上的均值曲线用于补充归一化相位洞察
    for ax, idx_name in zip(axes_flat, indices):
        for veg_type, color in veg_palette.items():
            sub_raw = veg_df.loc[veg_df["veg_type"] == veg_type]
            if sub_raw.empty or idx_name not in sub_raw.columns:
                continue
            daily = reconstruct_daily_evi(sub_raw, method="savgol_envelope", value_col=idx_name)
            if daily.empty:
                continue
            # 仅统计全年观测天数 >= 350 的完整自然年，彻底消除末尾残缺年引发的 DOY 340 阶梯跳变
            yr_counts = daily.groupby("year")["doy"].nunique()
            full_yrs = yr_counts[yr_counts >= 350].index.tolist()
            sub_clean = daily.loc[daily["year"].isin(full_yrs) & (daily["doy"] <= 365)]
            if sub_clean.empty:
                continue
            doy_stats = sub_clean.groupby("doy")["evi_smooth"].agg(["mean", "std"]).reset_index()
            lw = 2.3 if veg_type == "all_veg" else 1.6
            ax.plot(doy_stats["doy"], doy_stats["mean"], color=color, lw=lw, label=VEG_LABELS_ZH.get(veg_type, veg_type))
            if veg_type == "all_veg":
                ax.fill_between(
                    doy_stats["doy"],
                    doy_stats["mean"] - doy_stats["std"].fillna(0),
                    doy_stats["mean"] + doy_stats["std"].fillna(0),
                    color=color,
                    alpha=0.10,
                )

        ax.set_title(f"{idx_name} 完整年平均季节动态 (2019-2025)", fontsize=11.5)
        ax.set_ylabel(idx_name, fontsize=10)
        ax.set_xlim(1, 365)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=8, loc="best")

    axes[1, 0].set_xlabel("年积日 (DOY)", fontsize=10.5)
    axes[1, 1].set_xlabel("年积日 (DOY)", fontsize=10.5)
    fig.suptitle("香港多年稳定自然植被四指数（传统+红边+核指数）季节物候曲线对比", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_ensemble_phenology(
    ensemble_summary_df: pd.DataFrame,
    curves_dict: dict,
    output_path: Path,
    example_year: int = 2024,
) -> Path:
    """绘制典型年份 Double Logistic 四拐点拟合图及多年跨算法集合不确定性带。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8.5), dpi=160)

    # 上图：典型完整年的原始散点、上包络滤波、Double Logistic 拟合与四拐点
    raw = curves_dict["raw"].copy()
    raw["date"] = pd.to_datetime(raw["date"])
    daily_sg = curves_dict["daily_sg"]
    dl_curves = curves_dict["dl_curves"]

    target_yr = example_year if example_year in dl_curves else (max(dl_curves.keys()) if dl_curves else None)
    if target_yr is not None:
        raw_y = raw.loc[raw["date"].dt.year == target_yr].copy()
        raw_y["doy"] = raw_y["date"].dt.day_of_year
        sg_y = daily_sg.loc[daily_sg["year"] == target_yr]
        dl_y = dl_curves[target_yr]
        idx_col = "EVI" if "EVI" in raw_y.columns else ("evi" if "evi" in raw_y.columns else raw_y.columns[-1])

        ax1.scatter(raw_y["doy"], raw_y[idx_col], color="#6c757d", s=35, alpha=0.65, label=f"{target_yr} 原始 16 天观测")
        ax1.plot(sg_y["doy"], sg_y["evi_smooth"], color="#1b7837", lw=2.0, label="上包络 Savitzky-Golay 曲线")
        ax1.plot(dl_y["doy"], dl_y["y_dl"], color="#d95f02", lw=2.2, linestyle="--", label="Double Logistic 拟合曲线")

        row_y = ensemble_summary_df.loc[ensemble_summary_df["year"] == target_yr].iloc[0]
        tp_points = [
            ("Greenup_doy", "返青 Greenup", "#2b8cbe", "^"),
            ("Maturity_doy", "成熟 Maturity", "#1b7837", "s"),
            ("Senescence_doy", "衰老 Senescence", "#e6ab02", "d"),
            ("Dormancy_doy", "休眠 Dormancy", "#7570b3", "v"),
        ]
        dl_map = dl_y.set_index("doy")["y_dl"]
        max_dl_doy = int(dl_map.index.max())
        for col, lbl, clr, mk in tp_points:
            d_val = row_y[col]
            if np.isnan(d_val):
                continue
            d_int = int(d_val)
            if d_int in dl_map.index:
                yv = float(dl_map.loc[d_int])
                ax1.scatter([d_int], [yv], color=clr, marker=mk, s=90, zorder=5, label=f"{lbl} (DOY={d_int})")
            elif d_int > max_dl_doy:
                yv = float(dl_map.loc[max_dl_doy])
                ax1.scatter(
                    [max_dl_doy],
                    [yv],
                    facecolors="none",
                    edgecolors=clr,
                    linewidths=2.0,
                    marker=mk,
                    s=95,
                    zorder=5,
                    label=f"{lbl} (跨年 DOY={d_int})",
                )

        ax1.set_title(
            f"典型年份 ({target_yr}) 跨年 Double Logistic 拟合与 Zhang 四拐点（R²={row_y['DL_R2']:.3f}）",
            fontsize=12,
        )
        ax1.set_xlabel("年积日 (DOY)", fontsize=10)
        ax1.set_ylabel(str(row_y["index_name"]), fontsize=10)
        ax1.set_xlim(1, 366)
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="lower center", ncol=3, fontsize=8.5, frameon=True)

    # 下图：同 20% 阈值定义下 3 种平滑/拟合算法的 SOS / EOS 集合均值与 ±1 SD 不确定性区间
    comp = ensemble_summary_df.loc[ensemble_summary_df["is_complete_year"] == True].sort_values("year")  # noqa: E712
    if not comp.empty:
        yrs = comp["year"].to_numpy()
        ax2.plot(yrs, comp["SOS_mean"], "o-", color="#2b8cbe", lw=2, label="SOS 集合均值 (20% 阈值, 3算法)")
        ax2.fill_between(
            yrs,
            comp["SOS_mean"] - comp["SOS_std"].fillna(0),
            comp["SOS_mean"] + comp["SOS_std"].fillna(0),
            color="#2b8cbe",
            alpha=0.20,
            label="SOS ±1 SD 平滑方法不确定性",
        )
        if "Mid_Greenup_doy" in comp.columns:
            ax2.plot(yrs, comp["Mid_Greenup_doy"], "^:", color="#08519c", lw=1.4, label="50% 阈值返青中点 (Mid-Greenup)")
        ax2.plot(yrs, comp["EOS_mean"], "s-", color="#7570b3", lw=2, label="EOS 集合均值 (20% 阈值, 3算法)")
        ax2.fill_between(
            yrs,
            comp["EOS_mean"] - comp["EOS_std"].fillna(0),
            comp["EOS_mean"] + comp["EOS_std"].fillna(0),
            color="#7570b3",
            alpha=0.20,
            label="EOS ±1 SD 平滑方法不确定性",
        )
        ax2.set_title("同定义物候（20% 阈值：SG20 / Harmonic / Double Logistic）集合估计与不确定性", fontsize=12)
        ax2.set_xlabel("年份", fontsize=10)
        ax2.set_ylabel("年积日 (DOY)", fontsize=10)
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(loc="center right", ncol=2, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_topo_effects(
    topo_annual_df: pd.DataFrame,
    topo_daily_dict: dict[str, pd.DataFrame],
    output_path: Path,
) -> Path:
    """绘制 DEM 海拔梯度与阴阳坡向对香港植被 EVI 及物候参数的影响。"""
    _configure_cn_font()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    elev_palette = {"elev_low": "#66a61e", "elev_mid": "#1b7837", "elev_high": "#00441b"}
    for zname, clr in elev_palette.items():
        if zname not in topo_daily_dict or topo_daily_dict[zname].empty:
            continue
        df = topo_daily_dict[zname]
        stats = df.loc[df["doy"] <= 365].groupby("doy")["evi_smooth"].mean().reset_index()
        sub_ann = topo_annual_df.loc[
            (topo_annual_df["zone_name"] == zname) & (topo_annual_df["is_complete_year"] == True)  # noqa: E712
        ]
        sos_m = sub_ann["SOS_doy"].mean() if not sub_ann.empty else np.nan
        eos_m = sub_ann["EOS_doy"].mean() if not sub_ann.empty else np.nan
        lbl = f"{ELEV_LABELS_ZH.get(zname, zname)} (SOS={sos_m:.0f}, EOS={eos_m:.0f})"
        ax1.plot(stats["doy"], stats["evi_smooth"], color=clr, lw=2.1, label=lbl)

    ax1.set_title("海拔垂直梯度对 EVI 季节曲线与物候期的影响", fontsize=12)
    ax1.set_xlabel("年积日 (DOY)", fontsize=10)
    ax1.set_ylabel("重构 EVI", fontsize=10)
    ax1.set_xlim(1, 365)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5, loc="best")

    aspect_palette = {"aspect_south": "#d95f02", "aspect_north": "#2b8cbe"}
    for zname, clr in aspect_palette.items():
        if zname not in topo_daily_dict or topo_daily_dict[zname].empty:
            continue
        df = topo_daily_dict[zname]
        stats = df.loc[df["doy"] <= 365].groupby("doy")["evi_smooth"].mean().reset_index()
        sub_ann = topo_annual_df.loc[
            (topo_annual_df["zone_name"] == zname) & (topo_annual_df["is_complete_year"] == True)  # noqa: E712
        ]
        sos_m = sub_ann["SOS_doy"].mean() if not sub_ann.empty else np.nan
        eos_m = sub_ann["EOS_doy"].mean() if not sub_ann.empty else np.nan
        lbl = f"{ASPECT_LABELS_ZH.get(zname, zname)} (SOS={sos_m:.0f}, EOS={eos_m:.0f})"
        ax2.plot(stats["doy"], stats["evi_smooth"], color=clr, lw=2.1, label=lbl)

    ax2.set_title("山地阴阳坡向差异对 EVI 季节曲线与冬季光照效应的影响", fontsize=12)
    ax2.set_xlabel("年积日 (DOY)", fontsize=10)
    ax2.set_ylabel("重构 EVI", fontsize=10)
    ax2.set_xlim(1, 365)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5, loc="best")

    fig.suptitle("香港山地地形（海拔 × 坡向）对植被物候与冬季太阳辐射阴影效应的分层检验", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
