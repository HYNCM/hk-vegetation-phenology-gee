"""Generate 7 publication-grade (300 DPI) English figures for MDPI Remote Sensing (Hong Kong phenology 2000-2025)."""

from __future__ import annotations

from pathlib import Path
import sys

import geopandas as gpd
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, theilslopes

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gee_ts.attribution import benjamini_hochberg_fdr


def configure_pub_style() -> None:
    """Configure publication-grade English matplotlib typography for MDPI Remote Sensing."""
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["axes.linewidth"] = 0.85
    matplotlib.rcParams["xtick.major.width"] = 0.8
    matplotlib.rcParams["ytick.major.width"] = 0.8
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42


def detrend_1d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linearly detrend 1D array y against x."""
    sl, ic = np.polyfit(x, y, 1)
    return y - (sl * x + ic)


def _add_scalebar_and_north(ax, x_min: float, x_max: float, y_min: float, y_max: float) -> None:
    """Add 10 km scale bar and north arrow to UTM 50N Hong Kong maps."""
    sb_x0 = x_max - 15500.0
    sb_x1 = sb_x0 + 10000.0
    sb_y = y_min - 1800.0
    ax.plot([sb_x0, sb_x1], [sb_y, sb_y], color="#212529", lw=2.3, zorder=6)
    ax.text(
        0.5 * (sb_x0 + sb_x1), sb_y + 900.0, "10 km",
        ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], zorder=6,
    )
    na_x = x_min + 4500.0
    na_y = y_max - 6500.0
    ax.annotate(
        "N", xy=(na_x, na_y + 3300.0), xytext=(na_x, na_y),
        arrowprops=dict(facecolor="#212529", width=1.6, headwidth=6.0, headlength=6.5),
        ha="center", va="center", fontsize=8.8, fontweight="bold", zorder=6,
    )


def plot_fig1_study_area(data_dir: Path, fig_dir: Path) -> Path:
    """Figure 1: Hong Kong SRTM 60 m topography, meteorological stations, and five-fold stable mask."""
    hk_gdf = gpd.read_file(data_dir / "hong_kong.geojson").to_crs(epsg=32650)
    with np.load(data_dir / "hk_phenology_60m_2000_2025_cube.npz") as zf:
        x_arr = zf["static_x"]
        y_arr = zf["static_y"]
        elev = zf["static_elev"]
        lc = np.rint(zf["static_lc"]).astype(int)
        lt_mask = zf["static_lt_mask"] > 0.5

    valid_xy = (x_arr > 0) & (y_arr > 0)
    dx = 60.0
    x_min = float(np.min(x_arr[valid_xy])) - 0.5 * dx
    x_max = float(np.max(x_arr[valid_xy])) + 0.5 * dx
    y_min = float(np.min(y_arr[valid_xy])) - 0.5 * dx
    y_max = float(np.max(y_arr[valid_xy])) + 0.5 * dx
    origin = "upper" if y_arr[0, 0] > y_arr[-1, 0] else "lower"
    extent = [x_min, x_max, y_min, y_max]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.7), dpi=300)

    # Panel (a): SRTM Elevation + Landmarks + HKO / King's Park Stations
    elev_plot = np.where(elev > -900.0, np.clip(elev, 0.0, 950.0), np.nan)
    hk_gdf.plot(ax=ax1, facecolor="#e9ecef", edgecolor="#495057", linewidth=0.65, zorder=1)
    im1 = ax1.imshow(elev_plot, cmap="terrain", vmin=0.0, vmax=900.0, extent=extent, origin=origin, interpolation="nearest", zorder=2)
    hk_gdf.boundary.plot(ax=ax1, edgecolor="#212529", linewidth=0.6, zorder=3)

    peaks = [
        ("Tai Mo Shan\n(957 m)", 203840, 2481234, (0, 12), False),
        ("Lantau Peak\n(934 m)", 182502, 2463855, (-6, 12), False),
        ("Ma On Shan\n(702 m)", 217174, 2480641, (10, 10), False),
        ("Sai Kung", 224118, 2481778, (12, -8), False),
        ("Shing Mun", 206020, 2478233, (24, -14), True),
    ]
    for lbl, px, py, (dx_pt, dy_pt), use_arrow in peaks:
        ax1.scatter(px, py, marker="^", s=34, color="#212529", edgecolor="white", linewidth=0.7, zorder=6)
        ax1.annotate(
            lbl, xy=(px, py), xytext=(dx_pt, dy_pt), textcoords="offset points",
            fontsize=7.3, fontweight="bold", color="#212529", ha="center",
            arrowprops=dict(arrowstyle="-", color="#212529", lw=0.7) if use_arrow else None,
            path_effects=[pe.withStroke(linewidth=2.3, foreground="white")], zorder=7,
        )

    # HKO HQ & King's Park stations
    ax1.scatter(208855, 2468970, marker="*", s=110, color="#c92a2a", edgecolor="white", linewidth=0.7, zorder=7, label="HKO Headquarters")
    ax1.scatter(208732, 2470080, marker="P", s=55, color="#e67700", edgecolor="white", linewidth=0.7, zorder=7, label="King's Park Station")
    ax1.annotate(
        "HKO HQ / King's Park", xy=(208855, 2468970), xytext=(12, -16), textcoords="offset points",
        fontsize=7.4, fontweight="bold", color="#c92a2a",
        arrowprops=dict(arrowstyle="-", color="#c92a2a", lw=0.8),
        path_effects=[pe.withStroke(linewidth=2.4, foreground="white")], zorder=7,
    )

    _add_scalebar_and_north(ax1, x_min, x_max, y_min, y_max)
    ax1.text(
        0.025, 0.04,
        "Stable Veg. Terrain:\nMedian Elev. = 146.0 m\nSlope ≥ 10° = 81.37%",
        transform=ax1.transAxes, fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#adb5bd", alpha=0.92), zorder=6,
    )
    ax1.set_title("(a) Study Domain, SRTM Topography, and HKO Stations", fontsize=10.6, fontweight="bold", loc="left")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)
    cbar1 = fig.colorbar(im1, ax=ax1, shrink=0.78, pad=0.02)
    cbar1.set_label("Elevation (m a.s.l.)", fontsize=9.0)

    # Panel (b): Five-Fold Locked Stable Natural Vegetation Mask
    # Codes: 0 = Excluded/Urban/Disturbed (inside land), 1 = Forest (LC 10), 2 = Grassland (LC 30), 3 = Mangrove (LC 95)
    land_mask = elev > -900.0
    cls_map = np.full(elev.shape, np.nan, dtype=float)
    cls_map[land_mask] = 0.0
    cls_map[lt_mask & (lc == 10)] = 1.0
    cls_map[lt_mask & (lc == 30)] = 2.0
    cls_map[lt_mask & (lc == 95)] = 3.0

    cmap_mask = mcolors.ListedColormap(["#dee2e6", "#1b7837", "#d9a441", "#0b7285"])
    norm_mask = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_mask.N)

    hk_gdf.plot(ax=ax2, facecolor="#f8f9fa", edgecolor="#495057", linewidth=0.65, zorder=1)
    ax2.imshow(cls_map, cmap=cmap_mask, norm=norm_mask, extent=extent, origin=origin, interpolation="nearest", zorder=2)
    hk_gdf.boundary.plot(ax=ax2, edgecolor="#212529", linewidth=0.6, zorder=3)
    _add_scalebar_and_north(ax2, x_min, x_max, y_min, y_max)

    patches = [
        mpatches.Patch(color="#1b7837", label="Stable Forest (LC 10: 663.88 km², 93.62%)"),
        mpatches.Patch(color="#d9a441", label="Stable Grassland (LC 30: 44.91 km², 6.33%)"),
        mpatches.Patch(color="#0b7285", label="Core Mangrove (LC 95: 0.36 km², 0.05%)"),
        mpatches.Patch(color="#dee2e6", label="Urban / Water / Disturbed (Excluded)"),
    ]
    ax2.legend(handles=patches, loc="upper left", bbox_to_anchor=(0.08, 0.99), fontsize=7.3, frameon=True)
    ax2.text(
        0.025, 0.04,
        "Five-Fold Mask Retention: 83.25% (196,986 px; 709.15 km²)\n"
        "Excluded: DW Instability 13.48% | Early Non-Veg 3.76% |\n"
        "Hansen Loss 2.28% | JRC Water 1.14%",
        transform=ax2.transAxes, fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#adb5bd", alpha=0.92), zorder=6,
    )
    ax2.set_title("(b) Five-Fold Locked Stable Vegetation Mask (2000–2025)", fontsize=10.6, fontweight="bold", loc="left")

    for ax in (ax1, ax2):
        ax.set_xlim(x_min - 800.0, x_max + 800.0)
        ax.set_ylim(y_min - 4500.0, y_max + 1200.0)
        ax.set_xticks([190000, 210000, 230000])
        ax.set_xticklabels(["190 km E", "210 km E", "230 km E"], fontsize=8.0)
        ax.set_yticks([2460000, 2475000, 2490000])
        ax.set_yticklabels(["2460 km N", "2475 km N", "2490 km N"], fontsize=8.0, rotation=90, va="center")

    fig.tight_layout()
    out_path = fig_dir / "Fig1_Study_Area_Topography_and_Stable_Mask.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_fig2_harmonization(out_dir: Path, fig_dir: Path) -> Path:
    """Figure 2: Cross-sensor RMA harmonization (with LOYO-CV) & 26-yr multi-source EVI consistency."""
    df01 = pd.read_csv(out_dir / "01_longterm_mask_and_sensor_harmonization.csv")
    loyo_path = out_dir / "01b_rma_loyo_cv_validation.csv"
    loyo_df = pd.read_csv(loyo_path) if loyo_path.exists() else pd.DataFrame()
    df02 = pd.read_csv(out_dir / "02_pixel_first_phenology_26yr_fused.csv")
    df03 = pd.read_csv(out_dir / "03_pixel_first_phenology_26yr_pure_landsat.csv")
    df04 = pd.read_csv(out_dir / "04_modis_26yr_independent_validation.csv")

    cal = df01[df01["category"] == "跨代光谱校准"].copy()

    fig = plt.figure(figsize=(14.4, 5.5), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.25], wspace=0.23)

    # Panel (a): Raw, Offset-Only, and Out-of-Sample LOYO-CV RMA
    gs_left = gs[0].subgridspec(2, 1, height_ratios=[1.18, 0.82], hspace=0.28)
    ax1a = fig.add_subplot(gs_left[0])
    ax1b = fig.add_subplot(gs_left[1], sharex=ax1a)

    pairs = [
        ("Landsat 7 ETM+ -> OLI", "Landsat 7 ETM+ -> OLI", "L7 ETM+ → OLI\n(2013–2021, n=255)"),
        ("Landsat 5 TM -> OLI (经L7桥接)", "Landsat 5 TM -> OLI (via L7)", "L5 TM → OLI\n(2000–2011, n=340)"),
        ("Sentinel-2 MSI (B8A) -> OLI", "Sentinel-2 MSI (B8A) -> OLI", "S2 MSI (B8A) → OLI\n(2019–2025, n=210)"),
    ]
    stages = [
        ("1_校准前 (Raw)", "Raw C2/L2A", "#868e96"),
        ("2_仅零阶平移 (Offset-Only)", "Offset-Only", "#f08c00"),
        ("LOYO_CV", "RMA (LOYO-CV Out-of-Sample)", "#1b7837"),
    ]

    x = np.arange(len(pairs))
    w = 0.24
    for i, (st_code, st_lbl, clr) in enumerate(stages):
        rmses, biases, sds = [], [], []
        for p_code, p_loyo, _ in pairs:
            if st_code == "LOYO_CV" and not loyo_df.empty:
                row = loyo_df[loyo_df["sensor_pair"] == p_loyo].iloc[0]
                rmses.append(float(row["cv_rmse"]))
                biases.append(float(row["cv_mbe"]))
                sds.append(float(row["cv_sd_ratio"]))
            else:
                code_use = "3_一阶RMA校准 (Slope+Intercept)" if st_code == "LOYO_CV" else st_code
                row = cal[(cal["item"] == p_code) & (cal["calibration_stage"] == code_use)].iloc[0]
                rmses.append(float(row["rmse_vs_ref"]))
                biases.append(float(row["mbe_vs_ref"]))
                sds.append(float(row["sd_ratio_pred_to_ref"]))

        pos = x + (i - 1) * w
        bars = ax1a.bar(pos, rmses, width=w, color=clr, alpha=0.86, edgecolor="#212529", linewidth=0.5, label=st_lbl)
        ax1a.scatter(pos, np.abs(biases), color="#c92a2a", marker="D", s=22, edgecolor="white", linewidth=0.5, zorder=5,
                     label="|MBE|" if i == 0 else None)
        for bx, rv in zip(bars, rmses):
            ax1a.text(bx.get_x() + bx.get_width() / 2.0, rv + 0.0028, f"{rv:.3f}", ha="center", va="bottom", fontsize=7.2)

        bars_sd = ax1b.bar(pos, sds, width=w, color=clr, alpha=0.86, edgecolor="#212529", linewidth=0.5)
        for bx, sv in zip(bars_sd, sds):
            ax1b.text(bx.get_x() + bx.get_width() / 2.0, sv + 0.003, f"{sv:.3f}", ha="center", va="bottom", fontsize=7.1)

    ax1a.set_ylim(0, 0.114)
    ax1a.set_ylabel("RMSE & |MBE| (EVI)", fontsize=9.5)
    ax1a.set_title("(a) Cross-Sensor RMA Calibration & Out-of-Sample LOYO-CV", fontsize=10.5, fontweight="bold", loc="left")
    ax1a.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1a.legend(loc="upper left", fontsize=7.3, ncol=2, frameon=True)
    plt.setp(ax1a.get_xticklabels(), visible=False)

    ax1b.axhline(1.0, color="#c92a2a", linestyle="--", lw=1.2, label="Target Amplitude Scale (SD Ratio = 1.000)")
    ax1b.set_ylim(0.96, 1.065)
    ax1b.set_ylabel("SD Ratio (Pred / OLI)", fontsize=9.5)
    ax1b.set_xticks(x)
    ax1b.set_xticklabels([p[2] for p in pairs], fontsize=8.3)
    ax1b.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1b.legend(loc="upper right", fontsize=7.4, frameon=True)

    # Panel (b): 26-year Multi-track Peak EVI & MODIS Validation
    ax2 = fig.add_subplot(gs[1])
    f_all = df02[df02["veg_type"] == "all_veg"].sort_values("year")
    l_all = df03[(df03["sensor_track"] == "Pure_Landsat") & (df03["veg_type"] == "all_veg")].sort_values("year")
    e_all = df03[(df03["sensor_track"] == "EqualDensity_Fused") & (df03["veg_type"] == "all_veg")].sort_values("year")
    m_df = df04.sort_values("year")

    f_comp = f_all[f_all["is_complete_year"] == True]
    f_bad = f_all[f_all["is_complete_year"] != True]
    e_comp = e_all[e_all["is_complete_year"] == True]
    l_comp = l_all[l_all["is_complete_year"] == True]

    ax2.plot(f_comp["year"], f_comp["Index_max_median"], "o-", color="#1b7837", lw=2.1, markersize=5.0,
             label="Primary Track: RMA-Fused L5/7/8/9 + S2")
    if not f_bad.empty:
        ax2.plot(f_bad["year"], f_bad["Index_max_median"], "o", mfc="white", mec="#c92a2a", mew=1.8, markersize=7.2,
                 label="QC-Excluded Year (2012, 67.95% retention)")
    ax2.plot(e_comp["year"], e_comp["Index_max_median"], "d-.", color="#08519c", lw=1.5, markersize=4.2, alpha=0.88,
             label="Ablation Track: Equal-Density Fused")
    ax2.plot(l_comp["year"], l_comp["Index_max_median"], "s--", color="#d95f02", lw=1.5, markersize=4.0, alpha=0.85,
             label="Control Track: Pure Landsat 5/7/8/9")
    ax2.plot(m_df["year"], m_df["mod13q1_p90_evi"], "^:", color="#6a3d9a", lw=1.8, markersize=4.8,
             label="Independent Benchmark: MODIS MOD13Q1 P90 EVI")

    mg = pd.merge(f_comp[["year", "Index_max_median"]], m_df[["year", "mod13q1_p90_evi"]], on="year").dropna()
    r_raw = pearsonr(mg["Index_max_median"], mg["mod13q1_p90_evi"])[0]
    yrs_m = mg["year"].to_numpy(float)
    r_det = pearsonr(detrend_1d(yrs_m, mg["Index_max_median"].to_numpy()),
                     detrend_1d(yrs_m, mg["mod13q1_p90_evi"].to_numpy()))[0]

    ax2.axvline(2012.5, color="#868e96", linestyle="-.", lw=0.95)
    ax2.axvline(2018.5, color="#868e96", linestyle="-.", lw=0.95)
    ax2.text(2005.5, 0.670, "L5 TM + L7 ETM+", fontsize=8.2, color="#495057", ha="center")
    ax2.text(2015.5, 0.670, "L8 OLI + L7", fontsize=8.2, color="#495057", ha="center")
    ax2.text(2022.0, 0.670, "L8/9 OLI + S2", fontsize=8.2, color="#1b7837", ha="center", fontweight="bold")

    ax2.annotate(
        "2025 divergence\n(Δ=+0.061 vs. OLI)",
        xy=(2025, 0.6546), xytext=(2020.8, 0.642),
        fontsize=7.3, color="#212529", ha="center",
        arrowprops=dict(arrowstyle="->", color="#495057", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#adb5bd", alpha=0.9),
    )

    ax2.set_ylim(0.465, 0.684)
    ax2.set_xlim(1999.2, 2025.8)
    ax2.set_xlabel("Year", fontsize=10)
    ax2.set_ylabel("Annual Peak / P90 EVI", fontsize=10)
    ax2.set_title(
        f"(b) 26-Year Interannual Greenness Consistency (vs. MODIS r = {r_raw:+.3f}, detrended r = {r_det:+.3f})",
        fontsize=10.5, fontweight="bold", loc="left"
    )
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=7.7, frameon=True)

    out_path = fig_dir / "Fig2_Sensor_Harmonization_and_MODIS_Validation.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_fig3_trajectories(out_dir: Path, fig_dir: Path) -> Path:
    """Figure 3: 26-year multi-track phenology trajectories across Hong Kong stable vegetation."""
    df02 = pd.read_csv(out_dir / "02_pixel_first_phenology_26yr_fused.csv")
    df03 = pd.read_csv(out_dir / "03_pixel_first_phenology_26yr_pure_landsat.csv")

    f_all = df02[df02["veg_type"] == "all_veg"].sort_values("year")
    f_comp = f_all[f_all["is_complete_year"] == True]
    f_bad = f_all[f_all["is_complete_year"] != True]
    e_comp = df03[(df03["sensor_track"] == "EqualDensity_Fused") & (df03["veg_type"] == "all_veg") & (df03["is_complete_year"] == True)].sort_values("year")
    l_comp = df03[(df03["sensor_track"] == "Pure_Landsat") & (df03["veg_type"] == "all_veg") & (df03["is_complete_year"] == True)].sort_values("year")

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.9), dpi=300, sharex=True)
    panels = [
        (axes[0, 0], "SOS_doy", "(a) Start of Season (SOS)", "DOY", "d/yr", (40, 148), "upper left", (0.98, 0.04, "right", "bottom")),
        (axes[0, 1], "EOS_doy", "(b) End of Season (EOS)", "DOY", "d/yr", (312, 398), "upper left", (0.98, 0.04, "right", "bottom")),
        (axes[1, 0], "LOS_days", "(c) Length of Growing Season (LOS)", "Days", "d/yr", (205, 325), "upper left", (0.98, 0.04, "right", "bottom")),
        (axes[1, 1], "Index_max", r"(d) Annual Peak Greenness ($\mathrm{EVI}_{\max}$)", "EVI", "/yr", (0.47, 0.72), "upper left", (0.98, 0.04, "right", "bottom")),
    ]

    for ax, col, title, ylbl, unit, ylims, leg_loc, box_cfg in panels:
        med_c, p25_c, p75_c = f"{col}_median", f"{col}_p25", f"{col}_p75"
        ax.fill_between(f_comp["year"], f_comp[p25_c], f_comp[p75_c], color="#1b7837", alpha=0.13, label="Spatial IQR (P25–P75)")
        ax.plot(f_comp["year"], f_comp[med_c], "o-", color="#1b7837", lw=2.0, markersize=4.4, label="Primary RMA-Fused")
        if not f_bad.empty:
            ax.plot(f_bad["year"], f_bad[med_c], "o", mfc="white", mec="#c92a2a", mew=1.8, markersize=6.6, label="Excluded Incomplete (2012)")
        ax.plot(e_comp["year"], e_comp[med_c], "d-.", color="#08519c", lw=1.5, markersize=3.8, alpha=0.88, label="Equal-Density Fused")
        ax.plot(l_comp["year"], l_comp[med_c], "s--", color="#d95f02", lw=1.35, markersize=3.6, alpha=0.84, label="Pure Landsat")

        x = f_comp["year"].to_numpy(float)
        y = f_comp[med_c].to_numpy(float)
        res = theilslopes(y, x)
        _, pv = kendalltau(x, y)
        p_str = "p < 0.001" if pv < 0.001 else f"p = {pv:.3f}"
        sl_fmt = f"{res.slope:+.4f}" if col == "Index_max" else f"{res.slope:+.2f}"
        ax.plot(x, res.intercept + res.slope * x, color="#c92a2a", lw=1.7, linestyle="-.",
                label=f"26-yr Slope: {sl_fmt} {unit} ({p_str})")

        sub_f13 = f_comp[f_comp["year"] >= 2013]
        sub_e13 = e_comp[e_comp["year"] >= 2013]
        s13_f = theilslopes(sub_f13[med_c], sub_f13["year"]).slope
        p13_f = kendalltau(sub_f13["year"], sub_f13[med_c])[1]
        s13_e = theilslopes(sub_e13[med_c], sub_e13["year"]).slope
        p13_e = kendalltau(sub_e13["year"], sub_e13[med_c])[1]

        ax.axvline(2012.5, color="#868e96", linestyle=":", lw=1.0)
        ax.axvline(2018.5, color="#adb5bd", linestyle=":", lw=1.0)
        sub_txt = (
            f"2013–2025: Fused {s13_f:+.4f} (p={p13_f:.2f}) | Eq.-Dens. {s13_e:+.4f} (p={p13_e:.2f})"
            if col == "Index_max"
            else f"2013–2025: Fused {s13_f:+.2f} d/yr (p={p13_f:.2f}) | Eq.-Dens. {s13_e:+.2f} d/yr (p={p13_e:.2f})"
        )
        bx, by, bha, bva = box_cfg
        ax.text(
            bx, by, sub_txt, transform=ax.transAxes, fontsize=7.8, ha=bha, va=bva,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#adb5bd", alpha=0.92),
        )
        ax.set_ylim(ylims)
        ax.set_title(title, fontsize=10.6, fontweight="bold", loc="left")
        ax.set_ylabel(ylbl, fontsize=9.8)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.3, loc=leg_loc, ncol=2, frameon=True)

    axes[1, 0].set_xlabel("Year (2000–2025)", fontsize=10)
    axes[1, 1].set_xlabel("Year (2000–2025)", fontsize=10)
    fig.tight_layout()
    out_path = fig_dir / "Fig3_MultiTrack_Phenology_Trajectories_26yr.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_fig4_spatial(data_dir: Path, fig_dir: Path) -> Path:
    """Figure 4: Territory-wide 60 m spatial patterns and pixel-wise Theil-Sen trends with Spatial BH-FDR."""
    hk_gdf = gpd.read_file(data_dir / "hong_kong.geojson").to_crs(epsg=32650)
    with np.load(data_dir / "hk_phenology_60m_2000_2025_cube.npz") as zf:
        x_arr = zf["static_x"]
        y_arr = zf["static_y"]
        lt_bool = zf["static_lt_mask"] > 0.5
        sos_m = zf["trend_SOS_doy_mean26"]
        sos_t = zf["trend_SOS_doy_sen26"]
        sos_p = zf["trend_SOS_doy_mkp26"]
        evi_m = zf["trend_Index_max_mean26"]
        evi_t = zf["trend_Index_max_sen26"]
        evi_p = zf["trend_Index_max_mkp26"]

    # Compute global spatial BH-FDR q-values
    sos_q = np.full_like(sos_p, np.nan)
    ok_sos = lt_bool & np.isfinite(sos_p) & np.isfinite(sos_t)
    sos_q[ok_sos] = benjamini_hochberg_fdr(sos_p[ok_sos])

    evi_q = np.full_like(evi_p, np.nan)
    ok_evi = lt_bool & np.isfinite(evi_p) & np.isfinite(evi_t)
    evi_q[ok_evi] = benjamini_hochberg_fdr(evi_p[ok_evi])

    valid_xy = (x_arr > 0) & (y_arr > 0)
    dx = 60.0
    x_min = float(np.min(x_arr[valid_xy])) - 0.5 * dx
    x_max = float(np.max(x_arr[valid_xy])) + 0.5 * dx
    y_min = float(np.min(y_arr[valid_xy])) - 0.5 * dx
    y_max = float(np.max(y_arr[valid_xy])) + 0.5 * dx
    origin = "upper" if y_arr[0, 0] > y_arr[-1, 0] else "lower"
    extent = [x_min, x_max, y_min, y_max]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.8), dpi=300)

    def draw_map(ax, img: np.ndarray, title: str, cmap: str, vmin: float, vmax: float, cbar_lbl: str,
                 p_arr=None, q_arr=None, add_landmarks: bool = False):
        hk_gdf.plot(ax=ax, facecolor="#f1f3f5", edgecolor="#495057", linewidth=0.65, zorder=1)
        im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, origin=origin, interpolation="nearest", zorder=2)
        hk_gdf.boundary.plot(ax=ax, edgecolor="#212529", linewidth=0.6, zorder=3)
        _add_scalebar_and_north(ax, x_min, x_max, y_min, y_max)

        if add_landmarks:
            for lbl, px, py, (dx_pt, dy_pt), use_arrow in [
                ("Tai Mo Shan", 203840, 2481234, (0, 10), False),
                ("Lantau", 182502, 2463855, (0, 10), False),
                ("Ma On Shan", 217174, 2480641, (8, 8), False),
                ("Sai Kung", 224118, 2481778, (10, -8), False),
                ("Shing Mun", 206020, 2478233, (22, -12), True),
            ]:
                ax.scatter(px, py, marker="^", s=22, color="#212529", edgecolor="white", linewidth=0.5, zorder=6)
                ax.annotate(
                    lbl, xy=(px, py), xytext=(dx_pt, dy_pt), textcoords="offset points",
                    fontsize=7.0, fontweight="bold", color="#212529", ha="center",
                    arrowprops=dict(arrowstyle="-", color="#212529", lw=0.65) if use_arrow else None,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], zorder=7,
                )

        if p_arr is not None and q_arr is not None:
            ok = np.isfinite(img) & np.isfinite(p_arr)
            n_ok = int(np.sum(ok))
            p_sig = float(np.sum(ok & (p_arr < 0.05))) / n_ok * 100.0
            p_pos = float(np.sum(ok & (p_arr < 0.05) & (img > 0))) / n_ok * 100.0
            p_neg = float(np.sum(ok & (p_arr < 0.05) & (img < 0))) / n_ok * 100.0
            q_sig = float(np.sum(ok & (q_arr < 0.05))) / n_ok * 100.0
            q_pos = float(np.sum(ok & (q_arr < 0.05) & (img > 0))) / n_ok * 100.0
            q_neg = float(np.sum(ok & (q_arr < 0.05) & (img < 0))) / n_ok * 100.0
            txt = (
                f"MK p < 0.05: {p_sig:.1f}% (+{p_pos:.1f}% / −{p_neg:.1f}%)\n"
                f"Spatial BH-FDR q < 0.05: {q_sig:.1f}%"
                + (f" (+{q_pos:.1f}% / −{q_neg:.1f}%)" if q_sig > 0.05 else "")
            )
            ax.text(
                0.025, 0.04, txt, transform=ax.transAxes, fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#adb5bd", alpha=0.92), zorder=5,
            )

        ax.set_title(title, fontsize=10.6, fontweight="bold", loc="left")
        ax.set_xlim(x_min - 800.0, x_max + 800.0)
        ax.set_ylim(y_min - 4500.0, y_max + 1200.0)
        ax.set_xticks([190000, 210000, 230000])
        ax.set_xticklabels(["190 km E", "210 km E", "230 km E"], fontsize=8.0)
        ax.set_yticks([2460000, 2475000, 2490000])
        ax.set_yticklabels(["2460 km N", "2475 km N", "2490 km N"], fontsize=8.0, rotation=90, va="center")
        cbar = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
        cbar.set_label(cbar_lbl, fontsize=9.0)

    draw_map(axes[0, 0], sos_m, "(a) 26-Year Mean Start of Season (Uncorrected SOS)",
             "YlGnBu", float(np.nanpercentile(sos_m, 5)), float(np.nanpercentile(sos_m, 95)),
             "Day of Year (DOY)", add_landmarks=True)
    draw_map(axes[0, 1], sos_t * 10.0, "(b) Pixel-Wise SOS Trend (2000–2025, Negative = Advancing)",
             "RdBu_r", -8.0, 8.0, "Sen's Slope (days / decade)", p_arr=sos_p, q_arr=sos_q)
    draw_map(axes[1, 0], evi_m, r"(c) 26-Year Mean Annual Peak EVI ($\mathrm{EVI}_{\max}$)",
             "YlGn", float(np.nanpercentile(evi_m, 5)), float(np.nanpercentile(evi_m, 95)),
             "Peak EVI", add_landmarks=True)
    draw_map(axes[1, 1], evi_t * 10.0, r"(d) Pixel-Wise $\mathrm{EVI}_{\max}$ Trend (2000–2025, Positive = Greening)",
             "BrBG", -0.045, 0.045, "Sen's Slope (EVI / decade)", p_arr=evi_p, q_arr=evi_q)

    fig.tight_layout()
    out_path = fig_dir / "Fig4_Spatial_Patterns_and_Pixelwise_Trends_60m.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_fig5_ablation_scsc(out_dir: Path, fig_dir: Path) -> Path:
    """Figure 5: Observation density ablation (2019-2025) & steep-slope SCS+C topographic experiment."""
    df02 = pd.read_csv(out_dir / "02_pixel_first_phenology_26yr_fused.csv")
    df03 = pd.read_csv(out_dir / "03_pixel_first_phenology_26yr_pure_landsat.csv")
    scsc = pd.read_csv(out_dir / "06b_steep_slope_scsc_experiment.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.3), dpi=300)

    # Panel (a): 2019-2025 Observation-Density Ablation
    f19 = df02[(df02["veg_type"] == "all_veg") & (df02["year"] >= 2019)].sort_values("year")
    e19 = df03[(df03["sensor_track"] == "EqualDensity_Fused") & (df03["veg_type"] == "all_veg") & (df03["year"] >= 2019)].sort_values("year")
    l19 = df03[(df03["sensor_track"] == "Pure_Landsat") & (df03["veg_type"] == "all_veg") & (df03["year"] >= 2019)].sort_values("year")

    mg_fl = pd.merge(f19, l19, on="year", suffixes=("_f", "_l"))
    mg_el = pd.merge(e19, l19, on="year", suffixes=("_e", "_l"))
    yrs = mg_fl["year"].to_numpy()
    d_sos_full = (mg_fl["SOS_doy_median_f"] - mg_fl["SOS_doy_median_l"]).to_numpy()
    d_sos_eq = (mg_el["SOS_doy_median_e"] - mg_el["SOS_doy_median_l"]).to_numpy()

    ax1.bar(yrs - 0.18, d_sos_full, width=0.34, color="#e03131", alpha=0.82, edgecolor="#212529", linewidth=0.5,
            label=f"Full RMA-Fused − Pure Landsat (Mean = {np.mean(d_sos_full):+.2f} d)")
    ax1.bar(yrs + 0.18, d_sos_eq, width=0.34, color="#08519c", alpha=0.85, edgecolor="#212529", linewidth=0.5,
            label=f"Equal-Density Fused − Pure Landsat (Mean = {np.mean(d_sos_eq):+.2f} d)")
    ax1.axhline(0.0, color="#212529", linestyle="--", lw=1.1)
    ax1.axhline(float(np.mean(d_sos_full)), color="#e03131", linestyle=":", lw=1.1)
    ax1.axhline(float(np.mean(d_sos_eq)), color="#08519c", linestyle=":", lw=1.1)
    ax1.set_ylim(-23.0, 14.0)
    ax1.set_title("(a) Sentinel-2 Observation-Density Bias Isolation (2019–2025)", fontsize=10.5, fontweight="bold", loc="left")
    ax1.set_xlabel("Overlap Year", fontsize=9.8)
    ax1.set_ylabel(r"$\Delta\mathrm{SOS}$ Relative to Pure Landsat (days)", fontsize=9.8)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True)

    # Panel (b): Steep-Slope SCS+C Topographic Correction
    raw_s = scsc[scsc["correction"].str.contains("未校正") & (scsc["zone_code"] == "steep_south")].iloc[0]
    raw_n = scsc[scsc["correction"].str.contains("未校正") & (scsc["zone_code"] == "steep_north")].iloc[0]
    cor_s = scsc[scsc["correction"].str.contains("SCS") & (scsc["zone_code"] == "steep_south")].iloc[0]
    cor_n = scsc[scsc["correction"].str.contains("SCS") & (scsc["zone_code"] == "steep_north")].iloc[0]

    cats = [
        "Raw\nSOS (20%)", "SCS+C\nSOS (20%)",
        "Raw\nSOS (Deriv.)", "SCS+C\nSOS (Deriv.)",
        "Raw\nEOS (20%)", "SCS+C\nEOS (20%)",
        "Raw\nEOS (Deriv.)", "SCS+C\nEOS (Deriv.)",
    ]
    s_vals = [
        raw_s["SOS_doy_median"], cor_s["SOS_doy_median"],
        raw_s["SOS_deriv_doy_median"], cor_s["SOS_deriv_doy_median"],
        raw_s["EOS_doy_median"], cor_s["EOS_doy_median"],
        raw_s["EOS_deriv_doy_median"], cor_s["EOS_deriv_doy_median"],
    ]
    n_vals = [
        raw_n["SOS_doy_median"], cor_n["SOS_doy_median"],
        raw_n["SOS_deriv_doy_median"], cor_n["SOS_deriv_doy_median"],
        raw_n["EOS_doy_median"], cor_n["EOS_doy_median"],
        raw_n["EOS_deriv_doy_median"], cor_n["EOS_deriv_doy_median"],
    ]

    xp = np.arange(len(cats))
    ax2.bar(xp - 0.18, s_vals, width=0.34, color="#f08c00", alpha=0.86, edgecolor="#212529", linewidth=0.5,
            label="Steep South-Facing Forest (135°–225°, n=35,402)")
    ax2.bar(xp + 0.18, n_vals, width=0.34, color="#2b8cbe", alpha=0.86, edgecolor="#212529", linewidth=0.5,
            label="Steep North-Facing Forest (315°–45°, n=38,589)")
    for idx_x, sv, nv in zip(xp, s_vals, n_vals):
        diff_ns = nv - sv
        ax2.text(idx_x, max(sv, nv) + 7.5, f"Δ={diff_ns:+.1f}d", ha="center", fontsize=7.4, fontweight="bold", color="#212529")

    ax2.axhline(365.0, color="#868e96", linestyle="--", lw=1.0, zorder=1)
    ax2.text(0.05, 369.0, "Dec 31 (DOY 365)", fontsize=7.3, color="#495057", ha="left", va="bottom")

    ax2.set_xticks(xp)
    ax2.set_xticklabels(cats, fontsize=7.8)
    ax2.set_ylim(0, 468)
    ax2.set_ylabel("Median Phenological Date (DOY)", fontsize=9.8)
    ax2.set_title("(b) Steep-Slope Forest (≥10°) Empirical SCS+C Correction (2019–2024 OLI)", fontsize=10.5, fontweight="bold", loc="left")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.tight_layout()
    out_path = fig_dir / "Fig5_Sampling_Density_and_Topographic_SCSC_Ablation.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_fig6_attribution(out_dir: Path, fig_dir: Path) -> Path:
    """Figure 6: Mutually exclusive BH-FDR attribution heatmap & leakage-free LOOCV Ridge decomposition."""
    df09 = pd.read_csv(out_dir / "09_fdr_climate_attribution_26yr.csv")
    df10 = pd.read_csv(out_dir / "10_pca_and_ridge_attribution_26yr.csv")

    fig = plt.figure(figsize=(15.4, 6.5), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.30)
    ax1 = fig.add_subplot(gs[0])

    era5 = df09[df09["climate_source"] == "ERA5_Land"].copy()
    sub_a = era5[
        (era5["veg_type"].isin(["forest", "grass"]))
        & (
            (era5["pheno_metric"].isin(["SOS_doy", "EVI_max", "EOS_doy"]))
            | ((era5["veg_type"] == "forest") & (era5["pheno_metric"] == "EOS_deriv_doy"))
        )
    ].copy()

    veg_en = {"forest": "Forest", "grass": "Grassland"}
    met_en = {
        "SOS_doy": "SOS (20%)",
        "EVI_max": r"$\mathrm{EVI}_{\max}$",
        "EOS_doy": "EOS (20%)",
        "EOS_deriv_doy": "EOS (Deriv.)",
    }
    sea_en = {
        "winter_pre": "Pre-Winter DJF",
        "spring_pre": "Spring JFMA",
        "growing_peak": "Peak Wet AMJJAS",
        "autumn_pre": "Autumn ASON",
    }
    row_order = [
        ("forest", "SOS_doy", "winter_pre"),
        ("forest", "SOS_doy", "spring_pre"),
        ("forest", "EVI_max", "spring_pre"),
        ("forest", "EVI_max", "growing_peak"),
        ("forest", "EOS_doy", "growing_peak"),
        ("forest", "EOS_doy", "autumn_pre"),
        ("forest", "EOS_deriv_doy", "growing_peak"),
        ("forest", "EOS_deriv_doy", "autumn_pre"),
        ("grass", "SOS_doy", "winter_pre"),
        ("grass", "SOS_doy", "spring_pre"),
        ("grass", "EVI_max", "spring_pre"),
        ("grass", "EVI_max", "growing_peak"),
        ("grass", "EOS_doy", "growing_peak"),
        ("grass", "EOS_doy", "autumn_pre"),
    ]
    sub_a["row_key"] = list(zip(sub_a["veg_type"], sub_a["pheno_metric"], sub_a["season"]))
    key_to_lbl = {k: f"{veg_en[k[0]]} | {met_en[k[1]]} ({sea_en[k[2]]})" for k in row_order}
    ordered_lbls = [key_to_lbl[k] for k in row_order if k in set(sub_a["row_key"])]
    sub_a["row_label"] = sub_a["row_key"].map(key_to_lbl)

    cols = ["temp_c", "precip_mm", "ssr_wm2", "vpd_kpa", "soil_moisture"]
    col_lbls = ["Temp.\n(°C)", "Precip.\n(mm)", "SSR\n(W/m²)", "VPD\n(kPa)", "Soil Moist.\n(m³/m³)"]

    piv_r = sub_a.pivot(index="row_label", columns="climate_var", values="r_detrend").reindex(index=ordered_lbls, columns=cols)
    piv_p = sub_a.pivot(index="row_label", columns="climate_var", values="p_detrend").reindex(index=ordered_lbls, columns=cols)
    piv_q = sub_a.pivot(index="row_label", columns="climate_var", values="q_detrend").reindex(index=ordered_lbls, columns=cols)

    im = ax1.imshow(piv_r.to_numpy(float), cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
    ax1.set_xticks(np.arange(len(cols)))
    ax1.set_xticklabels(col_lbls, fontsize=8.4)
    ax1.set_yticks(np.arange(len(ordered_lbls)))
    ax1.set_yticklabels(ordered_lbls, fontsize=8.0)
    ax1.axhline(5.5, color="#495057", lw=0.85, linestyle=":")
    ax1.axhline(7.5, color="#212529", lw=1.2, linestyle="--")

    for i in range(len(ordered_lbls)):
        for j in range(len(cols)):
            rv, pv, qv = piv_r.iloc[i, j], piv_p.iloc[i, j], piv_q.iloc[i, j]
            if np.isnan(rv):
                txt = "-"
            else:
                mk = "**" if qv < 0.05 else ("†" if qv < 0.10 else ("*" if pv < 0.05 else ""))
                txt = f"{rv:+.2f}{mk}"
            clr = "white" if (not np.isnan(rv) and abs(rv) > 0.48) else "#212529"
            ax1.text(j, i, txt, ha="center", va="center", color=clr, fontsize=7.8, fontweight="bold" if qv < 0.05 else "normal")

    cbar = fig.colorbar(im, ax=ax1, shrink=0.82, pad=0.02)
    cbar.set_label("Detrended Pearson r (n = 25 yrs)", fontsize=8.8)
    ax1.set_title("(a) BH-FDR Detrended Climate Attribution (** q<0.05, † q<0.10, * p<0.05)",
                  fontsize=10.1, fontweight="bold", loc="left")

    # Panels (b, c): Leakage-free LOOCV Ridge attribution
    gs_right = gs[1].subgridspec(2, 1, hspace=0.36)
    rg_era5 = df10[(df10["method"] == "LOOCV_Ridge") & (df10["climate_source"] == "ERA5_Land")]
    var_en = {
        "temp_c": "Temperature",
        "precip_mm": "Precipitation",
        "ssr_wm2": "Shortwave Rad.",
        "vpd_kpa": "VPD",
        "soil_moisture": "Soil Moisture",
    }

    specs_rg = [
        (gs_right[0], "grass", "EVI_max", "growing_peak", r"(b) LOOCV Ridge: Grassland $\mathrm{EVI}_{\max}$ (AMJJAS)"),
        (gs_right[1], "forest", "EVI_max", "growing_peak", r"(c) LOOCV Ridge: Forest $\mathrm{EVI}_{\max}$ (AMJJAS)"),
    ]
    for sub_spec, vt, pm, sn, sub_title in specs_rg:
        ax_r = fig.add_subplot(sub_spec)
        sub_rg = rg_era5[(rg_era5["veg_type"] == vt) & (rg_era5["pheno_metric"] == pm) & (rg_era5["season"] == sn)].sort_values("std_beta")
        yp = np.arange(len(sub_rg))
        clrs = ["#1b7837" if ex else "#adb5bd" for ex in sub_rg["ci_excludes_zero"]]
        betas = sub_rg["std_beta"].to_numpy(float)
        ci_low = sub_rg["ci_low"].to_numpy(float)
        ci_high = sub_rg["ci_high"].to_numpy(float)
        err_l = np.maximum(betas - ci_low, 0.0)
        err_h = np.maximum(ci_high - betas, 0.0)
        ax_r.barh(yp, betas, xerr=[err_l, err_h], color=clrs, height=0.55, capsize=3.5, alpha=0.88, edgecolor="#212529", linewidth=0.5)
        ax_r.axvline(0.0, color="#212529", lw=0.9)
        ax_r.set_yticks(yp)
        ax_r.set_yticklabels([var_en.get(c, c) for c in sub_rg["climate_var"]], fontsize=8.5)

        # Place text cleanly OUTSIDE the 95% CI whisker tips to avoid any collision with error bars
        for idx_y, b_val, cl_v, ch_v, pct in zip(yp, betas, ci_low, ci_high, sub_rg["rel_contrib_pct"]):
            if b_val >= 0:
                x_txt = max(b_val, ch_v) + 0.018
                ha_val = "left"
            else:
                x_txt = min(b_val, cl_v) - 0.018
                ha_val = "right"
            ax_r.text(
                x_txt, idx_y, f"β={b_val:+.2f} ({pct:.1f}%)",
                ha=ha_val, va="center", fontsize=7.6, color="#212529",
            )

        ax_r.set_xlim(-0.78, 0.78)
        r2_m = float(sub_rg["model_R2"].iloc[0])
        r2_cv = float(sub_rg["loocv_R2"].iloc[0])
        ax_r.set_title(f"{sub_title} [R²={r2_m:.2f}, LOOCV R²={r2_cv:.2f}]", fontsize=9.8, fontweight="bold", loc="left")
        ax_r.grid(True, axis="x", linestyle=":", alpha=0.5)
        if vt == "forest":
            ax_r.set_xlabel("Standardized Detrended Ridge β (±95% Bootstrap CI)", fontsize=9.2)

    out_path = fig_dir / "Fig6_DualSource_Climate_Attribution_FDR_Ridge.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_fig7_zevi(out_dir: Path, fig_dir: Path) -> Path:
    """Figure 7: Coverage-screened slot-detrended Z-EVI time series & extreme event resilience."""
    df11 = pd.read_csv(out_dir / "11_z_evi_anomalies_26yr.csv", parse_dates=["date"])
    df12 = pd.read_csv(out_dir / "12_historical_extreme_events_26yr.csv", parse_dates=["event_date"])

    fig = plt.figure(figsize=(14.6, 7.8), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 0.95], hspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    df11 = df11.sort_values("date")
    if "is_high_coverage" in df11.columns:
        high_cov = df11[df11["is_high_coverage"] == True]
        low_cov = df11[df11["is_high_coverage"] != True]
    else:
        high_cov = df11[df11["valid_pixels"] >= 39397]
        low_cov = df11[df11["valid_pixels"] < 39397]

    # Connect ONLY high-coverage (>=20%) composites with the green trajectory line
    ax1.plot(high_cov["date"], high_cov["z_evi"], "o-", color="#1b7837", lw=1.25, markersize=2.6, zorder=2,
             label="Well-Observed Composites (≥20% Valid Pixel Coverage)")
    ax1.scatter(low_cov["date"], low_cov["z_evi"], facecolors="none", edgecolors="#adb5bd", marker="o", s=16, lw=0.8, alpha=0.85, zorder=1,
                label="Sparse Cloudy Composites (<20% Coverage, Unconnected)")
    ax1.axhline(0.0, color="#495057", lw=0.85)
    ax1.axhline(-1.5, color="#c92a2a", linestyle="--", lw=1.1, label="Extreme Negative Anomaly Threshold (Z = −1.5)")

    ev_labels_en = [
        ("2008-09-24", "2008 Typhoon Hagupit\n(Z=−1.16, −4.8%, Rec: 29d)", -180, 2.38, -1.16),
        ("2016-01-24", "2016 Extreme Cold Surge\n(Z=−0.40, −4.2%, Localized)", -580, 2.40, -0.40),
        ("2017-08-23", "2017 Super Typhoon Hato\n(Z=−1.64, −6.2%, Rec: 46d)", -420, -2.95, -1.64),
        ("2018-09-16", "2018 Super Typhoon Mangkhut\n(Z=−1.96, −13.6%, Rec: 98d)", 640, 2.38, -1.96),
        ("2023-09-01", "2023 Super Typhoon Saola\n& Black Rain (Z=−1.14, −9.5%, Rec: 83d)", -360, -2.95, -1.14),
    ]
    for dt_str, lbl, dx_days, y_pos, z_target in ev_labels_en:
        dt = pd.Timestamp(dt_str)
        txt_dt = dt + pd.Timedelta(days=dx_days)
        ax1.axvline(dt, color="#c92a2a", linestyle="-.", lw=1.05, zorder=4)
        ax1.annotate(
            lbl,
            xy=(dt, z_target),
            xytext=(txt_dt, y_pos),
            fontsize=7.5,
            ha="center",
            va="center",
            arrowprops=dict(arrowstyle="->", color="#c92a2a", lw=0.85),
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec="#e03131", alpha=0.95),
            zorder=5,
        )

    ax1.set_ylim(-3.8, 3.25)
    ax1.set_ylabel("Slot-Detrended Z-EVI", fontsize=9.8)
    ax1.set_xlabel("Date (2000–2025)", fontsize=9.8)
    ax1.set_title("(a) 26-Year Coverage-Screened Drift-Free Z-EVI Anomalies and Extreme Weather Disturbances",
                  fontsize=10.6, fontweight="bold", loc="left")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=7.6, ncol=2, frameon=True)

    # Panel (b): Undetrended vs. Slot-Detrended Z-EVI impact & recovery time
    ev_short = [
        "2008 Hagupit\n(Sep 2008)",
        "2016 Cold Surge\n(Jan 2016)",
        "2017 Hato\n(Aug 2017)",
        "2018 Mangkhut\n(Sep 2018)",
        "2023 Saola +\nBlack Rain (Sep 2023)",
    ]
    xp = np.arange(len(df12))
    z_undetr = df12["min_z_evi_undetr"].to_numpy(float)
    z_detr = df12["min_z_evi"].to_numpy(float)
    drop_pct = df12["drop_pct"].to_numpy(float)
    rec_days = df12["recovery_days"].to_numpy(float)

    ax2.bar(xp - 0.18, z_undetr, width=0.34, color="#adb5bd", edgecolor="#212529", linewidth=0.5,
            label="Undetrended Min Z-EVI (Biased by 26-yr Greening Drift)")
    bars_d = ax2.bar(xp + 0.18, z_detr, width=0.34, color="#c92a2a", alpha=0.85, edgecolor="#212529", linewidth=0.5,
                     label="Slot-Detrended Min Z-EVI (≥20% Cov., Drift-Free Impact)")
    ax2.axhline(0.0, color="#212529", lw=0.85)
    ax2.axhline(-1.5, color="#c92a2a", linestyle="--", lw=1.0)

    for bx, zd, dp, rd in zip(bars_d, z_detr, drop_pct, rec_days):
        rec_txt = f"Rec: {int(rd)}±15d" if rd > 0 else "Localized"
        y_txt = zd - 0.06
        ax2.text(bx.get_x() + bx.get_width() / 2.0, y_txt, f"{dp:.1f}%\n({rec_txt})",
                 ha="center", va="top", fontsize=7.6, fontweight="bold", color="#212529",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=5)

    ax2.set_xticks(xp)
    ax2.set_xticklabels(ev_short, fontsize=8.8)
    ax2.set_ylim(-2.85, 0.72)
    ax2.set_ylabel("Minimum Post-Event Z-EVI", fontsize=9.8)
    ax2.set_title("(b) Greening-Drift Masking Effect: Undetrended vs. Slot-Detrended Z-EVI Impact & Recovery Time",
                  fontsize=10.6, fontweight="bold", loc="left")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    out_path = fig_dir / "Fig7_Detrended_ZEVI_Extreme_Events_Resilience.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    configure_pub_style()
    root = Path("/Users/chengming/Projects/gee")
    data_dir = root / "data"
    out_dir = root / "outputs" / "hk_phenology"
    fig_dir = out_dir / "paper_remote_sensing" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for fn in (
        lambda: plot_fig1_study_area(data_dir, fig_dir),
        lambda: plot_fig2_harmonization(out_dir, fig_dir),
        lambda: plot_fig3_trajectories(out_dir, fig_dir),
        lambda: plot_fig4_spatial(data_dir, fig_dir),
        lambda: plot_fig5_ablation_scsc(out_dir, fig_dir),
        lambda: plot_fig6_attribution(out_dir, fig_dir),
        lambda: plot_fig7_zevi(out_dir, fig_dir),
    ):
        p = fn()
        print(f"Generated: {p}")


if __name__ == "__main__":
    main()
