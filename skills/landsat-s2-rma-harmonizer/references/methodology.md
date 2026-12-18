# Cross-Sensor RMA Harmonization & SCS+C Correction — Methodology Reference

## 1. Reduced Major Axis (RMA) Orthogonal Regression

Ordinary Least Squares (OLS) suffers from regression dilution (attenuation bias) when both sensors contain observation noise, shrinking seasonal amplitude ($\text{SD}_{\text{pred}} / \text{SD}_{\text{ref}} < 1$). RMA scales by the exact standard-deviation ratio and aligns means:
$$\hat{\beta}_1 = \operatorname{sgn}(r) \frac{s_{\text{ref}}}{s_{\text{src}}}, \qquad \hat{\beta}_0 = \bar{y}_{\text{ref}} - \hat{\beta}_1 \bar{x}_{\text{src}}$$

## 2. Cascade Bridging & LOYO-CV

1. **Direct & Bridged Pairs**: Calibrate `L7 -> OLI` (2013–2021) and `S2_B8A -> OLI` (2019–2025) directly; map 2000–2011 `L7` values onto the OLI scale via $(\hat{\beta}_{1,\text{L7}}, \hat{\beta}_{0,\text{L7}})$ before fitting `L5 -> OLI`.
2. **Leave-One-Year-Out CV (LOYO-CV)**: Hold out each overlap year $y$, fit RMA on all remaining years, and predict year $y$ out-of-sample to verify `cv_sd_ratio` $\approx 1.00$ and low `cv_slope_sd`.
3. **Equal-Density Ablation**: Mask post-2019 fused composites to only the time windows where Landsat itself has valid observations, isolating pure spectral differences from Sentinel-2 sampling-frequency effects.

## 3. Winter Empirical Per-Band SCS+C Topographic Correction

For steep terrain ($\text{slope} \ge 10^\circ$), local solar incidence cosine is:
$$\cos i = \cos\theta_s \cos\theta_z + \sin\theta_s \sin\theta_z \cos(\phi_a - \phi_s)$$

Regressing band reflectance $\rho_\lambda$ against $\cos i$ strictly during **winter** (minimal sun elevation, uniform canopy phenology) yields empirical $C_\lambda = \text{intercept}_\lambda / \text{slope}_\lambda$ (clamped to $[0.1, 3.0]$; falling back to $C_\lambda = 100$ if $\text{slope}_\lambda \le 10^{-4}$). The Sun-Canopy-Sensor + C factor applied on slopes $\ge 5^\circ$ is:
$$F_\lambda = \operatorname{clip}\left(\frac{\cos\theta_s \cos\theta_z + C_\lambda}{\cos i + C_\lambda},\; 0.35,\; 2.2\right)$$
