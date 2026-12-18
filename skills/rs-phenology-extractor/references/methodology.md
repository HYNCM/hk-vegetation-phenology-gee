# Remote-Sensing Phenology Extraction — Methodology Reference

## 1. Iterative Savitzky-Golay Upper-Envelope Filtering

Residual cloud contamination biases optical vegetation indices downward. Starting from daily linearly interpolated values $y^{(0)}$, each iteration applies a Savitzky-Golay filter $\hat{y}^{(k)} = \operatorname{SG}(y^{(k-1)})$ and lifts depressed points via $y^{(k)} = \max(y^{(k-1)}, \hat{y}^{(k)})$ before a final smoothing pass.

## 2. Cross-Year Double Logistic & Zhang et al. (2003) Turning Points

The 6-parameter baseline-plus-amplitude formulation prevents boundary crossing:
$$y(t) = w_{\min} + \text{amp} \cdot \left(\frac{1}{1 + \exp(-m_s(t - s))} + \frac{1}{1 + \exp(m_a(t - a))} - 1\right)$$

Fitting over `[1 - pad, year_len + pad]` (default `pad = 60` days) prevents evergreen/subtropical winter `Dormancy_doy` from saturating at DOY 365. Curvature change rate $K'(t)$ is evaluated on an extended grid `[-60, 440]` using normalized amplitude and scaled time $\tau = t / 30$ to eliminate boundary finite-difference artifacts, yielding `Greenup`, `Maturity`, `Senescence`, and `Dormancy`.

## 3. Adaptive Cross-Year Harmonic Regression & Sub-Daily Solver

Over 32 cross-year half-monthly slots (4 prior Nov–Dec + 24 target year + 4 next Jan–Feb), each pixel uses weighted least squares (`np.einsum` + $10^{-7} I$ ridge stabilization):
- **2nd-order harmonic** ($1, \cos\omega t, \sin\omega t, \cos 2\omega t, \sin 2\omega t$) when valid windows $n_{\text{win}} \ge 10$ and covered seasons $n_{\text{seas}} \ge 3$.
- **1st-order harmonic** ($1, \cos\omega t, \sin\omega t$) fallback when $n_{\text{win}} \ge 6$ and $n_{\text{seas}} \ge 2$.

From the fitted curve over $\text{DOY} \in [-45, 410]$, 3-point parabolic interpolation locates sub-daily `POS_doy`, linear interpolation locates sub-daily 20% `SOS_doy` and `EOS_doy`, and the analytic first derivative $\frac{dy}{dt}$ locates amplitude-decoupled `SOS_deriv_doy` ($\arg\max \frac{dy}{dt}$) and `EOS_deriv_doy` ($\arg\min \frac{dy}{dt}$).

## 4. Dual-Gate Completeness QC

To prevent sparse-observation years (e.g., sensor failure or persistent monsoon cloud cover) from distorting regional medians, a year is marked `is_complete_year = True` only if both `qc_retention_pct >= 75.0` and `order2_fit_pct >= 50.0`.
