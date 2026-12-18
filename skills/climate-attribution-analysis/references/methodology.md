# Climate Attribution & Resilience — Methodology Reference

## 1. Degrees-of-Freedom Accounting in Detrended & Partial Correlations

When two time series $x_t, y_t$ ($t = 1, \dots, n$) share a secular trend, raw correlation is confounded. After linear detrending (fitting slope and intercept against time $t$), one degree of freedom is consumed:
- **Detrended Pearson correlation**: tested with $df = n - 3$.
- **Detrended first-order partial correlation** (controlling for detrended covariate $z_t$): regresses detrended $x_t$ and $y_t$ on $z_t$ and correlates residuals, tested with $df = n - 4$.

## 2. Independent-Pool Benjamini-Hochberg FDR

Including nested spatial aggregates (e.g. `all_veg` alongside mutually exclusive `forest` and `grass`) in a single BH-FDR pool violates test independence and distorts $q$-values. Assign separate `fdr_pool` identifiers in `--targets-json` so BH-FDR is computed strictly within each independent pool.

## 3. Leakage-Free LOOCV Ridge Regression & Bootstrap CI

In small samples ($n \approx 15\text{--}40$), detrending or standardizing on the full dataset before cross-validation leaks held-out trend/scale information into training folds. `climate_attribution.py` performs inside **every LOOCV fold $i$**:
1. Fit linear trend $(s_y, b_y)$ and $(s_{x,j}, b_{x,j})$ on training years $t \neq i$.
2. Compute training residuals and $(\mu_{\text{tr}}, \sigma_{\text{tr}})$ to z-standardize training data; apply the **same** training trend and $(\mu_{\text{tr}}, \sigma_{\text{tr}})$ to held-out year $i$.
3. Fit centered ridge $\hat{\beta}_\alpha = (X_c^\top X_c + \alpha I)^{-1} X_c^\top y_c$ across $\alpha \in [10^{-1}, 10^{2.5}]$, invert back to raw units, and compare MSE against a fold-internal linear-trend-only null model to compute $\text{LOOCV } R^2 = 1 - \text{MSE}_{\text{ridge}} / \text{MSE}_{\text{null}}$.
4. Compute 95% confidence intervals via $B$ bootstrap resamples, re-detrending and re-standardizing inside each resample.

## 4. Per-Slot Theil-Sen Detrended Z-Score Anomaly

Long-term greening or warming trends shift later-decade observations upward, masking recent extreme shocks (e.g. typhoons, droughts, frosts) under static climatological anomalies. For each seasonal bin $b$ (e.g. 24 half-monthly bins), `detrended_anomaly_resilience.py` fits a Theil-Sen line on high-coverage composites ($\text{coverage} \ge 20\%$), computes expected baseline $\hat{y}_{b,t}$, residual standard deviation $\sigma_b$, and drift-free $Z_{b,t} = (y_{b,t} - \hat{y}_{b,t}) / \sigma_b$.
