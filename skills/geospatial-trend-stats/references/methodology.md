# Geospatial Trend Statistics — Methodology Reference

## 1. Theil-Sen Slope & Standard Mann-Kendall Test

For a time series $(t_1, y_1), \dots, (t_n, y_n)$ sorted by $t$:

- **Theil-Sen median slope**:
  $$\hat{\beta} = \operatorname{median}_{i < j} \left(\frac{y_j - y_i}{t_j - t_i}\right)$$
- **Mann-Kendall $S$ statistic**:
  $$S = \sum_{i=1}^{n-1} \sum_{j=i+1}^{n} \operatorname{sgn}(y_j - y_i)$$
- **Continuity-corrected variance & Z-score**:
  $$\operatorname{Var}(S) = \frac{n(n-1)(2n+5)}{18}, \quad Z = \begin{cases} \frac{S-1}{\sqrt{\operatorname{Var}(S)}} & S > 0 \\ 0 & S = 0 \\ \frac{S+1}{\sqrt{\operatorname{Var}(S)}} & S < 0 \end{cases}$$

For 3D `(T, H, W)` raster cubes, `cube_sen_mk_fdr.py` computes all $T(T-1)/2$ pairwise differences in vectorized batches so hundreds of thousands of pixels complete in seconds.

## 2. Hamed & Rao (1998) Autocorrelation-Modified Mann-Kendall

Positive lag-$k$ serial correlation in detrended residuals inflates $\operatorname{Var}(S)$ and produces false positives under standard MK. Following Hamed & Rao (1998):

1. Detrend the series using the Theil-Sen slope: $r_i = y_i - \hat{\beta} t_i$.
2. Convert $r_i$ to ranks $R_i$ and compute lag-$k$ sample autocorrelations $\rho_k$ of the ranks for $k = 1, \dots, n-2$.
3. Retain only lags exceeding the 95% white-noise threshold $|\rho_k| > 1.96 / \sqrt{n}$.
4. Compute the variance inflation factor (ESS factor $n/n^*$):
   $$\frac{n}{n^*} = 1 + \frac{2}{n(n-1)(n-2)} \sum_{k=1}^{n-2} (n-k)(n-k-1)(n-k-2)\rho_k$$
5. Use $\operatorname{Var}^*(S) = \operatorname{Var}(S) \cdot \max(n/n^*, 1)$ to obtain $Z_{\text{HR}}$ and $p_{\text{HR}}$.

## 3. Benjamini-Hochberg FDR & Coarse-Block Robustness

- **Benjamini-Hochberg FDR**: Given $m$ valid tests sorted by $p_{(1)} \le \dots \le p_{(m)}$, adjusted $q$-values are $q_{(i)} = \min_{j \ge i} \min\left(\frac{m \, p_{(j)}}{j}, 1\right)$.
- **Spatial Block Aggregation**: Grouping fine pixels into non-overlapping $B \times B$ blocks (taking the spatial block median per time step) reduces spatial autocorrelation and pixel-level noise before applying Hamed-Rao MK + BH-FDR.
