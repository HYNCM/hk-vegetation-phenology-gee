# Google Earth Engine 香港 26 年（2000–2025）跨代融合植被物候与气候归因研究工程（v4.0 基线 + v5.2 评审修订）

面向香港（Hong Kong）长时间序列遥感物候与气候归因研究的本地 Google Earth Engine（GEE）Python 工程。系统融合 **Landsat 5 TM / 7 ETM+（≤2021）/ 8 OLI / 9 OLI-2** 与 **Sentinel-2A/B/C（2019–2025, B8A）**，在 `v4.0` 核心流水线与 `v5.2` 同行评审统计/制图/手稿修订套件中全面落地：
- **Collection 2 原生分位数 RMA 级联线性校准与 LOYO-CV / 60 m 像元级验证**：废除针对 C1/LaSRC 的外部通带系数，采用重叠期五分位数配对构建 `L7->OLI`、`L5->L7->OLI` 与 `S2(B8A)->OLI` 一阶 RMA 回归，并通过按年留一交叉验证（LOYO-CV，样本外 SD 比 `1.0011–1.0026`）与 60 m 像元级敏感性验证泛化精度；
- **三轨消融对照与严格完整年门限**：并行运行主轨（`Fused_L5789_S2`）、纯 Landsat 轨（`Pure_Landsat`）与等密度融合消融轨（`EqualDensity_Fused`），并收紧门限（`qc_retention>=75%` 且 `order2>=50%`）自动剔除仅 67.95% 保留率的 2012 崩坏年；
- **陡坡地形阴影 SCS+C 灵敏度试验与导数法解耦**：定量验证陡坡纯林地南北坡差异中太阳几何阴影的贡献，并增设与振幅解耦的解析一阶导数拐点指标（`SOS_deriv_doy`, `EOS_deriv_doy`）；
- **香港天文台（HKO）官方百年数据校验与去冗余归因**：自动拉取 HKO 官测月数据交叉检验 ERA5-Land，并将 BH-FDR 检验池重构为空间互斥的林地与草地；
- **逐槽去趋势无漂移 Z-EVI**：消除 26 年变绿漂移对近期超强台风与寒潮评估的掩盖。

## 目录结构

```text
gee/
├── .env                                    # 本地环境变量（已忽略提交）
├── .env.example                            # 环境变量配置模板
├── pyproject.toml                          # 本地包配置（gee-ts）
├── requirements.txt                        # Python 依赖清单
├── src/gee_ts/
│   ├── __init__.py
│   ├── config.py                           # 读取 .env、注入代理并初始化 GEE
│   ├── roi.py                              # 研究区矢量、五重长期稳定植被掩膜与 DEM 分区
│   ├── landsat_fusion.py                   # 跨代光谱校准、分片 computePixels 与 0.1 天物候反演
│   ├── s2_evi.py                           # Sentinel-2 多指数（红边）与地形校正工具
│   ├── phenology.py                        # 跨年 Double Logistic 三算法集合与趋势工具
│   ├── climate.py                          # 香港陆地精确缓冲 ERA5-Land / HKO 站点气象聚合
│   └── attribution.py                      # BH-FDR 偏相关、PCA、LOOCV 岭回归与极端事件诊断
├── scripts/
│   ├── test_connection.py                  # GEE 首次 OAuth 认证与连通性测试
│   ├── run_hk_landsat_s2_26yr.py           # 2000–2025（26 年）全流程实证与制图主脚本
│   └── export_hk_phenology_geotiff.py      # 10 波段含质控（3 天精度）年度物候 GeoTIFF 导出脚本
├── notebooks/
│   └── 02_hk_phenology_analysis.ipynb      # geemap 交互空间可视化与 26 年成果分析 Notebook
├── data/
│   ├── hong_kong.geojson                   # 香港行政边界矢量
│   ├── hk_landsat_s2_26yr_16d_raw.csv      # 2000–2025 校准融合半月合成区域 EVI 时序
│   ├── hk_era5_monthly_1999_2026.csv       # 1999-12 至 2026-02 香港陆地 ERA5-Land 月度气象
│   ├── hko_monthly_1999_2026.csv           # 1999-12 至 2026-02 香港天文台官测月度气象（独立校验）
│   └── hk_phenology_60m_2000_2025_cube.npz # 26 年全港 60m 逐像元物候立方体与空间趋势压缩包
└── outputs/
    └── hk_phenology/                       # 最终 26 年成果表（01–12、06b、08b CSV）与高清图表（fig01–fig06 PNG）
```

## 快速开始

### 1. 激活环境与连通性验证

```bash
source .venv/bin/activate
python scripts/test_connection.py --auth   # 首次使用需浏览器 OAuth 授权
python scripts/test_connection.py          # 后续直接验证连通性
```

### 2. 运行 2000–2025（26 年）跨代融合主流程

```bash
MPLCONFIGDIR=/tmp/mpl_cache python -u scripts/run_hk_landsat_s2_26yr.py
```

### 3. 批量导出香港 2000–2025 像元级 10 波段 GeoTIFF（至 Google Drive）

输出波段：`SOS_doy`、`POS_doy`、`EOS_doy`、`LOS_days`、`Index_max`、`Index_amp`、`fit_R2`、`fit_RMSE`、`n_clear_obs`、`max_gap_days`。

```bash
# 先预览校验 2005 年历史期 10 波段构图与示例林地像元抽样
python scripts/export_hk_phenology_geotiff.py --sensor-mode fused --mask-mode longterm_stable --start-year 2005 --end-year 2005 --scale 30 --sample-check

# 确认无误后附加 --submit 提交 2000-2025 全周期后台导出
python scripts/export_hk_phenology_geotiff.py --sensor-mode fused --mask-mode longterm_stable --start-year 2000 --end-year 2025 --scale 30 --submit
python scripts/export_hk_phenology_geotiff.py --status
```

### 4. 启动 JupyterLab 查看空间图层与结果

```bash
jupyter lab notebooks/02_hk_phenology_analysis.ipynb
```
