# MotionLab

单文件命令行 GPX 运动数据分析与合成轨迹生成工具。仅依赖 `gpxpy`、`matplotlib` 与 Python 标准库，无 GUI 或网页依赖，支持在终端中完成轨迹生成、多段隔离分析、离线图表绘制与审计报告导出。

## 核心特性

- **GPX 1.1 解析与容错**：基于 `gpxpy` 解析标准 GPX 文件，处理空文件、损坏 XML、缺失海拔与异常时间戳。
- **多 `<trkseg>` 严格隔离**：按 `<trkseg>` 分组保留轨迹段结构，不在段间跨连首尾点；总时长取首末有效时间差，并在报告中注明包含段间间隔。
- **无效坐标点断开分段**：遇到 `A → 无效坐标点 → C` 时直接断开当前连续片段，不跨过无效点直接连接 `A` 与 `C` 计算距离。
- **15.0 m/s 跳点粗筛与异常审计**：默认以 `15.0 m/s`（`54.0 km/h`，可配置）识别 GPS 跳点，记录结构化 `anomaly_audit`（`segment_index`、`trkseg_index`、`start_time`、`end_time`、`dt`、`distance`、`speed`、`reason`）；同一 `<trkseg>` 内连续出现 `>= 3` 个异常分段时输出低可信警告。
- **双口径指标核验与降级**：同时输出原始总距离与清洗后总距离、主平均配速（总时长 ÷ 清洗后距离）与参考配速（仅保留分段时长之和 ÷ 清洗后距离）、原始最高分段速度（含分段索引与是否被剔除）与清洗后最高分段速度。完全无时间信息时保留距离分析并将时间相关指标显示为 `N/A`。
- **OU 随机过程合成轨迹（菜单 4）**：基于 400 m 校准基准轨迹与离散 Ornstein-Uhlenbeck（OU）均值回归过程生成平滑配速波动，叠加起步渐进与尾段提速趋势、法向米级高斯横向偏移、毫秒级时间抖动与微幅海拔起伏，并支持自定义目标里程、基准配速与随机种子。
- **19 项内置自测**：通过 `--self-test` 一键覆盖几何距离、配速计算、多段隔离、断点不跨连、跳点阈值、连续异常告警、时间缺失降级、双口径一致性与 OU 合成轨迹校验。

## 目录结构

```text
MotionLab/
├── MotionLab.py                              # 单文件主程序与 19 项内置自测
├── requirements.txt                          # 依赖清单（gpxpy、matplotlib）
├── LICENSE                                   # MIT License
├── .gitignore                                # Git 忽略规则
├── README.md                                 # 项目说明文档
├── sample_data/
│   └── example.gpx                           # 400m × 3 圈合成基准轨迹样例
└── output/
    ├── charts/
    │   └── track_analysis_20261209_172905.png    # 轨迹、速度与配速分析示例图
    └── reports/
        ├── synthetic_ou_20261209_172904.gpx      # OU 随机过程合成轨迹样例
        ├── report_20261209_172905.json           # 结构化分析与审计报告样例
        └── segments_20261209_172905.csv          # 清洗后有效分段明细样例
```

## 快速运行

安装依赖（建议 Python 3.10+）：

```bash
pip install gpxpy matplotlib
```

运行 19 项内置自测：

```bash
python MotionLab.py --self-test
```

启动交互式命令行菜单：

```bash
python MotionLab.py
```

菜单功能包括：生成/导入 GPX（1）、运动数据分析（2）、绘制轨迹与速度/配速图（3）、生成 OU 合成运动数据（4）、导出 JSON/CSV 报告（5）。

## 离线分析图示例

![轨迹与速度配速分析示例](output/charts/track_analysis_20261209_172905.png)

左侧展示经纬度二维轨迹（合成 OU 轨迹会自动叠加浅灰虚线所示的 400 m 基准轨迹作对照），右侧依次展示有效分段速度与有效分段配速变化曲线及平均基准线。

## `SYNTHETIC` 合成数据声明

仓库中 [sample_data/example.gpx](sample_data/example.gpx) 与 [output/reports/synthetic_ou_20261209_172904.gpx](output/reports/synthetic_ou_20261209_172904.gpx) 均为程序生成的 `SYNTHETIC / 合成数据`（已在 GPX 的 `metadata.name`、`description` 与 `keywords` 中标注），仅用于算法验证与软件测试，不代表真实运动采集数据。
