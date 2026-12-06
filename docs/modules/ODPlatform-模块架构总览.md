# ODPlatform 模块架构总览

> **文档版本：** 1.0
> **生成日期：** 2026-06-16
> **说明：** 本文档合并自 `docs/modules/` 下的 10 个模块文档（01-common ~ 10-visualization），提供 ODPlatform 全模块的一体化架构参考。

---

## 目录

1. [common — 公共基础设施](#1-common--公共基础设施)
2. [CLI — 命令行入口](#2-cli--命令行入口)
3. [data_pipeline — 数据准备流水线](#3-data_pipeline--数据准备流水线)
4. [data_validation — 数据质检](#4-data_validation--数据质检)
5. [runtime_config — 运行时配置](#5-runtime_config--运行时配置)
6. [training — 训练服务](#6-training--训练服务)
7. [evaluation — 评估服务](#7-evaluation--评估服务)
8. [inference — 推理服务](#8-inference--推理服务)
9. [frame_source — 统一帧输入源抽象](#9-frame_source--统一帧输入源抽象)
10. [visualization — 检测结果美化引擎](#10-visualization--检测结果美化引擎)
11. [模块间依赖关系总图](#11-模块间依赖关系总图)
12. [设计模式汇总](#12-设计模式汇总)

---

## 1. common — 公共基础设施

### 模块概述

`common/` 是 ODPlatform 的共享基础层，为所有业务子系统提供路径解析、日志配置、环境探测、字符串格式化、性能计时、结果数据结构和项目重置等通用能力。

**核心设计原则：**
- **防御式编程** — 所有模块对缺失依赖、缺失文件、异常输入都优雅降级，绝不崩溃
- **零外部依赖优先** — 多数模块仅使用 Python 标准库
- **SSoT（单一数据源）** — `paths.py` 是全部目录路径的唯一来源

### 目录结构

```
common/
├── __init__.py            # 空包标记
├── paths.py               # 项目路径解析（SSoT）
├── constants.py           # 全局常量与词汇表
├── logging_utils.py       # 日志配置（文件 + 彩色控制台）
├── log_rename.py          # 训练后日志文件重命名
├── model_path.py          # 模型文件统一查找
├── result.py              # TrainMetrics 数据结构与格式化
├── config_log.py          # 配置参数日志输出
├── performance_utils.py   # @time_it 性能计时装饰器
├── string_utils.py        # CJK 宽度感知的字符串/表格格式化
├── system_utils.py        # 环境信息采集（OS/CPU/GPU/依赖）
└── restart.py             # 工作区重置工具（白名单模式）
```

### 核心功能详解

#### 1.1 paths.py — 路径解析（SSoT）

使用**标记文件模式**定位项目根目录：从当前文件向上查找 `.odp-workspace` 标记文件，或读取 `ODP_WORKSPACE_ROOT` 环境变量。

| 常量 | 说明 |
|---|---|
| `ROOT_DIR` | 工作区根目录 |
| `APP_DIR` | platform 应用根目录 |
| `DATA_DIR` | 共享数据目录 |
| `MODELS_DIR` | 模型存储目录 |
| `RUNS_DIR` | 运行输出目录 |
| `RAW_DATA_DIR` | 原始数据集目录 |
| `CONFIGS_DIR` | 配置文件目录 |
| `LOGGING_DIR` | 日志目录 |
| `DATASET_CONFIGS_DIR` | 数据集 YAML 配置目录 |
| `RUNTIME_CONFIGS_DIR` | 运行时配置目录 |
| `PRETRAINED_MODELS_DIR` | 预训练模型目录 |
| `CHECKPOINTS_DIR` | 训练检查点归档目录 |

主要函数：`raw_dataset_root()`、`dataset_yaml_path()`、`runtime_config_path()`、`get_dirs_to_initialize()`、`get_dirs_to_reset()`、`is_protected()`。

#### 1.2 constants.py — 全局常量

使用**类级别字符串常量**而非 Python `Enum`，因为注册系统直接消费字符串。

- `AnnotationFormat`: YOLO / COCO / PASCAL_VOC
- `Task`: DETECT / SEGMENT
- `SplitStrategy`: RANDOM / STRATIFIED
- 覆盖率阈值：`COVERAGE_HARD_THRESHOLD = 0.5`，`COVERAGE_SOFT_THRESHOLD = 0.9`
- 配对缺失阈值：`PAIR_MISSING_ERROR_RATIO = 0.5`，`PAIR_MISSING_WARN_RATIO = 0.15`

#### 1.3 logging_utils.py — 日志配置

配置 `"odp_platform"` 命名根日志器，挂载 FileHandler（详细格式）+ StreamHandler（colorlog 彩色控制台）。**幂等性**保证重复调用不会重复添加 Handler；`propagate = False` 阻止日志冒泡。

#### 1.4 其他模块一览

| 模块 | 功能 | 设计要点 |
|---|---|---|
| `log_rename.py` | 训练后日志重命名 | 关闭旧 Handler → 物理重命名 → 创建新 Handler，永不抛异常 |
| `model_path.py` | 模型文件查找 | 4 分支路径解析：绝对路径 → CWD → 预训练目录 → 回退原始字符串 |
| `result.py` | TrainMetrics 数据结构 | frozen dataclass，NaN → None |
| `config_log.py` | 配置日志输出 | 展示最终生效配置值及来源链路 |
| `performance_utils.py` | 性能计时装饰器 | `@time_it`，使用 `time.perf_counter()`，自动单位选择 |
| `string_utils.py` | CJK 字符串格式化 | 纯标准库实现 Unicode 范围启发式判断，不依赖 `wcwidth` |
| `system_utils.py` | 环境信息采集 | 10 维度快照，每个采集器 try/except 保护，缺失 → `"N/A"` |
| `restart.py` | 工作区重置 | 白名单 + 双重确认 + 清单审计 + 断点续删 |

### 使用示例

```python
from odp_platform.common.paths import ROOT_DIR, dataset_yaml_path
from odp_platform.common.logging_utils import get_logger
from odp_platform.common.performance_utils import time_it
from odp_platform.common.system_utils import log_system_info

logger = get_logger(LOGGING_DIR, log_type="my_tool")

@time_it(name="数据处理")
def process():
    ...

log_system_info(logger)
```

---

## 2. CLI — 命令行入口

### 模块概述

`cli/` 定义了 ODPlatform 的全部 CLI 命令入口。每个文件对应一个 `odp-*` 命令，负责任务的参数解析、日志初始化和业务模块调用。

### CLI 命令总览

| 命令 | 模块 | 用途 |
|---|---|---|
| `odp-init` | `init_project.py` | 创建项目目录结构 |
| `odp-reset` | `reset_project.py` | 安全重置工作区 |
| `odp-transform` | `transform_data.py` | 数据格式转换与切分 |
| `odp-validate` | `validate_data.py` | 数据集质检 |
| `odp-train` | `train_model.py` | 模型训练 |
| `odp-eval` | `eval_model.py` | 模型评估 |
| `odp-infer` | `infer_model.py` | 模型推理 |

### 关键命令详解

#### 2.1 odp-transform — 数据格式转换

```bash
odp-transform --dataset PKLot --format pascal_voc --task detect
odp-transform --dataset my_data --format coco --train-rate 0.8 --val-rate 0.1 --split-strategy stratified
odp-transform --dataset my_yolo --format yolo --classes "car,person,bike"
```

退出码：0=成功, 1=异常, 2=数据不足, 3=参数错误

#### 2.2 odp-train — 模型训练

```bash
odp-train --config my_train.yaml --model yolo11n.pt
odp-train --data PKLot --epochs 100 --batch 16
odp-train --no-pre-validate --experiment-name exp_v1 --device 0
```

训练流程：配置加载 → 系统信息采集 → 模型路径解析 → 数据集 YAML 解析 → 训练前质检 → Ultralytics 训练 → 日志重命名 → 检查点归档 → 指标提取 → 审计快照写入。

#### 2.3 odp-eval — 模型评估

```bash
odp-eval --weights best.pt --data PKLot
odp-eval --weights runs/train/weights/best.pt --data my_data --split test --json metrics.json
```

#### 2.4 odp-infer — 模型推理

```bash
odp-infer --source 0                          # 摄像头
odp-infer --source video.mp4 --model best.pt   # 视频文件
odp-infer --source images/ --save              # 图片目录
odp-infer --source rtsp://... --show           # RTSP 流
odp-infer --source 0 --camera-motion fixed     # 固定摄像头 + 车位检测
```

### 设计思想

1. **薄 CLI 层** — CLI 模块仅负责参数解析和日志初始化，业务逻辑完全委托给对应的业务子系统
2. **CLI → 服务 → 引擎** — 三层架构：CLI 解析参数 → Service 编排流程 → 引擎执行业务
3. **统一的退出码** — 0=成功, 1=失败, 2=数据/配置问题, 130=用户中断

---

## 3. data_pipeline — 数据准备流水线

### 模块概述

`data_pipeline/` 负责将原始数据集从各种标注格式（Pascal VOC、COCO、YOLO）转换为 YOLO 格式，按指定比例切分为 train/val/test 三个子集，并将文件物化到规范的目录结构中。

**核心设计原则：**
- **插件化注册机制** — 新增格式转换器或切分策略只需新增一个 `.py` 文件
- **临时目录隔离** — 中间产物写入 tempfile，不污染原始数据
- **快速失败** — 在开始处理前检查覆盖率，不满足条件立即报错
- **可复现** — sorted glob + 固定 random_state 保证确定性输出

### 目录结构

```
data_pipeline/
├── __init__.py              # 公开 API 门面
├── registry.py              # 格式转换器注册表（@register 装饰器）
├── service.py               # 转换调度层
├── orchestrator.py          # 端到端流水线编排器（DatasetPipeline）
├── core/                    # 格式转换器：pascal_voc / coco / yolo
└── split/                   # 切分子系统
    ├── manifest.py          # SplitManifest 数据定义
    ├── splitter.py          # 切分调度层
    ├── materializer.py      # 文件物化器
    ├── yaml_writer.py       # dataset.yaml 生成器
    ├── strategy_registry.py # 切分策略注册表
    └── strategies/          # random_split / stratified_split
```

### 核心功能详解

#### 3.1 格式转换器注册表

基于装饰器的插件注册系统，支持延迟加载和自动发现：

```python
@register("pascal_voc", supported_tasks=(Task.DETECT,))
def convert_voc(input_dir, output_labels_dir, options) -> list[str]:
    ...
```

- 首次调用 `get_converter()` 时通过 `pkgutil.iter_modules` 扫描 `core/` 目录
- 失败重试：`_LAZY_INITIALIZED` 仅在所有导入成功后设置为 True

#### 3.2 三种格式转换器

| 转换器 | 支持任务 | 说明 |
|---|---|---|
| Pascal VOC | detect | 读取 XML 标注 → 坐标归一化 → YOLO 格式 |
| COCO | detect, segment | 委托 ultralytics.data.converter.convert_coco |
| YOLO | detect, segment | 透传（优先硬链接，失败回退 copy） |

#### 3.3 流水线编排器 (DatasetPipeline)

```python
pipeline = DatasetPipeline(
    dataset_name="PKLot",
    annotation_format="pascal_voc",
    task="detect",
    train_rate=0.8, val_rate=0.1,
    split_strategy="stratified",
)
result = pipeline.run()
```

工作流程：检查原始数据 → 获取转换器 → 创建临时目录 → 格式转换 → 图像-标签配对 → 构建 per-image 类别分布 → 切分 → 物化到输出目录 → 生成 dataset.yaml。

#### 3.4 切分子系统

- **随机切分**：两阶段 sklearn `train_test_split`
- **分层切分**：以每张图片最频繁类别作为分层键，无标注图片用 `"__empty__"` 哨兵键

### 设计模式总结

| 模式 | 应用位置 | 说明 |
|---|---|---|
| 插件注册表 + 装饰器 | `registry.py`, `strategy_registry.py` | 新增格式/策略只需新建文件 |
| 参数对象 | `ConvertOptions`, `SplitOptions` | 统一函数签名 |
| 策略模式 | `split/strategies/` | random/stratified 可互换 |
| 门面/调度器 | `service.py`, `splitter.py` | 验证输入 → 委派给注册实现 |
| 临时目录隔离 | `orchestrator.py` + `tempfile` | 中间产物不污染源目录 |

---

## 4. data_validation — 数据质检

### 模块概述

`data_validation/` 对准备好的 YOLO 格式数据集进行**只读质检**，检查结构和内容问题，生成结构化的质检报告，并返回语义化退出码。

**核心设计原则：**
- **只读操作** — 质检不修改任何文件
- **插件化检查项** — 新增检查只需新建一个 `.py` 文件
- **不可变数据流** — 全部领域对象为 frozen dataclass
- **防御式执行** — 单个检查失败不中断其他检查
- **多格式报告** — 支持 logger 输出、JSON、字典三种渲染格式

### 核心领域模型

```python
class CheckSeverity(IntEnum):
    INFO = 0      # 信息
    WARNING = 1   # 警告
    ERROR = 2     # 错误

@dataclass(frozen=True)
class CheckResult:
    name: str                     # 检查项名称
    severity: CheckSeverity       # 严重度
    summary: str                  # 一句话摘要
    details: dict                 # 详细数据
    passed: bool                  # severity != ERROR

@dataclass(frozen=True)
class ValidationReport:
    summary: DatasetSummary
    results: tuple[CheckResult, ...]

    @property
    def overall_severity(self) -> CheckSeverity  # max(results.severity)
    @property
    def passed(self) -> bool                     # no ERROR
    @property
    def exit_code(self) -> int                   # 0/1/2
```

### 七项质检详解

| 序号 | 检查项 | 说明 |
|---|---|---|
| [10] | yaml_schema | YAML 结构完整性、`nc` 与 `len(names)` 一致性 |
| [20] | pair_existence | 图像-标签配对率，阈值 15% 警告 / 50% 报错 |
| [25] | unannotated_images | 细粒度三类：missing_label / unreadable_label / empty_or_invalid |
| [30] | label_format | 逐行验证：字段数、类型解析、cls_id 范围、坐标范围 |
| [35] | degenerate_boxes | width≤0 或 height≤0 的退化框检测 |
| [40] | split_uniqueness | 跨切分重复样本检测 |
| [45] | label_reasonableness | 缺失类别、训练集未见类别、稀有类别检测 |

### 质检服务流程

```
_load_yaml() → build_snapshot() → 组装 CheckContext → list_checks() → 逐项执行 → 聚合 ValidationReport
```

报告渲染支持三种格式：`render_to_logger()`（人类可读）、`report_to_json()`（JSON）、`report_to_dict()`（普通 dict）。

---

## 5. runtime_config — 运行时配置

### 模块概述

`runtime_config/` 提供基于 Pydantic 的配置模型和来源感知的配置合并引擎，为训练、验证、推理三种模式提供强类型、可追溯的配置管理。

**核心设计原则：**
- **Pydantic 强类型验证** — 所有配置字段都有类型约束和边界检查
- **来源追踪** — 每个字段记录完整的覆盖链路
- **优先级显式** — 合并优先级固化在 `build_*` 函数中
- **反射式文档** — 配置模板生成器从 Pydantic Field 元数据自动生成 YAML 模板

### 配置优先级

```
DEFAULT < YAML < ENV < extra_sources < CLI
(最低优先级)                            (最高优先级)
```

### 三个配置模型

| 模型 | 文件 | 新增字段数 | 关键特性 |
|---|---|---|---|
| `YOLOTrainConfig` | `train.py` | +52 | 11 个分组（训练控制/优化器/学习率/损失权重/数据增强/验证等） |
| `YOLOValConfig` | `val.py` | +11 | split/conf(0.001)/iou/max_det/half/save_json 等 |
| `YOLOInferConfig` | `infer.py` | +17 | source/conf(0.25)/vid_stride/save_txt/save_crop/show 等 |

### ConfigMerger — 来源合并引擎

```python
merger = ConfigMerger(track_sources=True, merge_strategy="shallow", none_policy="skip")

config = merger.merge(YOLOTrainConfig, [
    ("YAML", yaml_dict),
    ("ENV", env_dict),
    ("CLI", cli_dict),
])

# 查询字段来源
print(merger.get_metadata("epochs").chain_str())
# → "100(CLI) <- 50(YAML) <- 100(DEFAULT)"

# 生成报告
print(merger.get_source_report())      # 按来源分组
print(merger.get_conflict_report())    # 被覆盖的字段
```

设计要点：`none_policy="skip"` 防止低优先级源的 `None` 值覆盖已有值；`extra="forbid"` 捕获拼写错误的 YAML 键。

### ConfigGenerator — 配置模板生成器

```bash
odp-gen-config train              # 生成 train.yaml
odp-gen-config val                # 生成 val.yaml
odp-gen-config infer -o my.yaml   # 自定义路径
```

从 Pydantic 配置类反射式生成带注释的 YAML 模板，包含：分组字段、中文注释、示例值、默认值、FAQ 页脚。

---

## 6. training — 训练服务

### 模块概述

`training/` 是训练子系统的编排层，负责配置加载、数据集质检、YOLO 训练执行、检查点归档和审计快照的全流程编排。

**核心设计原则：**
- **永不抛异常** — 所有异常被捕获并打包进 `TrainResult`
- **审计可追溯** — 每个实验生成 `odp_audit.json` 审计文件
- **检查点安全** — 训练完成后自动归档 `best.pt`/`last.pt` 到独立目录

### 六阶段流水线

```
Phase 1: 配置加载与合并
  ├── 解析 yaml_path → ConfigMerger → YOLOTrainConfig
  └── 记录系统信息 + 配置来源报告

Phase 2: 数据集预验证
  ├── 解析 data 字段 → D4 validate_dataset
  └── 验证失败 → 返回 TrainResult(success=False)

Phase 3: 训练执行
  ├── 懒导入 ultralytics.YOLO → model.train(**kwargs)
  └── 处理 KeyboardInterrupt

Phase 4: 输出整理
  └── 日志文件重命名 + 提取 run_dir

Phase 5: 指标提取
  └── TrainMetrics.from_yolo_results + log_train_metrics

Phase 6: 审计快照 + 归档
  ├── 写入 odp_audit.json
  └── archive_checkpoints → CHECKPOINTS_DIR
```

### 核心数据结构

```python
@dataclass(frozen=True)
class TrainResult:
    success: bool
    exit_code: int
    error: str | None
    metrics: TrainMetrics | None
    run_dir: Path | None
    best_checkpoint: Path | None
    last_checkpoint: Path | None
    audit_path: Path | None
    train_time: float
    log_path: Path | None
```

### 审计文件 (odp_audit.json)

每次训练生成审计 JSON，包含：schema_version、timestamp、config 快照、config_merger 来源报告、validation 质检报告、system_info 环境信息、metrics 训练指标、train_time_sec、run_dir、checkpoints。

---

## 7. evaluation — 评估服务

### 模块概述

`evaluation/` 是模型评估子系统的编排层，负责权重解析、配置加载、数据集质检、YOLO 模型验证、指标收集以及美化后的验证批次图重新生成。

**核心设计原则：**
- **与训练服务同构** — 遵循相同的流水线模式
- **永不抛异常** — 所有异常被捕获并打包进 `ValResult`
- **美化验证图** — 评估后使用 `BeautifyVisualizer` 重新生成验证批次图

### 八阶段流水线

```
Phase 1: 权重解析（绝对路径 / CWD / CHECKPOINTS_DIR / discover_best_model 回退）
Phase 2: 配置加载与合并（DEFAULT < YAML < ENV < CLI → YOLOValConfig）
Phase 3: 数据集解析（data 字段 → nc, names）
Phase 4: 数据集预验证（D4 validate_dataset，可跳过）
Phase 5: 模型评估（model.val()）
Phase 6: 指标提取（ValMetrics.from_yolo_results）
Phase 7: 验证批次图重新生成（BeautifyVisualizer legend 模式）
Phase 8: 结果返回（ValResult，无审计文件写入）
```

### 核心数据结构

```python
@dataclass(frozen=True)
class ValMetrics:
    task: str
    mAP50: float
    mAP50_95: float
    precision: float
    recall: float
    f1_score: float
    fitness: float
    per_class: dict[str, PerClassAP]
    speed: ValSpeed
```

### 与训练子系统的对比

| 维度 | training | evaluation |
|---|---|---|
| 配置文件 | train.yaml | val.yaml |
| 配置类 | YOLOTrainConfig | YOLOValConfig |
| 模型操作 | model.train() | model.val() |
| 指标结构 | TrainMetrics | ValMetrics |
| 检查点归档 | ✅ | ❌ |
| 审计文件 | ✅ | ❌ |
| 批次图 | ❌ | ✅ 重新生成美化批次图 |

---

## 8. inference — 推理服务

### 模块概述

`inference/` 提供完整的 YOLO 推理流水线，支持图片、视频、摄像头、RTSP 流输入，具备多线程采集-推理-渲染-显示四段式架构、车位占用检测、业务钩子定制和可插拔输出适配。

**核心设计原则：**
- **三段式可扩展性** — OutputSink / InferHooks / CancelToken 三个"接缝"供外部定制
- **多线程解耦** — 采集、推理、渲染、显示四个阶段独立线程
- **永不抛异常** — 所有异常打包进 `InferResult.error`
- **实时优先** — 摄像头源使用 latest-wins 队列，视频源使用阻塞队列

### 四段式多线程流水线

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Reader      │    │  Main        │    │  Renderer    │    │  Display     │
│  (daemon)    │───→│  (predict)   │───→│  (draw)      │───→│  (imshow)    │
│ 采集帧       │    │ YOLO 推理    │    │ 美化 + HUD   │    │ 显示 + 按键  │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

- 摄像头源：`queue.Queue(maxsize=1)` + latest-wins 语义
- 视频/图片源：阻塞队列（不丢帧）
- 四个取消检查点，首帧 GPU 预热心跳
- 渲染线程断路器：连续 10 次失败 → 线程退出

### 可扩展"接缝"

| 接缝 | 说明 |
|---|---|
| **OutputSink** | 输出适配器（LocalFileSink / NullSink / 自定义），open → write → close |
| **InferHooks** | 生命周期回调：on_frame / on_progress / on_complete / on_error |
| **CancelToken** | 可取消令牌：cancel() / is_cancelled() / wait() |

### 车位追踪 (parking.py)

| 模式 | 说明 |
|---|---|
| 固定摄像头 (`SlotTracker`) | 预定义 ROI 多边形 + `pointPolygonTest` + IoU 后备匹配 |
| 移动摄像头 (`MovingSlotTracker`) | 帧间 IoU 贪心匹配 + EMA 平滑(alpha=0.7) + 消失阈值过滤 |

### FPS 测量 (overlay.py)

五维度 FPS：`fps_capture`（采集）、`fps_infer`（推理）、`fps_render`（渲染）、`fps_loop`（主循环）、`fps_current`（瞬时 30 帧滑动窗口）。

### 使用示例

```python
from odp_platform.inference import (
    infer_yolo, InferService,
    LocalFileSink, InferHooks, CancelToken,
)

# Web/桌面集成
def on_frame(event):
    send_to_client(event.annotated, event.n_detections)

service = InferService()
result = service.predict(
    yaml_path="infer.yaml",
    pipeline_yaml="infer_pipeline.yaml",
    cli_args={"source": "video.mp4"},
    output_sink=RemoteSink("http://api/upload"),
    hooks=InferHooks(on_frame=on_frame),
    cancel_token=CancelToken(),
)
```

---

## 9. frame_source — 统一帧输入源抽象

### 模块概述

`frame_source/` 是一个**自包含**的帧输入源抽象层，支持摄像头、视频文件、单张图片和图片文件夹的统一读取接口，并提供多线程和异步包装器。设计目标是可直接复制到任何 Python 项目中使用。

> **版本：** 2.0.0 | **依赖：** opencv-python, numpy, pydantic ≥ 2.0（不依赖 ODPlatform 其他模块）

**核心设计原则：**
- **自包含** — 不引用宿主项目的任何基础设施
- **统一协议** — 所有输入源实现：`open()` → `read()` → `close()`
- **零拷贝** — `Frame.image` 直接传递 ndarray 引用
- **组合优于继承** — 包装器通过组合包装任意 `FrameSource`

### 核心类型

```python
class FrameSource(ABC):
    def open(self) -> bool: ...
    def read(self) -> Frame | None: ...
    def close(self) -> None: ...
    def seek(self, frame=None, time_sec=None) -> bool: ...
    # 内置：上下文管理器 + 迭代器协议

class SourceType(enum.Enum):
    CAMERA / VIDEO / IMAGE / IMAGE_FOLDER

@dataclass
class Frame:
    image: np.ndarray    # BGR 格式，零拷贝
    info: FrameInfo
```

### 四种具体源

| 源 | 说明 | 关键特性 |
|---|---|---|
| `CameraSource` | 摄像头 | MSMF 后端优化、参数设置顺序、延迟初始化、协商后验证 |
| `VideoSource` | 视频文件 | seekable=True，支持 frame/time_sec 跳转 |
| `ImageSource` | 单张图片 | 返回一次后返回 None，image 是 .copy() 副本 |
| `ImageFolderSource` | 图片文件夹 | seekable=True，损坏图片自动跳过 |

### 包装器

| 包装器 | 说明 |
|---|---|
| `ThreadedSource` | 后台 daemon 线程采集，支持 latest-wins / bounded 两种缓冲策略 |
| `AsyncSource` | async/await 接口，内部用 `asyncio.to_thread()` 卸载阻塞 I/O |

推荐组合：`AsyncSource(ThreadedSource(CameraSource(cfg)))` → 后台线程并行采集 + async 协议不阻塞事件循环。

### 工厂函数

```python
create_frame_source("0")           # 纯数字 → 摄像头
create_frame_source("video.mp4")   # 视频扩展名 → VideoSource
create_frame_source("image.jpg")   # 图片扩展名 → ImageSource
create_frame_source("images/")     # 目录 → ImageFolderSource
create_threaded_source("0", config) # 自动识源 + ThreadedSource
create_async_source("video.mp4")    # 自动识源 + ThreadedSource + AsyncSource
```

---

## 10. visualization — 检测结果美化引擎

### 模块概述

`visualization/` 是一个分层渲染引擎，提供检测框美化、中文标签支持、图例面板、碰撞检测等功能。采用模型无关的数据层设计，任何检测模型只需转换为统一的 `Detection` 列表即可使用。

> **版本：** 2.0.0

**核心设计原则：**
- **模型无关** — `Detection` 是统一的中间表示
- **分层架构** — 数据类型 → 布局计算 → 文本缓存 → 渲染器 → 门面
- **国际化优先** — 内置 100+ 中英文类别名映射，Pillow 渲染器原生支持中文
- **多模式渲染** — full（框+标签）/ legend（框+图例）/ both（全部）
- **自适应缩放** — 所有尺寸参数可按图片分辨率自适应调整（以 720p 为基准）

### 核心类型

```python
@dataclass
class Detection:
    x1: float; y1: float
    x2: float; y2: float
    class_name: str
    confidence: float       # [0, 1]
    class_id: int
    extra: dict | None = None

class DrawStyle(BaseModel):
    font_size: int = 26
    line_width: int = 2
    padding_x: int = 8
    padding_y: int = 6
    radius: int = 4
    text_color: tuple[int,int,int] = (255,255,255)
    label_bg_alpha: int = 200
    box_fill_alpha: float = 0.12
    label_position: LabelPosition = LabelPosition.ABOVE

    @classmethod
    def from_image_size(height, width, **overrides) -> DrawStyle:
        # 以 720p 为基准等比缩放
```

### 核心组件

| 组件 | 说明 |
|---|---|
| `labels.py` | 100+ 中英文类别名映射，支持运行时注册和从 dataset YAML 加载 |
| `text_cache.py` | 预计算文本边界框 → O(1) 查询，跨平台字体查找（精确路径 → 内置 fonts/ → 系统目录 → PIL 默认回退） |
| `draw_utils.py` | 纯 OpenCV 圆角矩形、三点位置优先级（ABOVE → INSIDE_TOP → BELOW）、碰撞检测引擎 |
| `renderers.py` | PillowTextRenderer（主力，支持中文，不做 BGR↔RGB 通道转换）和 OpenCVRenderer（回退） |

### BeautifyVisualizer — 主门面

```python
viz = BeautifyVisualizer(
    labels=["car", "person", "bus"],
    label_mapping={"car": "汽车"},
    color_mapping={"car": (0,255,0)},
)

# 三种渲染模式
viz.draw(image, detections, style, mode="full")    # 框 + 标签
viz.draw(image, detections, style, mode="legend")  # 框 + 图例面板
viz.draw(image, detections, style, mode="both")    # 全部

# 统计信息
print(viz.last_stats)  # {"汽车": 3, "行人": 1}
```

### 使用示例

```python
from odp_platform.visualization import (
    BeautifyVisualizer, DrawStyle,
    from_ultralytics, translate,
)

viz = BeautifyVisualizer(labels=["car", "person"])
detections = from_ultralytics(results[0], model.names)
style = DrawStyle.from_image_size(image.shape[0], image.shape[1])
annotated = viz.draw(image, detections, style, mode="both")
cv2.imwrite("output.jpg", annotated)
```

---

## 11. 模块间依赖关系总图

```
┌─────────────────────────────────────────────────────────────────────┐
│                            CLI 层                                    │
│  init / reset / transform / validate / train / eval / infer          │
└──────────┬──────────┬──────────┬──────────┬──────────┬──────────────┘
           │          │          │          │          │
           ▼          ▼          ▼          ▼          ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ data_pipeline│ │data_validation│ │   training   │ │  evaluation  │
│  (D3)        │ │    (D4)       │ │   (D6)       │ │    (D7)      │
└──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
       │                │                │                │
       │                │                │                │
       ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         runtime_config (D5)                          │
│          YOLOTrainConfig / YOLOValConfig / YOLOInferConfig           │
│               ConfigMerger / ConfigGenerator                         │
└────────────────────────────────┬────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│                           common (D1~D2)                             │
│     paths / constants / logging_utils / system_utils / result ...    │
└──────────┬───────────────────────────────┬──────────────────────────┘
           │                               │
           ▼                               ▼
┌──────────────────┐              ┌──────────────────┐
│  inference (D8)  │              │  frame_source    │
│  ┌────────────┐  │              │  (自包含模块)     │
│  │visualization│  │              │  ┌────────────┐  │
│  │  (D9)      │  │              │  │  独立可复用 │  │
│  └────────────┘  │              │  └────────────┘  │
└──────────────────┘              └──────────────────┘
```

**依赖层级：**
1. **L0 基础层** — `common/`、`frame_source/`（自包含）、`visualization/`（自包含）
2. **L1 服务层** — `data_pipeline/`、`data_validation/`、`runtime_config/`
3. **L2 编排层** — `training/`、`evaluation/`、`inference/`
4. **L3 入口层** — `cli/`

---

## 12. 设计模式汇总

| 模式 | 应用模块 | 说明 |
|---|---|---|
| **插件注册表 + 装饰器** | data_pipeline, data_validation | 新增格式/检查 = 新建 `.py` 文件，自动发现 |
| **门面模式** | visualization (BeautifyVisualizer), data_pipeline (DatasetPipeline) | 单一入口组合全部子系统组件 |
| **策略模式** | data_pipeline/split, visualization (LabelPosition), inference (OutputSink) | 算法/行为可插拔替换 |
| **建造者模式** | runtime_config (build_*), visualization (DrawStyle.from_image_size) | 分步构建复杂配置 |
| **模板方法** | inference (ThreadedPipeline.run) | 固定流程 + 子类化钩子 |
| **观察者模式** | inference (InferHooks) | 生命周期回调（帧/进度/完成/错误） |
| **不可变数据流** | data_validation (frozen dataclass), training (TrainResult) | 全部领域对象不可变 |
| **生产者消费者** | inference (pipeline.py 四线程) | reader → main → renderer → display |
| **断路器** | inference (renderer 线程) | 连续 10 次失败自动退出 |
| **延迟初始化/导入** | data_pipeline (registry), training (ultralytics) | 避免循环依赖，减少启动开销 |
| **防御式编程** | common (system_utils), data_validation (service) | try/except 保护每个独立操作 |
| **SSoT 纪律** | common (paths.py, constants.py) | 路径和常量无重复定义 |
| **参数对象** | data_pipeline (ConvertOptions, SplitOptions) | 统一函数签名 |
| **临时目录隔离** | data_pipeline (orchestrator) | tempfile 保护原始数据 |
| **反射式元编程** | runtime_config (ConfigGenerator) | 从 Pydantic Field 元数据自动生成 YAML |
| **接缝模式** | inference (OutputSink / Hooks / CancelToken) | 外部自定义不修改核心代码 |

---

> **文档结束** — 本文档整合了 ODPlatform 全部 10 个子系统的架构设计、核心功能、数据结构和使用示例，可作为新成员 onboarding 和日常开发的统一参考手册。
