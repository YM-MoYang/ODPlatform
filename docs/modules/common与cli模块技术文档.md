# ODPlatform common 与 cli 模块技术文档

> 项目：ODPlatform —— 基于 YOLO 的通用目标检测开发平台
> 模块：`odp_platform.common`（公共基础设施）+ `odp_platform.cli`（命令行入口）
> 作者：ODPlatform Team

---

## 第1章 概述

### 1.1 模块定位

`common` 和 `cli` 是 ODPlatform 平台的**骨架层**，位于整个架构的最底层：

- **`common/`** — 公共基础设施层。为所有业务子系统（数据流水线、质检、运行配置、训练、评估、推理）提供路径解析、日志系统、环境快照、字符串工具、性能计时、模型路径查找等通用能力。
- **`cli/`** — 命令行入口层。将各业务子系统暴露为终端命令（`odp-init`、`odp-reset`、`odp-transform`、`odp-validate`、`odp-train`、`odp-eval`、`odp-infer`），是用户与平台交互的第一触点。

两个模块共同构成平台的"输入/输出神经"——`common` 负责"怎么跑"，`cli` 负责"跑什么"。

### 1.2 设计哲学

| 原则 | 说明 |
|------|------|
| **SSoT（单一数据源）** | `paths.py` 是所有路径的唯一出处，任何模块不得硬编码路径 |
| **冒泡日志** | `logging_utils` 只在根 logger 上挂 handler，业务模块通过 `getLogger(__name__)` 冒泡输出 |
| **防御式探测** | `system_utils` 的每个环境探测都容错，三方库缺失统一降级为 `N/A` 或 `未安装` |
| **职责分离** | CLI 层只做参数解析 + 日志装配 + 调 service，不做业务逻辑 |
| **幂等安全** | `get_logger()` 重复调用幂等，`reset_project` 默认 dry-run + 双重确认 |

### 1.3 模块关系图

```
┌──────────────────────────────────────────────────────────────┐
│                        cli/ 命令行层                         │
│  init_project  reset_project  transform_data  validate_data │
│  train_model   eval_model     infer_model                    │
└────────────┬─────────────────────────────────────────────────┘
             │ 调用
┌────────────▼─────────────────────────────────────────────────┐
│                     common/ 基础设施层                        │
│  paths.py         (路径 SSoT)      logging_utils.py (日志)   │
│  constants.py     (共享词汇)       system_utils.py  (快照)    │
│  string_utils.py  (CJK 对齐)       performance_utils (计时)  │
│  model_path.py    (模型查找)       result.py        (指标)    │
│  restart.py       (重置备选)       config_log.py    (配置)   │
│  log_rename.py    (日志改名)                                   │
└──────────────────────────────────────────────────────────────┘
```

---

## 第2章 common 模块详细设计

### 2.1 paths.py —— 路径单一数据源

#### 2.1.1 核心目标

`paths.py` 是整个平台路径体系的**唯一权威来源**。它解决四个问题：
1. **工作区定位**：用 marker file（`.odp-workspace`）从任意位置向上查找项目根目录
2. **路径分层**：区分"共享资产"（`data/`、`models/`、`runs/`）和"端私有资产"（`configs/`、`logging/`、`tests/`）
3. **初始化清单**：`get_dirs_to_initialize()` 返回所有需要确保存在的目录
4. **清理白名单**：`get_dirs_to_reset()` + `PROTECTED_DIRS` + `is_protected()` 构成安全删除的双重防护

#### 2.1.2 工作区定位算法

```python
def _find_workspace_root(start: Path, markers: tuple[str, ...]) -> Path:
    # 从 start 开始沿父目录向上查找，返回包含任一 marker 文件的目录
    # 备选方案：环境变量 ODP_WORKSPACE_ROOT
```

**查找优先级**：`ODP_WORKSPACE_ROOT` 环境变量 → `Path.cwd()` 向上查找 → `Path(__file__)` 向上查找。三层兜底确保在任意工作目录下都能正确定位。

#### 2.1.3 目录分层体系

| 区域 | 示例路径 | 属性 |
|------|---------|------|
| **共享资产** | `data/`、`models/`、`runs/` | 所有端（desktop/web）均可访问 |
| **端私有** | `configs/`、`logging/`、`tests/` | 仅 platform 端使用 |
| **工程基础设施** | `scripts/`、`docs/`、`.odp-meta/` | 共享，非运行时产物 |
| **审计目录** | `Reset/` | `odp-reset` 的删除清单/报告写在这里 |

#### 2.1.4 安全删除保护

`PROTECTED_DIRS` 包含 17 个绝对保护目录（`apps/`、`src/`、`docs/`、`.git/`、`raw_data/`、`pretrained/` 等）。`is_protected()` 检查逻辑：

1. **精确匹配**：`path == 保护目录` → 拦截
2. **祖先保护**：`保护目录是 path 的子目录` → 删除 path 会牵连保护目录 → 拦截

这确保了 `odp-reset` 永远不会误删源代码、文档或原始数据。

---

### 2.2 constants.py —— 共享词汇表

#### 2.2.1 设计选择

使用**类级字符串常量**而非 Python `Enum`。原因：注册表装饰器（`@register("yolo")`）直接吃字符串，用 Enum 反而增加转换负担。

```python
class AnnotationFormat:
    YOLO = "yolo"
    COCO = "coco"
    PASCAL_VOC = "pascal_voc"

class Task:
    DETECT = "detect"
    SEGMENT = "segment"

class SplitStrategy:
    RANDOM     = "random"
    STRATIFIED = "stratified"
```

#### 2.2.2 覆盖率阈值

| 常量 | 值 | 用途 |
|------|-----|------|
| `COVERAGE_HARD_THRESHOLD` | 0.5 | 图像-标注覆盖率低于此值直接 fail-fast |
| `COVERAGE_SOFT_THRESHOLD` | 0.9 | 低于此值仅警告 |
| `PAIR_MISSING_WARN_RATIO` | 0.15 | 缺失配对超过此比例告警 |
| `PAIR_MISSING_ERROR_RATIO` | 0.5 | 缺失配对超过此比例报错 |
| `DEFAULT_RANDOM_STATE` | 42 | 全局随机种子 |

---

### 2.3 logging_utils.py —— 日志系统

#### 2.3.1 Logger 树设计

```
odp_platform                     ← 根 logger（handler 挂这里）
├── odp_platform.common          ← 业务模块 getLogger(__name__)
├── odp_platform.cli
├── odp_platform.data_pipeline
├── odp_platform.data_validation
├── odp_platform.runtime_config
├── odp_platform.training
└── ...
```

**核心纪律**：
- **CLI 入口**调用一次 `get_logger()` 装配 handler
- **业务模块**顶部一行 `logger = logging.getLogger(__name__)`，不配 handler
- 日志通过 Python 的 logger 冒泡机制自动到达根 logger，被 handler 处理

#### 2.3.2 双通道输出

| 通道 | 格式 | 特点 |
|------|------|------|
| **文件** | 完整格式（含 logger 名、文件名、行号、函数名） | 用于事后排查 |
| **控制台** | 彩色紧凑格式（colorlog） | 用于实时观察 |

#### 2.3.3 日志文件名策略

```
<prefix>_<timestamp>[_<model>].log

示例：
  init-project_20260609-143025-123.log
  train-model_20260612-091530-456_yolo11n.log
  infer_20260615-162045-789.log
```

- `timestamp`：精确到微秒前 3 位（`%Y%m%d-%H%M%S-%f`）
- `model_name`：可选，含特殊字符自动替换为下划线
- `temp_log=True`：前缀改为 `temp`，标识临时日志

#### 2.3.4 幂等保护

```python
if logger.handlers:
    return logger  # 已配置过，直接返回
```

同一进程内重复调用 `get_logger()` 不会重复挂 handler（否则同一条日志被打印 N 遍）。

---

### 2.4 system_utils.py —— 环境快照

#### 2.4.1 核心目标

采集完整运行环境信息，用于**训练复现**与**线上排障**。在"仅安装了 Python"的最小环境中也能安全运行。

#### 2.4.2 采集区块

| 区块 | 采集内容 | 采集方式 |
|------|---------|---------|
| 快照信息 | 用户、主机名、时间、Git commit | stdlib |
| Python 解释器 | 版本、实现、路径、虚拟环境 | stdlib |
| 操作系统 | 系统、版本、架构 | stdlib |
| CPU | 型号、逻辑/物理核心数 | stdlib + 注册表(Windows) + psutil |
| 内存 | 总/可用/已用/使用率 | psutil 优先，Linux 兜底 `/proc/meminfo` |
| 磁盘 | 工作目录分区容量 | stdlib `shutil.disk_usage` |
| GPU (硬件) | 型号、显存、驱动版本 | nvidia-smi |
| PyTorch | 版本、CUDA 可用性、可见 GPU | torch（若已安装） |
| Ultralytics | 版本 | importlib.metadata |
| 核心依赖库 | numpy/opencv/Pillow/PyYAML 等 17 项 | importlib.metadata + 导入兜底 |

#### 2.4.3 防御式设计

```python
def _safe_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None  # 绝不抛出
```

每一个探测函数内部都容错：
- 外部命令不存在（如 `nvidia-smi`）→ 返回 `N/A`
- 三方库未安装 → 返回 `未安装`
- 文件读取失败（如 `/proc/cpuinfo`）→ 降级为架构名
- 任何异常都吞掉并返回占位值，保证字段恒在、可序列化

#### 2.4.4 输出 API

| 函数 | 输出 | 用途 |
|------|------|------|
| `collect_system_info()` | `dict` | 原始数据，可 JSON 序列化 |
| `format_system_info()` | `str`（两列表格） | 终端/日志展示 |
| `log_system_info()` | 逐行写入 logger | CLI 入口启动时调用 |
| `system_info_to_json()` | JSON 字符串 | 写入 run 元数据文件用于复现 |

---

### 2.5 string_utils.py —— CJK 感知的字符串工具

#### 2.5.1 核心问题

中文、日文、韩文字符在终端中占 2 个字符宽度（全角）。标准 `str.ljust()` 按字符数填充会导致表格错位。

#### 2.5.2 宽字符判断

```python
def _is_wide_char(char: str) -> bool:
    # 覆盖：CJK 统一表意文字、CJK 扩展 A、平假名、片假名、
    #       韩文音节、CJK 标点、全角 ASCII
```

#### 2.5.3 表格格式化 API

| 函数 | 用途 |
|------|------|
| `get_display_width(text)` | 计算字符串实际显示宽度（`你好` → 4） |
| `pad_to_width(text, width, align)` | 按显示宽度填充（支持 left/right/center） |
| `format_table_row(columns, widths, aligns)` | 格式化表格一行 |
| `format_table_separator(widths)` | 生成与列宽匹配的分隔线 |

---

### 2.6 performance_utils.py —— 性能计时

#### 2.6.1 `@time_it` 装饰器工厂

```python
@time_it(logger_instance=log, name="数据转换", iterations=100)
def convert_dataset():
    ...
# 输出: [数据转换] 执行 100 次 | 总耗时 2.345 s | 平均 23.450 ms/次
```

**功能特性**：
- 支持多次迭代并报告平均耗时
- 自动选择时间单位（ns → μs → ms → s → min → h）
- 可接入 logger 或降级为 print
- 基于 `time.perf_counter()`（最高精度计时器）

#### 2.6.2 自动单位格式化

| 时长范围 | 单位 | 示例 |
|---------|------|------|
| < 1μs | ns | `345.000 ns` |
| < 1ms | μs | `45.670 μs` |
| < 1s | ms | `234.500 ms` |
| < 1min | s | `45.234 s` |
| < 1h | min + s | `2 min 30.500 s` |
| ≥ 1h | h + min + s | `1 h 15 min 30.500 s` |

---

### 2.7 model_path.py —— 模型路径解析

#### 2.7.1 查找优先级

```
绝对路径 → 当前目录 → search_dirs 根目录 → search_dirs 递归子目录 → 交给 ultralytics 自动下载
```

#### 2.7.2 核心 API

| 函数 | 用途 |
|------|------|
| `resolve_model_path(model, search_dirs)` | 按优先级解析模型文件路径 |
| `discover_best_model(search_dirs, fallback)` | 自动发现本地最佳模型（按尺寸 + 版本号排序） |

#### 2.7.3 自动模型发现

当 YAML 配置中 `model: null` 时，`discover_best_model()` 扫描 `models/pretrained/` 目录：

- 匹配模式 `yolo<版本号><尺寸>.pt`（如 `yolo11n.pt`、`yolo8x.pt`）
- 按尺寸优先级排序：**l/x > m > s > n**
- 同尺寸按版本号降序
- 返回最佳候选，避免不必要的下载

---

### 2.8 result.py —— 训练/评估指标

#### 2.8.1 数据与日志分离

```python
@dataclass(frozen=True)
class TrainMetrics:     # 数据（不可变，给 audit/DB/log 共用）
    task: str
    save_dir: Path
    speed_ms: dict[str, float]    # 预处理/推理/损失/后处理/总计
    overall: dict[str, float]     # Precision/Recall/mAP/Fitness
    class_map_50_95: dict         # 类别级 mAP

def log_train_metrics(metrics):   # 日志（纯函数，消费数据，不持有数据）
```

#### 2.8.2 设计要点

- `frozen=True`：不可变，给 audit_log 安全使用
- `speed_ms` / `overall` 用 dict 而非固定字段——ultralytics 结果内容随版本变化，字典更兼容
- NaN 安全：`_safe_float()` 将 None/numpy scalar/非法字符串统一转 float，失败给 NaN
- 按任务类型（detect/segment）动态选择要展示的指标字段

---

### 2.9 restart.py —— 白名单式工作区重置

#### 2.9.1 与 reset_project.py 的关系

`restart.py` 是 `odp-reset` 的**备选实现**（入口为 `odp-restart`），采用更激进的白名单策略：

| 对比 | restart.py | reset_project.py |
|------|-----------|-----------------|
| 策略 | 白名单（只保留明确列出的） | 黑名单（只删除 `get_dirs_to_reset` 中的） |
| 审计 | JSON manifest + 详细日志 | JSON manifest + 详细日志 |
| 恢复 | 支持 `--resume-from-manifest` | 不支持 |

#### 2.9.2 审计清单设计

每次运行生成 `Reset/Reset_manifest_<timestamp>.json`，记录：

- **执行上下文**：用户、PID、Git commit、命令行参数
- **白名单**：所有保留的路径
- **删除目标**：每个目标的路径、是否存在、类型、删除前文件数
- **执行结果**：已删除条目、跳过条目、失败条目、中断位置

生命周期状态：`planned` → `completed` / `completed_with_failures` / `interrupted` / `blocked` / `dry_run`

---

### 2.10 config_log.py —— 配置参数日志

提供两个互补的配置可视化函数：

| 函数 | 展示内容 | 适用场景 |
|------|---------|---------|
| `log_effective_config()` | 每个字段当前生效值 + 来源 | 训练前确认"实际跑了什么参数" |
| `log_override_chains()` | 每个字段的完整来源链 | 排查"这个值为什么是这个值" |

来源链顺序为 **oldest→newest**（DEFAULT → YAML → CLI），与用户阅读习惯一致。

---

### 2.11 log_rename.py —— 日志文件重命名

#### 2.11.1 解决的问题

ultralytics 训练完才知道 `save_dir` 的实际名字（`train` / `train2` / `train3`……），而日志在训练**开始之前**就要建立。本模块在训练结束后将日志文件重命名为与 `save_dir` 对齐的名字。

#### 2.11.2 操作流程

1. 在 `odp_platform` 根 logger 上查找 FileHandler
2. 从原文件名提取时间戳
3. 构造新文件名：`<save_dir.name>_<timestamp>_<model_stem>.log`
4. 关闭旧 handler → 物理 rename → 创建新 handler 指向新文件
5. 失败时自动回滚（重新挂回旧文件），确保后续日志不丢失

---

## 第3章 cli 模块详细设计

### 3.1 通用设计模式

所有 CLI 入口遵循统一模式：

```
1. 解析 argparse（构建参数解析器）
2. 装配日志 handler（调用 get_logger()，整个进程唯一一次）
3. 提取 CLI 参数字典（过滤出配置字段，移除 CLI 行为开关）
4. 调用业务 Service（训练/评估/推理/质检…）
5. 翻译退出码（0=成功, 1=失败, 2=质检未通过, 130=用户中断）
```

CLI 层**不做**的事：不合并配置、不校验数据集、不直接操作 ultralytics——这些都是各业务 Service 的职责。

---

### 3.2 init_project.py —— 项目初始化（`odp-init`）

#### 3.2.1 功能

创建 ODPlatform 项目所需的完整目录结构。

#### 3.2.2 执行流程

```
装配日志 → 采集环境快照 → 遍历 get_dirs_to_initialize() → 创建缺失目录 → 检查原始数据集状态 → 输出汇总表
```

#### 3.2.3 输出示例

```
目录                                 状态
--------------------------------------------------------------------
data/                                新建
models/pretrained/                   已存在
data/raw/                            就绪，包含 2 个数据集
    * PKLot
    * plantdoc
下一步: 把数据集放到 data/raw/ 下，然后运行数据转换脚本
```

#### 3.2.4 设计要点

- 目录清单来自 `paths.get_dirs_to_initialize()`——paths.py 是唯一数据源
- 创建失败立即 `SystemExit(1)`，不继续（fail-fast）
- 自动检查 `data/raw/` 是否有数据集，给出友好提示

---

### 3.3 reset_project.py —— 项目重置（`odp-reset`）

#### 3.3.1 功能

安全地撤销 `odp-init` 创建的运行时产物，将工作区恢复到干净状态。

#### 3.3.2 安全机制（四层防护）

| 层级 | 机制 | 说明 |
|------|------|------|
| 1 | 默认 dry-run | 不加 `--yes` 不执行真实删除 |
| 2 | 显式确认 | 必须精确输入大写 `RESET`（`--force` 跳过） |
| 3 | 目录白名单 | `get_dirs_to_reset()` 限定可删除范围 |
| 4 | 绝对保护 | `is_protected()` 双重检查，`PROTECTED_DIRS` 永不可删 |

#### 3.3.3 使用示例

```bash
odp-reset                   # 默认 dry-run（推荐先跑这个）
odp-reset --yes             # 真删除，带交互式确认
odp-reset --yes --force     # CI/脚本调用，跳过交互
odp-reset --dry-run         # 显式 dry-run
```

#### 3.3.4 审计清单

每次运行都会在 `Reset/` 目录生成审计清单（JSON），记录：
- 执行用户、PID、Git commit、命令行参数
- 所有受保护目录清单
- 每个可删除目录的文件数和大小
- 已删除/跳过/失败的详细列表

---

### 3.4 transform_data.py —— 数据转换（`odp-transform`）

#### 3.4.1 功能

将原始数据集（支持 Pascal VOC、COCO、YOLO 格式）转换为 YOLO 训练格式，完成 train/val/test 划分，并生成 `dataset.yaml` 配置文件。

#### 3.4.2 参数一览

| 参数 | 必填 | 说明 |
|------|------|------|
| `--dataset` | ✓ | 数据集名（`data/raw/` 下子目录名） |
| `--format` | ✓ | 原始标注格式（`yolo` / `coco` / `pascal_voc`） |
| `--task` | | 任务类型（默认 `detect`） |
| `--train-rate` | | 训练集比例（默认 0.8） |
| `--val-rate` | | 验证集比例（默认 0.1） |
| `--split-strategy` | | 划分策略（`random` / `stratified`） |
| `--classes` | | 类别名列表（YOLO 格式需要） |
| `--no-post-validate` | | 跳过转换后的自动质检 |
| `--no-cleanup-on-fail` | | 质检失败时不自动清理产物 |

#### 3.4.3 Fail-Fast + 自动回滚

转换完成后**自动触发**数据质检（可跳过）。若质检未通过（`exit_code == 2`），自动清理本次划分的所有产物（train/val/test 目录下的文件 + dataset.yaml），避免脏数据污染后续训练流程。

---

### 3.5 validate_data.py —— 数据质检（`odp-validate`）

#### 3.5.1 功能

对已划分的数据集进行**只读质检**，输出分级报告与语义化退出码。

#### 3.5.2 参数一览

| 参数 | 必填 | 说明 |
|------|------|------|
| `--dataset` | 二选一 | 数据集名 |
| `--yaml` | 二选一 | 直接指定 data.yaml 路径 |
| `--task` | | 任务类型（默认 `detect`） |
| `--json` | | 将报告落盘为 JSON 文件 |
| `--quiet` | | 静默模式，仅返回退出码 |

#### 3.5.3 退出码语义

| 退出码 | 含义 |
|--------|------|
| 0 | 全部通过 |
| 1 | 存在 WARNING（可继续训练） |
| 2 | 存在 ERROR（应阻止训练） |

---

### 3.6 train_model.py —— 模型训练（`odp-train`）

#### 3.6.1 功能

加载 YOLO 模型，合并 YAML 配置 + CLI 参数，执行训练流程。

#### 3.6.2 参数一览

| 参数 | 说明 |
|------|------|
| `--config / --yaml` | 训练配置文件（默认 `train.yaml`） |
| `--model` | 模型路径/文件名 |
| `--data` | 数据集 yaml 或数据集名 |
| `--task` | 任务类型（`detect` / `segment`） |
| `--epochs` | 训练轮数 |
| `--batch` | 批次大小（支持 int / -1 / 比例） |
| `--imgsz` | 输入图像尺寸 |
| `--device` | 训练设备（`0` / `cpu` / `0,1`） |
| `--lr0` | 初始学习率 |
| `--optimizer` | 优化器 |
| `--workers` | DataLoader 线程数 |
| `--seed` | 随机种子 |
| `--experiment-name` | 实验名（目录组织） |
| `--no-pre-validate` | 跳过训练前数据集校验（不推荐） |
| `--academic-plots` | 启用统一学术绘图风格 |
| `--log-level` | 日志级别 |

#### 3.6.3 CLI 与 Service 协作

```
CLI (train_model.py)                     Service (training/service.py)
─────────────────────                    ─────────────────────────────
解析 argparse                            ↓
提取 CLI 参数字典 ─────────────────→ train(yaml_path, cli_args, ...)
                                        ├── 合并配置（YAML + CLI + Default）
                                        ├── 数据集前置校验（调用 data_validation）
                                        ├── 执行 ultralytics 训练
                                        ├── 日志文件改名（调用 log_rename）
                                        └── 返回 TrainResult
接收 TrainResult ←──────────────────
翻译退出码
```

---

### 3.7 eval_model.py —— 模型评估（`odp-eval`）

#### 3.7.1 功能

加载训练好的权重，在验证集/测试集上计算目标检测指标（mAP、Precision、Recall、F1-Score）。

#### 3.7.2 参数一览

| 参数 | 说明 |
|------|------|
| `--weights` | 权重文件路径或归档文件名 |
| `--data` | 数据集 yaml 或数据集名 |
| `--config / --yaml` | val 配置文件（默认 `val.yaml`） |
| `--split` | 数据集划分（`val` / `test` / `train`） |
| `--task` | 任务类型 |
| `--batch` | 批次大小 |
| `--imgsz` | 输入图像尺寸 |
| `--device` | 推理设备 |
| `--conf` | 置信度阈值 |
| `--iou` | NMS IoU 阈值 |
| `--no-pre-validate` | 跳过评估前数据集校验 |
| `--json` | 将评估指标落盘为 JSON |
| `--quiet` | 静默模式 |
| `--log-level` | 日志级别 |

#### 3.7.3 权重查找优先级

```
绝对路径 → 当前目录 → CHECKPOINTS_DIR（递归查找训练归档权重）
```

---

### 3.8 infer_model.py —— 模型推理（`odp-infer`）

#### 3.8.1 功能

加载训练好的模型，对多种输入源执行目标检测推理，支持可视化输出。

#### 3.8.2 输入源类型

| 类型 | 示例 |
|------|------|
| 摄像头 | `--source 0`（默认摄像头） |
| 视频文件 | `--source parking.mp4` |
| 图片文件 | `--source test.jpg` |
| 图片目录 | `--source ./images/` |
| RTSP 流 | `--source rtsp://...` |

#### 3.8.3 参数一览

| 分类 | 参数 | 说明 |
|------|------|------|
| 输入输出 | `--source`, `--model`, `--yaml`, `--name` | 核心 IO 配置 |
| 推理参数 | `--conf`, `--iou`, `--imgsz`, `--max-det`, `--classes` | 检测行为控制 |
| 性能 | `--device`, `--batch`, `--half`, `--vid-stride` | 硬件/速度调优 |
| 显示 | `--show`, `--save`, `--no-viz`, `--no-hud` | 可视化控制 |
| 流控 | `--stream-buffer`, `--warmup`, `--camera-motion` | 实时流优化 |

#### 3.8.4 摄像头运动模式

当未通过 CLI 指定 `--camera-motion` 时，交互式询问用户：

```
摄像头是移动的还是固定的？
  [f] fixed  - 固定摄像头（默认，直接回车）
  [m] moving - 移动摄像头（如无人机/车载，忽略视角移动导致的车位进出）
请选择 [f/m]:
```

非交互环境（管道/CI）默认使用 `fixed` 模式。

---

## 第4章 设计亮点总结

### 4.1 Marker File 工作区定位

```python
# 无需 cd 到项目根目录，任意位置都能跑
cd /tmp
odp-train --yaml my_train.yaml  # 自动找到项目根
```

`_find_workspace_root()` 从当前文件位置沿父目录向上查找 `.odp-workspace`，三层兜底（环境变量 → CWD → `__file__`）确保鲁棒性。这个模式避免了"必须从项目根目录运行"的限制。

### 4.2 Logger 树冒泡机制

整个平台只在一个地方（CLI 入口）装 handler，业务代码零配置即可输出日志。`getLogger(__name__)` 的日志通过 Python logger 树自动冒泡到根 logger `odp_platform`。这种做法：
- 消除了"每个模块都要配日志"的重复代码
- 确保了日志格式的一致性
- 支持日志隔离（传入不同的 `logger_name` 创建子树）

### 4.3 防御式环境探测

`system_utils.py` 的每个探测函数都内置容错——在"仅安装了 Python"的最小环境中，GPU/CUDA/PyTorch/Ultralytics 等全部返回占位值，不会崩溃。这使得环境快照功能在任何条件下都可用，特别适合 CI 环境和首次安装场景。

### 4.4 Fail-Fast + 自动回滚

`odp-transform` 在数据转换后自动触发质检，质检失败自动清理产物。这种设计将问题发现提前到数据准备阶段，避免了"训练到一半发现数据有问题"的浪费——这体现了工业级流水线的 Fail-Fast 哲学。

### 4.5 多层安全防护

`odp-reset` 的四层防护（默认 dry-run → 显式输入确认 → 目录范围限定 → 绝对保护白名单）确保危险操作有充分的人机确认和代码约束。每次操作都生成完整审计清单，事后可追溯。

### 4.6 CLI 与 Service 的清晰边界

所有 CLI 文件都严格遵守"只做参数解析 + 日志装配 + 调 Service"的原则，业务逻辑完全放在对应的 Service 层。这使得：
- CLI 可以独立测试参数解析
- Service 可以被其他入口（如 Web API）复用
- 配置合并逻辑集中在 `runtime_config` 模块，而非散落在各 CLI 中

---

## 附录：命令速查表

| 命令 | 模块 | 用途 |
|------|------|------|
| `odp-init` | `cli/init_project.py` | 创建项目目录结构 |
| `odp-reset` | `cli/reset_project.py` | 清理运行时产物，恢复干净状态 |
| `odp-transform` | `cli/transform_data.py` | 原始数据集 → YOLO 格式 + 划分 |
| `odp-validate` | `cli/validate_data.py` | 数据集只读质检，输出分级报告 |
| `odp-train` | `cli/train_model.py` | YOLO 模型训练 |
| `odp-eval` | `cli/eval_model.py` | 模型评估（mAP/Precision/Recall） |
| `odp-infer` | `cli/infer_model.py` | 模型推理（图片/视频/摄像头/RTSP） |
