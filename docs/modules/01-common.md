# common — 公共基础设施

## 模块概述

`common/` 是 ODPlatform 的共享基础层，为所有业务子系统提供路径解析、日志配置、环境探测、字符串格式化、性能计时、结果数据结构和项目重置等通用能力。

**核心设计原则：**
- **防御式编程** — 所有模块对缺失依赖、缺失文件、异常输入都优雅降级，绝不崩溃
- **零外部依赖优先** — 多数模块仅使用 Python 标准库
- **SSoT（单一数据源）** — `paths.py` 是全部目录路径的唯一来源

## 目录结构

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

## 核心功能详解

### 1. paths.py — 路径解析（SSoT）

使用**标记文件模式**定位项目根目录：从当前文件向上查找 `.odp-workspace` 标记文件，或读取 `ODP_WORKSPACE_ROOT` 环境变量。

**主要常量：**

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

**主要函数：**

```python
# 获取数据集原始目录
raw_dataset_root(dataset_name: str) -> Path

# 获取数据集 YAML 文件路径
dataset_yaml_path(dataset_name: str) -> Path

# 获取运行时配置路径
runtime_config_path(runtime_name: str) -> Path

# 初始化时需要创建的目录列表
get_dirs_to_initialize() -> list[Path]

# 重置时可安全清理的目录列表（仅生成产物）
get_dirs_to_reset() -> list[Path]

# 判断路径是否受保护（永不删除）
is_protected(path: Path) -> bool
```

**设计要点：**
- `is_protected()` 双重保护：`.git`、`src`、`apps` 等代码目录永远不可删除
- `get_dirs_to_reset()` 白名单模式：只返回可安全重置的目录

---

### 2. constants.py — 全局常量

定义项目共享词汇表，使用**类级别字符串常量**而非 Python `Enum`，因为注册系统直接消费字符串。

```python
# 标注格式
AnnotationFormat.YOLO        # "yolo"
AnnotationFormat.COCO        # "coco"
AnnotationFormat.PASCAL_VOC  # "pascal_voc"

# 任务类型
Task.DETECT   # "detect"
Task.SEGMENT  # "segment"

# 切分策略
SplitStrategy.RANDOM       # "random"
SplitStrategy.STRATIFIED   # "stratified"

# 覆盖率阈值
COVERAGE_HARD_THRESHOLD = 0.5   # 低于此值直接报错
COVERAGE_SOFT_THRESHOLD = 0.9   # 低于此值警告
PAIR_MISSING_ERROR_RATIO = 0.5  # 缺失比例 ≥50% 报错
PAIR_MISSING_WARN_RATIO = 0.15  # 缺失比例 ≥15% 警告

# 默认值
DEFAULT_RANDOM_STATE = 42
DEFAULT_SPLIT_STRATEGY = SplitStrategy.RANDOM
```

---

### 3. logging_utils.py — 日志配置

配置 `"odp_platform"` 命名根日志器，挂载两个 Handler：

- **FileHandler** — 详细格式（含 logger 名和源文件位置），写入日志文件
- **StreamHandler** — 使用 `colorlog.ColoredFormatter` 输出彩色控制台日志

```python
get_logger(
    base_path: Path,        # 日志文件输出目录
    log_type: str = "general",    # 日志类型前缀
    model_name: str | None = None,  # 模型名称（可选）
    log_level: int = logging.INFO,
    temp_log: bool = False,  # True 时前缀标记为 "temp"
) -> logging.Logger
```

**设计要点：**
- **幂等性** — 重复调用不会重复添加 Handler
- `propagate = False` — 阻止日志冒泡到 Python 根日志器，避免第三方库日志干扰
- 日志文件名格式：`{prefix}_{timestamp}_{model}.log`（时间戳精度 21 字符）

---

### 4. log_rename.py — 日志文件重命名

Ultralytics 在训练开始后才确定 `save_dir` 名称（如 `train`, `train2`），但日志必须在训练前开始写入。

```python
rename_log_to_save_dir(save_dir: Path, model_stem: str) -> Path | None
```

**流程：** 关闭旧 FileHandler → 物理重命名日志文件 → 创建新 FileHandler 指向新路径 → 永不抛异常（失败仅警告）

---

### 5. model_path.py — 模型文件查找

```python
# 自动发现最佳预训练模型（按尺寸排序：n < s < m < l/x）
discover_best_model(
    *, search_dirs: Sequence[Path] | None = None,
    fallback: str = "yolo11n.pt"
) -> str

# 4 分支路径解析：绝对路径 → CWD → 预训练目录 → 原始字符串（回退）
resolve_model_path(model: str | Path, *, search_dirs=...) -> Path
```

---

### 6. result.py — 训练结果数据结构

`TrainMetrics` 是不可变 (frozen) 数据类，承载训练指标：

```python
@dataclass(frozen=True)
class TrainMetrics:
    task: str
    save_dir: Path
    timestamp: str
    speed_ms: dict[str, float]
    overall: dict[str, float]
    class_map_50_95: dict[str, float]

    @classmethod
    def from_yolo_results(cls, results, model_trainer=None) -> TrainMetrics

    def to_dict(self) -> dict  # JSON 兼容（NaN → None）
```

`log_train_metrics()` 函数以结构化方式美化打印训练指标。

---

### 7. config_log.py — 配置日志

打印最终生效的配置值及其来源链路：

```python
# 每行一个字段：field: value  (来源: source)
log_effective_config(config, merger, *, logger=None)

# 每个字段的完整覆盖链（oldest → newest）
log_override_chains(config, merger, *, logger=None)
```

---

### 8. performance_utils.py — 性能计时

```python
@time_it(logger_instance=None, name=None, iterations=1)
def my_function():
    ...

# 自动单位选择：ns → μs → ms → s → min+s → h+min+s
```

**设计要点：** 使用 `time.perf_counter()`（最高精度时钟），保留函数签名（`functools.wraps`）

---

### 9. string_utils.py — CJK 字符串格式化

```python
get_display_width(text: str) -> int        # 中文字符宽度=2，ASCII=1
pad_to_width(text, width, align='left')    # 按显示宽度填充
format_table_row(columns, widths, aligns)  # 单行表格
format_table_separator(widths, char='-')   # 分隔线
```

**设计要点：** 纯标准库实现，通过 Unicode 范围启发式判断 CJK 字符（中日韩统一表意文字、平假名、片假名、韩文），不依赖 `wcwidth`

---

### 10. system_utils.py — 环境信息采集

采集 10 个维度的环境快照：

```python
collect_system_info() -> dict[str, dict[str, Any]]
format_system_info(snapshot=None, title="...") -> str
log_system_info(logger_instance=None, snapshot=None) -> dict
system_info_to_json(snapshot=None, indent=2) -> str
```

**采集维度：** 快照元数据 → Python 解释器 → OS → CPU → 内存 → 磁盘 → GPU（nvidia-smi）→ PyTorch/CUDA → Ultralytics → 18 个核心依赖包

**设计要点：** 每个采集器都有 try/except 保护，缺失依赖 → `"N/A"`

---

### 11. restart.py — 工作区重置

安全删除所有生成产物，保留代码和原始数据：

```python
reset_workspace(plan: ResetPlan) -> None
```

**安全机制：**
- 白名单模式：只删除不在白名单中的路径
- 双重确认：`--confirm-reset` + `--confirm-token=RESET_ODPLATFORM`
- 清单审计：每次调用生成 JSON 清单记录删除详情
- 支持 `--dry-run` 预览和 `--resume-from-manifest` 断点续删
- Ctrl+C 安全中断

---

## 依赖关系图

```
string_utils.py          (纯标准库)
    ^
    |
constants.py             (纯标准库)
    ^         ^
    |         |
paths.py                 (纯标准库)
    ^         |
    |         |
    +----+----+
    |    |
model_path.py  ------> paths.PRETRAINED_MODELS_DIR
result.py      ------> constants.Task, string_utils.pad_to_width
config_log.py  ------> string_utils.pad_to_width
system_utils.py ------> string_utils.*
logging_utils.py  (标准库 + colorlog)
log_rename.py      (纯标准库，复制 ROOT_LOGGER_NAME 避免循环依赖)
performance_utils.py (纯标准库)
restart.py        ------> logging_utils.get_logger, paths.*
```

## 使用示例

```python
# 路径解析
from odp_platform.common.paths import ROOT_DIR, dataset_yaml_path

# 日志配置
from odp_platform.common.logging_utils import get_logger
logger = get_logger(LOGGING_DIR, log_type="my_tool")

# 性能计时
from odp_platform.common.performance_utils import time_it

@time_it(name="数据处理")
def process():
    ...

# 环境探测
from odp_platform.common.system_utils import log_system_info
log_system_info(logger)
```
