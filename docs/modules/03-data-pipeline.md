# data_pipeline — 数据准备流水线

## 模块概述

`data_pipeline/` 负责将原始数据集从各种标注格式（Pascal VOC、COCO、YOLO）转换为 YOLO 格式，按指定比例切分为 train/val/test 三个子集，并将文件物化到规范的目录结构中。

**核心设计原则：**
- **插件化注册机制** — 新增格式转换器或切分策略只需新增一个 `.py` 文件
- **临时目录隔离** — 中间产物写入 tempfile，不污染原始数据
- **快速失败** — 在开始处理前检查覆盖率，不满足条件立即报错
- **可复现** — sorted glob + 固定 random_state 保证确定性输出

## 目录结构

```
data_pipeline/
├── __init__.py              # 公开 API 门面（4 个符号）
├── registry.py              # 格式转换器注册表（@register 装饰器）
├── service.py               # 转换调度层（convert_data_to_yolo）
├── orchestrator.py          # 端到端流水线编排器（DatasetPipeline）
│
├── core/                    # 格式转换器实现
│   ├── __init__.py
│   ├── pascal_voc.py        # PASCAL VOC → YOLO
│   ├── coco.py              # COCO → YOLO（委托 ultralytics）
│   └── yolo.py              # YOLO → YOLO（透传）
│
└── split/                   # 数据集切分子系统
    ├── __init__.py
    ├── manifest.py          # 切分清单数据定义（SplitManifest）
    ├── splitter.py          # 切分调度层
    ├── materializer.py      # 文件物化器
    ├── yaml_writer.py       # dataset.yaml 生成器
    ├── strategy_registry.py # 切分策略注册表
    └── strategies/          # 切分策略实现
        ├── __init__.py
        ├── random_split.py     # 纯随机切分（L0）
        └── stratified_split.py # 分层切分（L1）
```

## 核心功能详解

### 1. 格式转换器注册表 (`registry.py`)

基于装饰器的插件注册系统，支持延迟加载和自动发现：

```python
@register("pascal_voc", supported_tasks=(Task.DETECT,))
def convert_voc(input_dir, output_labels_dir, options) -> list[str]:
    ...

# 查询转换器
entry = get_converter("pascal_voc")   # → ConverterEntry(func, supported_tasks)
entry.supports("detect")              # → True

# 列出所有能力
list_capabilities()  # → {"pascal_voc": ("detect",), "coco": ("detect", "segment"), ...}
```

**设计要点：**
- **延迟初始化** — 首次调用 `get_converter()` 时才通过 `pkgutil.iter_modules` 扫描 `core/` 目录
- **自动发现** — 新增 `.py` 文件到 `core/` 即自动注册，无需修改注册表代码
- **失败重试** — `_LAZY_INITIALIZED` 仅在所有导入成功后设置为 True

**转换器统一签名 (`ConvertOptions`)：**

```python
@dataclass
class ConvertOptions:
    task: str = Task.DETECT
    classes: list[str] | None = None
    coco_cls91to80: bool = False
```

---

### 2. 格式转换器实现

#### Pascal VOC 转换器 (`core/pascal_voc.py`)

- 支持任务：`detect`
- 读取 XML 标注 → 提取 `<object>` 元素 → 坐标归一化为 YOLO 格式
- 自动类别发现：`options.classes` 为 None 时从 XML 自动收集
- 坐标裁剪到 `[0.0, 1.0]`
- 单文件解析失败不影响其他文件（跳过并警告）

#### COCO 转换器 (`core/coco.py`)

- 支持任务：`detect`, `segment`
- 委托给 `ultralytics.data.converter.convert_coco`
- 使用临时目录接收 ultralytics 输出 → 展平到目标目录
- 懒导入 ultralytics（仅在函数体内部 import）

#### YOLO 透传转换器 (`core/yolo.py`)

- 支持任务：`detect`, `segment`
- **必须** 显式提供 `options.classes`（YOLO txt 不携带类别名）
- 优先使用 `os.link()`（硬链接，零拷贝），失败回退到 `shutil.copy2()`

---

### 3. 流水线编排器 (`orchestrator.py`)

`DatasetPipeline` 编排完整的数据准备流程：

```python
pipeline = DatasetPipeline(
    dataset_name="PKLot",
    annotation_format="pascal_voc",
    task="detect",
    train_rate=0.8,
    val_rate=0.1,
    classes=None,          # 自动发现
    coco_cls91to80=False,
    random_state=42,
    split_strategy="random",
)

result = pipeline.run()
# → {"counts": {"train": 800, "val": 100, "test": 100}, "yaml": "configs/datasets/PKLot.yaml"}
```

**工作流程：**

```
_check_raw()              # 检查原始数据、计算覆盖率
  ↓ (< COVERAGE_HARD_THRESHOLD? → ValueError)
  ↓ (覆盖率不足软阈值? → 警告)
get_converter(format)      # 获取格式转换器
  ↓
tempfile.TemporaryDirectory  # 创建临时目录
  ↓
convert_data_to_yolo()    # 执行格式转换
  ↓
_pair_images_with_labels() # 图像-标签配对
  ↓
_build_labels_per_image() # 构建 per-image 类别分布（供分层切分使用）
  ↓
split_pairs()             # 调度切分策略
  ↓
materialize()             # 复制文件到输出目录
  ↓
write_dataset_yaml()      # 生成 dataset.yaml
```

---

### 4. 切分子系统

#### 切分策略注册表 (`split/strategy_registry.py`)

与格式转换器注册表同构设计：

```python
@register_strategy("random", requires_labels=False)
def random_split(pairs, options) -> SplitManifest: ...

@register_strategy("stratified", requires_labels=True)
def stratified_split(pairs, options) -> SplitManifest: ...
```

#### 随机切分 (`strategies/random_split.py`)

- 两阶段 sklearn `train_test_split`
- 边界情况处理：样本数 < 3 → 全部训综集；train_rate ≥ 1.0 → 全部训综集
- 通过 `random_state` 保证确定性

#### 分层切分 (`strategies/stratified_split.py`)

- 以**每张图片最频繁的类别**作为分层键
- 无标注图片使用 `"__empty__"` 哨兵键
- 不可分层时明确报错（给出可行建议），绝不静默回退
- 第二阶段（val/test 细分）不可分层时**显式警告并回退随机**（第一阶段保持分层）

#### 清单数据 (`split/manifest.py`)

```python
@dataclass
class SplitManifest:
    train: PairList     # List[Tuple[Path, Path]]
    val: PairList
    test: PairList
    train_rate: float
    val_rate: float
    test_rate: float
    random_state: int
    strategy: str

    def summary(self) -> dict
```

#### 物化器 (`split/materializer.py`)

- 创建 6 个输出目录 → `shutil.copy2()` 复制所有文件
- 输出目录结构：`train/images/`, `train/labels/`, `val/images/`, ...

#### YAML 写入器 (`split/yaml_writer.py`)

生成符合 Ultralytics 规范的 `dataset.yaml`，并附加 ODPlatform 专属元数据：

```yaml
path: D:/ODPlatform
train: data/train/images
val: data/val/images
test: data/test/images
nc: 3
names: {0: car, 1: person, 2: bike}

odp_meta:
  dataset_name: PKLot
  source_format: pascal_voc
  task: detect
  created_at: "2026-06-16 10:30:00"
  split:
    strategy: random
    train_rate: 0.8
    val_rate: 0.1
    test_rate: 0.1
    counts: {train: 800, val: 100, test: 100}
  schema_version: 1
```

---

## 设计模式总结

| 模式 | 应用位置 | 说明 |
|---|---|---|
| 插件注册表 + 装饰器 | `registry.py`, `strategy_registry.py` | 新增格式/策略只需新建文件 |
| 参数对象 | `ConvertOptions`, `SplitOptions` | 所有转换器/策略函数统一签名 |
| 策略模式 | `split/strategies/` | random/stratified 可互换 |
| 门面/调度器 | `service.py`, `splitter.py` | 验证输入 → 委派给注册实现 |
| 临时目录隔离 | `orchestrator.py` + `tempfile` | 中间产物不污染源目录 |
| 延迟导入 | coco.py（ultralytics）、stratified_split.py（sklearn） | 包可导入但不必安装全部依赖 |

## 使用示例

```python
from odp_platform.data_pipeline import DatasetPipeline

pipeline = DatasetPipeline(
    dataset_name="my_dataset",
    annotation_format="coco",
    task="detect",
    train_rate=0.8,
    val_rate=0.1,
    split_strategy="stratified",
)

result = pipeline.run()
print(result["counts"])  # {"train": 8000, "val": 1000, "test": 1000}
print(result["yaml"])    # "configs/datasets/my_dataset.yaml"
```
