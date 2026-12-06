# data_validation — 数据质检

## 模块概述

`data_validation/` 对准备好的 YOLO 格式数据集进行**只读质检**，检查结构和内容问题，生成结构化的质检报告，并返回语义化退出码。

**核心设计原则：**
- **只读操作** — 质检不修改任何文件
- **插件化检查项** — 新增检查只需新建一个 `.py` 文件
- **不可变数据流** — 全部领域对象为 frozen dataclass
- **防御式执行** — 单个检查失败不中断其他检查
- **多格式报告** — 支持 logger 输出、JSON、字典三种渲染格式

## 目录结构

```
data_validation/
└── checks/
    ├── __init__.py              # 公开 API 门面
    ├── contracts.py             # 领域模型（CheckResult, ValidationReport, DatasetSnapshot）
    ├── registry.py              # 检查项注册表（@register_check 装饰器）
    ├── service.py               # 质检编排层（validate_dataset）
    ├── snapshot.py              # 文件系统扫描器（build_snapshot）
    ├── exit_codes.py            # 严重度 → 退出码映射
    ├── renderer.py              # 报告渲染器（logger/JSON/dict）
    │
    ├── yaml_schema.py           # [10] YAML 结构检查
    ├── pair_existence.py        # [20] 图像-标签配对检查
    ├── unannotated_images.py    # [25] 无标注图像检查
    ├── label_format.py          # [30] 标签格式检查
    ├── degenerate_boxes.py      # [35] 退化边界框检查
    ├── split_uniqueness.py      # [40] 跨切分重复检查
    └── label_reasonableness.py  # [45] 标签分布合理性检查
```

## 核心领域模型 (`contracts.py`)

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
    details: dict                 # 详细数据（任意嵌套结构）
    passed: bool                  # severity != ERROR

@dataclass(frozen=True)
class DatasetSnapshot:
    data_root: Path
    samples: tuple[SampleRecord, ...]  # 全部样本记录
    summary: DatasetSummary            # 聚合统计

@dataclass(frozen=True)
class CheckContext:
    yaml_path: Path
    task: str
    cfg: dict
    snapshot: DatasetSnapshot
    yaml_exists: bool
    yaml_load_error: str | None
    yaml_top_level_type: str | None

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

---

## 检查项注册表 (`registry.py`)

基于装饰器的插件架构，与 `data_pipeline.registry` 同构：

```python
@register_check(
    name="yaml_schema",
    supported_tasks=(Task.DETECT, Task.SEGMENT),
    order=10,
)
def yaml_schema(ctx: CheckContext) -> CheckResult:
    ...
```

**自动发现机制：**
- `list_checks()` 首次调用时，通过 `pkgutil.iter_modules` 扫描 `checks/` 目录
- `_SUPPORT_MODULES` 集合排除基础设施模块（contracts, service, registry 等）
- `order` 字段控制执行顺序（数值越小越先执行）

---

## 七项质检详解

### [10] yaml_schema — YAML 结构检查

检查配置文件本身的结构完整性：

1. YAML 文件存在
2. YAML 语法正确可解析
3. 顶层类型为 dict
4. `names` 字段存在且格式正确（`list[str]` 或 `dict[int, str]`）
5. `nc` 为正整数且与 `len(names)` 一致
6. 至少配置了 train/val/test 其中一个切分

### [20] pair_existence — 图像-标签配对

检查每张图片是否有对应的标签文件：

- `missing_count / total_images ≥ PAIR_MISSING_ERROR_RATIO (0.5)` → ERROR
- `missing_count / total_images ≥ PAIR_MISSING_WARN_RATIO (0.15)` → WARNING
- 否则 → INFO
- `total_images == 0` → ERROR

### [25] unannotated_images — 无标注图像

比 `pair_existence` 更细粒度，区分三类无标注情况：

| 类别 | 含义 |
|---|---|
| `missing_label` | 无标签文件 |
| `unreadable_label` | 标签文件读取出错 |
| `empty_or_invalid` | 标签文件存在但无可解析的标注行 |

### [30] label_format — 标签格式

逐行验证标签文件内容：

| 检查项 | 条件 |
|---|---|
| `field_count_errors` | 每行字段数 ≠ 5 |
| `type_errors` | `cls_id` 和 `coords` 不可解析 |
| `cls_range_errors` | `cls_id` 不在 `[0, nc)` 范围内 |
| `coord_range_errors` | 坐标值不在 `[0.0, 1.0]` 范围内 |
| `io_errors` | 文件 I/O 错误 |

### [35] degenerate_boxes — 退化边界框

- 仅适用于 `detect` 任务
- 检测 `width ≤ 0.0` 或 `height ≤ 0.0` 的边界框

### [40] split_uniqueness — 跨切分重复

- 使用 `sample_id`（基于相对路径计算）检查同一样本是否出现在多个切分中
- 发现重复立即 ERROR

### [45] label_reasonableness — 标签分布合理性

最复杂的语义检查，逐类别分析：

| 情况 | 严重度 | 说明 |
|---|---|---|
| 缺失类别（总实例数=0） | WARNING | 可能为故意行为（部分数据集） |
| 训练集未见类别 | ERROR | 模型一定学不到 |
| 稀有类别（≤5 实例 或 ≤3 图片） | WARNING | 样本量不足 |

---

## 质检服务 (`service.py`)

```python
def validate_dataset(
    yaml_path: Path,
    *,
    task: str = Task.DETECT,
) -> ValidationReport:
```

**工作流程：**

```
_load_yaml()          # 加载 YAML（返回 4 元组编码失败模式，不抛异常）
  ↓
build_snapshot()      # 扫描文件系统，构建 DatasetSnapshot
  ↓
组装 CheckContext      # 捆绑所有检查所需数据
  ↓
list_checks()         # 获取所有注册检查（按 order 排序）
  ↓
逐项执行检查           # 过滤 supports(task)，包装 @time_it 计时
  ↓                     # 异常捕获 → 转化为 ERROR 结果（不中断其他检查）
聚合 ValidationReport
```

---

## 报告渲染 (`renderer.py`)

```python
# 渲染到 logger（人类可读）
render_to_logger(report: ValidationReport, logger=None) -> None

# 序列化为 JSON
report_to_json(report: ValidationReport, *, indent=2) -> str

# 转换为普通 dict
report_to_dict(report: ValidationReport) -> dict[str, Any]
```

logger 输出包含：数据集概览（切分统计）、类别分布表格、稀有类别列表、逐项检查结果（含严重度标签和示例数据）

---

## 文件系统扫描器 (`snapshot.py`)

```python
def build_snapshot(yaml_path: Path, cfg: dict, *, task: str) -> DatasetSnapshot:
```

**功能：**
- 解析 `path`/`train`/`val`/`test` 路径配置
- 遍历各切分目录，匹配已知图片扩展名
- 自动推断标签文件路径（`images/` → `labels/`，扩展名 → `.txt`）
- 解析每行 YOLO 标签格式
- 单次遍历构建全部聚合统计（per-split / per-class / per-split-per-class）
- `MappingProxyType` 包装字典字段保证不可变性

## 退出码 (`exit_codes.py`)

```python
exit_code_from_severity(severity: CheckSeverity) -> int:
    INFO    → 0
    WARNING → 1
    ERROR   → 2
```

## 设计模式总结

| 模式 | 说明 |
|---|---|
| 装饰器注册表 | 新增检查 = 新增 `.py` 文件 + `@register_check` |
| 责任链 | 按 order 顺序执行检查，每个检查独立返回结果 |
| 不可变数据流 | 全部 frozen dataclass + MappingProxyType |
| 防御式执行 | YAML 加载返回失败编码不抛异常；单检查异常不中断全局 |
| 策略模式 | 通过 `supported_tasks` 过滤，不同任务执行不同检查组合 |

## 使用示例

```python
from odp_platform.data_validation.checks import validate_dataset, render_to_logger, report_to_json

# 执行质检
report = validate_dataset(Path("configs/datasets/PKLot.yaml"), task="detect")

# 查看结果
print(f"通过: {report.passed}")
print(f"退出码: {report.exit_code}")
print(f"检查项数: {len(report.results)}")

# 人类可读输出
render_to_logger(report)

# JSON 输出
json_str = report_to_json(report)
```
