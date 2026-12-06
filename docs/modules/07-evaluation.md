# evaluation — 评估服务

## 模块概述

`evaluation/` 是模型评估子系统的编排层，负责权重解析、配置加载、数据集质检、YOLO 模型验证、指标收集以及美化后的验证批次图重新生成。

**核心设计原则：**
- **与训练服务同构** — 遵循相同的六阶段流水线模式
- **永不抛异常** — 所有异常被捕获并打包进 `ValResult`
- **美化验证图** — 评估后使用 `visualization.BeautifyVisualizer` 重新生成验证批次图（覆盖 ultralytics 原生图）

## 目录结构

```
evaluation/
├── __init__.py       # 公开 API：ValService, ValResult, ValMetrics, evaluate_yolo
└── service.py        # 评估编排器（894 行，主入口 ValService.evaluate）
```

精简设计 — 评估子系统没有 archive 步骤（与训练不同），所有功能集中在一个 service 文件中。

## 核心功能详解

### 1. ValService (`service.py`)

评估编排的主入口：

```python
service = ValService()
result = service.evaluate(
    weights="best.pt",             # 权重文件路径
    yaml_path="val.yaml",          # 配置路径
    cli_args={"split": "test"},    # CLI 覆盖参数
    no_pre_validate=False,         # 是否跳过评估前质检
)
# → ValResult
```

**八阶段流水线：**

```
Phase 1: 权重解析
  ├── 绝对路径 / CWD / CHECKPOINTS_DIR 查找
  └── 未找到 → discover_best_model 回退

Phase 2: 配置加载与合并
  ├── 同训练子系统
  └── DEFAULT < YAML < ENV < CLI → YOLOValConfig

Phase 3: 数据集解析
  ├── data 字段解析（绝对路径 / DATASET_CONFIGS_DIR / 数据集名）
  └── 从 dataset.yaml 提取 nc, names

Phase 4: 数据集预验证
  └── D4 validate_dataset（可跳过）

Phase 5: 模型评估
  ├── 懒导入 ultralytics.YOLO
  ├── model.val(**val_kwargs)
  └── 如果 val 未返回结果，回退到手动调用 metrics 属性

Phase 6: 指标提取
  ├── ValMetrics.from_yolo_results(results)
  └── 格式化输出 mAP/P/R/F1/PerClass

Phase 7: 验证批次图重新生成
  ├── _regenerate_val_batch_plots
  ├── 重载模型（避免 fused-model 版本计数器错误）
  ├── 读取验证图片 + GT 标签 + 预测结果
  └── BeautifyVisualizer 绘制 legend 模式批次图

Phase 8: 结果返回
  └── ValResult（无审计文件写入）
```

### 2. ValResult 数据结构

```python
@dataclass(frozen=True)
class ValResult:
    success: bool
    exit_code: int
    error: str | None
    metrics: ValMetrics | None
    run_dir: Path | None
    val_time: float          # 评估耗时（秒）
```

### 3. ValMetrics 数据结构

```python
@dataclass(frozen=True)
class ValMetrics:
    task: str
    model_path: Path
    dataset: str
    split: str
    timestamp: str
    mAP50: float
    mAP50_95: float
    precision: float
    recall: float
    f1_score: float
    fitness: float
    per_class: dict[str, PerClassAP]  # 逐类别指标
    speed: ValSpeed                    # 推理速度分解

    @classmethod
    def from_yolo_results(cls, results) -> ValMetrics
    def to_dict(self) -> dict
```

### 4. ValSpeed 数据结构

```python
@dataclass(frozen=True)
class ValSpeed:
    preprocess: float   # 预处理耗时 (ms)
    inference: float    # 推理耗时 (ms)
    postprocess: float  # 后处理耗时 (ms)
    total: float        # 总耗时 (ms) = sum of above
```

### 5. PerClassAP 数据结构

```python
@dataclass(frozen=True)
class PerClassAP:
    ap50: float       # mAP@0.5
    ap50_95: float    # mAP@0.5:0.95
```

### 6. 验证批次图重新生成

`_regenerate_val_batch_plots` 是评估子系统独有的功能：

- 重新创建模型实例（避免 ultralytics 的 fused-model "version counter" 错误）
- 读取验证集中的批次图片
- 解析对应的 GT 标签
- 获取模型预测结果
- 使用 `BeautifyVisualizer.draw(mode="legend")` 绘制美化后的批次预览图
- 覆盖 ultralytics 生成的原生 `val_batch*.jpg`

### 7. evaluate_yolo 便捷函数

```python
result = evaluate_yolo(
    weights="best.pt",
    data="PKLot",
    yaml_path="val.yaml",
    split="test",
    no_pre_validate=False,
)
```

## 与训练子系统的对比

| 维度 | training | evaluation |
|---|---|---|
| 配置文件 | train.yaml | val.yaml |
| 配置类 | YOLOTrainConfig | YOLOValConfig |
| 模型操作 | model.train() | model.val() |
| 指标结构 | TrainMetrics | ValMetrics |
| 检查点归档 | ✅ archive_checkpoints | ❌ 不需要 |
| 审计文件 | ✅ odp_audit.json | ❌ 不写审计文件 |
| 批次图 | ❌ | ✅ 重新生成美化批次图 |
| 权重解析 | 自动发现预训练模型 | 查找 CHECKPOINTS_DIR + 预训练目录 |

## 依赖关系

```
evaluation/
  ├── common.constants       # Task, 常量
  ├── common.model_path      # discover_best_model
  ├── common.paths           # CHECKPOINTS_DIR, PRETRAINED_MODELS_DIR
  ├── common.string_utils    # CJK 格式化
  ├── runtime_config         # build_val_config
  ├── data_validation        # validate_dataset
  ├── visualization          # BeautifyVisualizer
  ├── ultralytics.YOLO       # 模型引擎（懒导入）
  ├── cv2                    # 图片读写
  ├── torch                  # tensor 操作
  └── numpy                  # 数组处理
```

## 使用示例

```python
from odp_platform.evaluation import ValService, evaluate_yolo

# 方式 1：完整控制
service = ValService()
result = service.evaluate(
    weights="runs/detect/train/weights/best.pt",
    yaml_path="val.yaml",
    cli_args={"split": "test", "conf": 0.001},
)

if result.success:
    m = result.metrics
    print(f"mAP@0.5: {m.mAP50:.4f}")
    print(f"mAP@0.5:0.95: {m.mAP50_95:.4f}")
    print(f"Precision: {m.precision:.4f}")
    print(f"Recall: {m.recall:.4f}")
    print(f"F1: {m.f1_score:.4f}")
    for cls, ap in m.per_class.items():
        print(f"  {cls}: AP50={ap.ap50:.4f}, AP50-95={ap.ap50_95:.4f}")

# 方式 2：快捷调用
result = evaluate_yolo(
    weights="best.pt",
    data="PKLot",
    split="test",
)
```
