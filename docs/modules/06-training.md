# training — 训练服务

## 模块概述

`training/` 是训练子系统的编排层，负责配置加载、数据集质检、YOLO 训练执行、检查点归档和审计快照的全流程编排。

**核心设计原则：**
- **永不抛异常** — 所有异常被捕获并打包进 `TrainResult`
- **审计可追溯** — 每个实验生成 `odp_audit.json` 审计文件
- **检查点安全** — 训练完成后自动归档 `best.pt`/`last.pt` 到独立目录，防止被后续实验覆盖

## 目录结构

```
training/
├── __init__.py       # 公开 API：TrainService, TrainResult, TrainMetrics, train_yolo
├── service.py        # 训练编排器（主入口 TrainService.train）
└── archive.py        # 检查点归档（archive_checkpoints）
```

## 核心功能详解

### 1. TrainService (`service.py`)

训练编排的主入口：

```python
service = TrainService()
result = service.train(
    yaml_path="train.yaml",        # 配置文件路径
    cli_args={"epochs": 100, ...}, # CLI 覆盖参数
    no_pre_validate=False,         # 是否跳过训练前质检
    academic_plots=False,          # 学术风格绘图
    archive=True,                  # 是否归档检查点
    rename_log=True,               # 是否重命名日志文件
)
# → TrainResult
```

**六阶段流水线：**

```
Phase 1: 配置加载与合并
  ├── 解析 yaml_path（绝对路径 / 相对 RUNTIME_CONFIGS_DIR / 仅文件名）
  ├── 合并 DEFAULT < YAML < ENV < CLI（ConfigMerger）
  ├── 验证得到 YOLOTrainConfig
  └── 记录系统信息 + 配置来源报告

Phase 2: 数据集预验证
  ├── 解析 data 字段（绝对路径 / 相对 DATASET_CONFIGS_DIR / 数据集名）
  ├── 运行 D4 validate_dataset
  └── 验证失败 → 返回 TrainResult(success=False)

Phase 3: 训练执行
  ├── 懒导入 ultralytics.YOLO
  ├── 组装 training kwargs（config.to_ultralytics_kwargs() + CLI 覆盖）
  ├── model.train(**kwargs)
  └── 处理 KeyboardInterrupt

Phase 4: 输出整理
  ├── 日志文件重命名（rename_log_to_save_dir）
  └── 提取 run_dir

Phase 5: 指标提取
  ├── TrainMetrics.from_yolo_results(results, model_trainer)
  └── log_train_metrics

Phase 6: 审计快照 + 归档
  ├── 写入 odp_audit.json（config + merger + metrics + timing）
  └── archive_checkpoints（→ CHECKPOINTS_DIR）
```

### 2. TrainResult 数据结构

```python
@dataclass(frozen=True)
class TrainResult:
    success: bool              # 是否成功
    exit_code: int             # 语义退出码
    error: str | None          # 错误信息（成功时为 None）
    metrics: TrainMetrics | None  # 训练指标
    run_dir: Path | None       # 输出目录
    best_checkpoint: Path | None  # best.pt 路径
    last_checkpoint: Path | None  # last.pt 路径
    audit_path: Path | None    # 审计文件路径
    train_time: float          # 训练耗时（秒）
    log_path: Path | None      # 日志文件路径
```

### 3. train_yolo 便捷函数

```python
result = train_yolo(
    yaml_path="train.yaml",
    model="yolo11n.pt",
    data="PKLot",
    epochs=100,
    batch=16,
    device="0",
    experiment_name="exp_v1",
)
```

### 4. 检查点归档 (`archive.py`)

```python
checkpoints = archive_checkpoints(
    train_dir=run_dir,
    model_stem="yolo11n",
    task="detect",
    checkpoint_dir=paths.CHECKPOINTS_DIR,
)
# → {"best": Path, "last": Path}
```

**归档命名格式：** `{train_dir_name}-{timestamp}-{model_stem}-{best|last}.pt`

示例：`train-20260616-103000-yolo11n-best.pt`

**设计要点：**
- 最佳努力（best-effort）：任何失败只记录警告，不中断流程
- 支持按任务分子目录：`CHECKPOINTS_DIR/detect/`
- 原始文件保留在 `train_dir/weights/` 中（用于 ultralytics resume/val 兼容）

---

## 审计文件 (`odp_audit.json`)

每次训练在输出目录生成审计 JSON，包含：

```json
{
  "schema_version": 1,
  "timestamp": "2026-06-16T10:30:00",
  "config": { ... },           // 最终生效的配置快照
  "config_merger": { ... },    // 来源追踪报告
  "validation": { ... },       // 数据集质检报告（如有）
  "system_info": { ... },      // 环境信息
  "metrics": { ... },          // 训练指标
  "train_time_sec": 1234.5,
  "run_dir": "runs/detect/train",
  "checkpoints": { ... }
}
```

## 依赖关系

```
training/
  ├── common.config_log      # 有效配置日志
  ├── common.constants       # Task, 常量
  ├── common.log_rename      # 日志重命名
  ├── common.logging_utils   # 日志配置
  ├── common.model_path      # 模型查找
  ├── common.paths           # 路径解析
  ├── common.result          # TrainMetrics 结构
  ├── common.system_utils    # 环境采集
  ├── runtime_config         # 配置合并
  ├── data_validation        # 数据集质检
  └── ultralytics.YOLO       # 训练引擎（懒导入）
```

## 使用示例

```python
from odp_platform.training import TrainService, train_yolo

# 方式 1：完整控制
service = TrainService()
result = service.train(
    yaml_path="my_train.yaml",
    cli_args={"epochs": 100, "batch": 16, "device": "0"},
)

if result.success:
    print(f"训练完成 in {result.train_time:.1f}s")
    print(f"最佳模型: {result.best_checkpoint}")
    print(f"mAP50-95: {result.metrics.overall.get('mAP50-95')}")
else:
    print(f"训练失败: {result.error}")

# 方式 2：快捷调用
result = train_yolo(
    model="yolo11n.pt",
    data="PKLot",
    epochs=100,
)
```
