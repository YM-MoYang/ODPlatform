# runtime_config — 运行时配置

## 模块概述

`runtime_config/` 提供基于 Pydantic 的配置模型和来源感知的配置合并引擎，为训练（train）、验证（val）、推理（infer）三种模式提供强类型、可追溯的配置管理。

**核心设计原则：**
- **Pydantic 强类型验证** — 所有配置字段都有类型约束和边界检查
- **来源追踪** — 每个字段记录完整的覆盖链路（DEFAULT → YAML → ENV → CLI）
- **优先级显式** — 合并优先级固化在 `build_*` 函数中，不依赖隐式约定
- **反射式文档** — 配置模板生成器从 Pydantic Field 元数据自动生成 YAML 模板

## 目录结构

```
runtime_config/
├── __init__.py         # 公开 API + build_* 便捷函数
├── base.py             # BaseConfig 共享模型
├── train.py            # YOLOTrainConfig 训练配置（+52 字段）
├── val.py              # YOLOValConfig 验证配置（+11 字段）
├── infer.py            # YOLOInferConfig 推理配置（+17 字段）
├── loaders.py          # 配置加载器（YAML / ENV / CLI）
├── merger.py           # ConfigMerger 来源合并引擎
└── generator.py        # ConfigGenerator YAML 模板生成器
```

## 核心概念

### 配置优先级

```
DEFAULT < YAML < ENV < extra_sources < CLI
(最低优先级)                            (最高优先级)
```

- **DEFAULT** — Pydantic 模型字段的默认值，自动注入
- **YAML** — 配置文件（`configs/runtimes/train.yaml` 等）
- **ENV** — 环境变量（`ODP_*` 前缀）
- **extra_sources** — 外部注入源（Web API、数据库等，插在 ENV 和 CLI 之间）
- **CLI** — 命令行参数（最高优先级）

### 来源追踪

每个字段维护一个**链表**记录覆盖历史：

```
当前值 50(CLI) ← 200(YAML) ← 100(DEFAULT)
         ↑            ↑           ↑
      最终生效    YAML 覆盖   初始默认值
```

---

## 核心功能详解

### 1. BaseConfig (`base.py`)

所有配置模型的共享基类，包含 12 个通用字段：

| 分组 | 字段 | 说明 |
|---|---|---|
| 核心 | `model`, `data` | 模型路径、数据集 YAML |
| 输入 | `batch`, `imgsz`, `workers`, `cache`, `rect` | 批次/尺寸/线程/缓存/矩形训练 |
| 设备 | `device`, `amp` | 设备选择、混合精度 |
| 输出 | `project`, `name`, `exist_ok`, `save` | 输出目录、覆盖策略 |
| 基础 | `verbose`, `seed`, `deterministic` | 日志/随机性控制 |

**关键方法：**

```python
# 转换为 ultralytics 兼容的 kwargs（排除 None 值和框架字段）
config.to_ultralytics_kwargs() -> dict[str, Any]

# 审计快照（实验可复现）
config.to_audit_snapshot() -> dict
YOLOTrainConfig.from_audit_snapshot(snap) -> YOLOTrainConfig

# 敏感字段脱敏
config.mask_sensitive_dump() -> dict  # API Key 等 → "***MASKED***"
```

**设计要点：**
- `extra="forbid"` — 拼写错误的 YAML 键在构造时立即报错
- `FRAMEWORK_ONLY_FIELDS` — 类变量集合，标记不传给 ultralytics 的字段
- `_validate_batch` — `mode="before"` 拦截 bool 值（防止 Pydantic 将 True → 1）

---

### 2. YOLOTrainConfig (`train.py`)

继承 `BaseConfig`，新增 **52 个训练专属字段**，分布在 11 个分组：

| 分组 | 关键字段 |
|---|---|
| 核心参数 | `task`, `experiment_name` |
| 训练控制 | `epochs`, `time`, `patience`, `resume`, `close_mosaic`, `multi_scale`, `fraction`, `freeze` |
| 优化器配置 | `optimizer`, `lr0`, `lrf`, `momentum`, `weight_decay`, `cos_lr` |
| 学习率预热 | `warmup_epochs`, `warmup_momentum`, `warmup_bias_lr` |
| 损失权重 | `box`, `cls`, `dfl`, `pose`, `kobj`, `nbs` |
| 数据增强-颜色 | `hsv_h`, `hsv_s`, `hsv_v`, `bgr` |
| 数据增强-几何 | `degrees`, `translate`, `scale`, `shear`, `perspective`, `flipud`, `fliplr` |
| 数据增强-拼接 | `mosaic`, `mixup`, `copy_paste` |
| 验证和输出 | `val`, `plots`, `save_period` |
| 任务特定 | `overlap_mask`, `mask_ratio`, `dropout`, `copy_paste_mode`, `auto_augment`, `erasing` |
| 高级设置 | `pretrained`, `single_cls`, `classes`, `compile`, `profile`, `augment` |

**跨字段验证：**
- `save=False` 但 `save_period > 0` → **报错**
- `mosaic=0` 但 `close_mosaic > 0` → 警告
- `task` 必须在 `Task` SSoT 中

---

### 3. YOLOValConfig (`val.py`)

继承 `BaseConfig`，新增 **11 个验证专属字段**：

| 分组 | 字段 |
|---|---|
| 核心参数 | `task`, `experiment_name` |
| 验证控制 | `split` (train/val/test), `conf` (默认 0.001), `iou`, `max_det` |
| 评估设置 | `half`, `plots`, `save_json`, `save_hybrid` |
| 任务特定 | `mask_ratio`, `overlap_mask`, `dnn` |

**注意：** `conf` 默认 0.001（mAP 全量计算），与推理模式的 0.25（显示过滤）不同。

---

### 4. YOLOInferConfig (`infer.py`)

继承 `BaseConfig`，新增 **17 个推理专属字段**：

| 分组 | 字段 |
|---|---|
| 核心参数 | `task`, `experiment_name`, `source` |
| 推理控制 | `conf` (默认 0.25), `iou`, `max_det`, `classes`, `agnostic_nms`, `augment` |
| 视频流 | `vid_stride`, `stream`, `stream_buffer` |
| 输出控制 | `save_txt`, `save_conf`, `save_crop`, `save_frames`, `show`, `show_labels`, `show_conf`, `show_boxes`, `line_width` |
| 任务特定 | `retina_masks`, `visualize`, `embed` |

**`source` 字段：** 支持摄像头索引(int)、图片路径、视频路径、目录、URL、RTSP 流。

---

### 5. 配置加载器 (`loaders.py`)

三种独立的加载器，各自返回 `dict[str, Any]`：

#### YAMLLoader

```python
loader = YAMLLoader(config_dir=paths.RUNTIME_CONFIGS_DIR)
yaml_dict = loader.load("train.yaml")
```

- 处理空文件、非 dict 顶层结构
- 过滤 `None` 值
- 文件不存在时给出 `odp-gen-config` 提示

#### EnvLoader

```python
loader = EnvLoader(prefix="ODP_", nested_delimiter="__")
env_dict = loader.load()
```

- 扫描 `ODP_*` 环境变量
- 类型推断：`"true"` → bool, `"42"` → int, `"3.14"` → float, JSON → list/dict
- 嵌套键支持：`ODP_DATA__PATH` → `{"data": {"path": "..."}}`
- `environ` 参数支持注入自定义字典（测试 / etcd 等场景）

#### CLILoader

```python
loader = CLILoader(exclude={"help", "debug"}, mapping={"experiment_name": "name"})
cli_dict = loader.load(args)
```

- 过滤元数据键（help/config/debug 等）
- `mapping` 字典支持 CLI 参数名 → 配置字段名映射
- 可选过滤 `None` 值

#### 统一加载

```python
sources = load_all_sources(
    yaml_path="train.yaml",
    yaml_dir=paths.RUNTIME_CONFIGS_DIR,
    cli_args=args,
    cli_exclude={"log_level"},
    cli_mapping={"experiment_name": "name"},
    env_prefix="ODP_",
)
# → {"yaml": {...}, "env": {...}, "cli": {...}}
```

---

### 6. ConfigMerger (`merger.py`)

来源保留的配置合并引擎：

```python
merger = ConfigMerger(track_sources=True, merge_strategy="shallow", none_policy="skip")

# 合并 + Pydantic 验证
config = merger.merge(YOLOTrainConfig, [
    ("YAML", yaml_dict),
    ("ENV", env_dict),
    ("CLI", cli_dict),
])
# DEFAULT 自动注入为第 0 层

# 预览合并结果（跳过 Pydantic 验证）
preview = merger.preview(YOLOTrainConfig, sources)

# 查询字段来源
meta = merger.get_metadata("epochs")
print(meta.chain_str())  # "100(CLI) <- 50(YAML) <- 100(DEFAULT)"

# 生成报告
print(merger.get_source_report())      # 按来源分组，敏感字段脱敏
print(merger.get_conflict_report())    # 被覆盖的字段，含新旧值

# 审计日志（纯结构化数据）
audit = merger.to_audit_log()          # → ELK / 数据库
```

**设计要点：**
- `none_policy="skip"` — 低优先级源的 `None` 值不覆盖已有值（防止 YAML 的 `null` 清掉 CLI 设定）
- `merge_strategy="deep"` 递归合并嵌套字典；`"shallow"` 整键替换
- 验证错误增强：Pydantic ValidationError 的每条错误消息附加 `[来源: chain_str]`

---

### 7. ConfigGenerator (`generator.py`)

从 Pydantic 配置类反射式生成带注释的 YAML 模板：

```bash
odp-gen-config train              # 生成 train.yaml
odp-gen-config val                # 生成 val.yaml
odp-gen-config infer -o my.yaml   # 自定义路径
odp-gen-config train --overwrite  # 覆盖已有文件（自动备份）
```

**生成的 YAML 包含：**
- 文件头注释（标题、时间戳）
- 按 `group` 分组的字段
- 每个字段的：中文注释、示例值（最多 5 个）、提示信息、默认值
- 页脚 FAQ

**安全特性：**
- 默认 `overwrite=False`（不覆盖已有配置）
- 覆盖时自动备份为 `<name>.yaml.bak.<timestamp>`

---

### 8. build_* 便捷函数 (`__init__.py`)

```python
# 训练配置
config, merger = build_train_config(
    yaml_path="train.yaml",
    yaml_dir=paths.RUNTIME_CONFIGS_DIR,
    cli_args={"epochs": 100, "batch": 16},
    extra_sources=[("web", web_overrides)],
    dry_run=False,
)
# → (YOLOTrainConfig, ConfigMerger)

# 验证/推理同理
config, merger = build_val_config(...)
config, merger = build_infer_config(...)
```

`dry_run=True` 返回 `(None, merger)`，可先检查来源报告再提交。

---

## 设计模式总结

| 模式 | 说明 |
|---|---|
| Builder 模式 | `build_*` 函数编排加载器 + 合并器 |
| Strategy 模式 | 每种加载器独立处理自身格式 |
| Mediator 模式 | ConfigMerger 管理状态式来源追踪 |
| 反射式元编程 | ConfigGenerator 从 Pydantic Field 元数据自动生成 YAML |
| ClassVar 扩展 | 子类通过集合并扩展 `FRAMEWORK_ONLY_FIELDS`，不重写方法 |
| SSoT 纪律 | Task 类型来自 constants、路径来自 paths，配置类不重复定义 |

## 使用示例

```python
from odp_platform.runtime_config import (
    build_train_config,
    YOLOTrainConfig,
    ConfigGenerator,
)

# 构建训练配置
config, merger = build_train_config(
    yaml_path="train.yaml",
    cli_args={"epochs": 100, "batch": 16, "device": "0"},
)

# 检查字段来源
print(merger.get_metadata("epochs").chain_str())
# → "100(CLI) <- 50(YAML) <- 100(DEFAULT)"

# 打印覆盖冲突
print(merger.get_conflict_report())

# 获取 ultralytics 兼容的 kwargs
train_kwargs = config.to_ultralytics_kwargs()

# 生成配置模板
gen = ConfigGenerator()
gen.generate(YOLOTrainConfig, "my_train.yaml", overwrite=True)
```
