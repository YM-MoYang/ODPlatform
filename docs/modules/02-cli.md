# CLI — 命令行入口

## 模块概述

`cli/` 定义了 ODPlatform 的全部 CLI 命令入口。每个文件对应一个 `odp-*` 命令，负责任务的参数解析、日志初始化和业务模块调用。

## 目录结构

```
cli/
├── __init__.py          # 空包标记
├── init_project.py      # odp-init     — 初始化项目目录结构
├── reset_project.py     # odp-reset    — 重置工作区
├── transform_data.py    # odp-transform — 数据格式转换与切分
├── validate_data.py     # odp-validate  — 数据集质检
├── train_model.py       # odp-train    — 模型训练
├── eval_model.py        # odp-eval     — 模型评估
└── infer_model.py       # odp-infer    — 模型推理
```

## CLI 命令详解

### 1. odp-init — 项目初始化

创建 ODPlatform 工作区所需的全部目录结构。

```bash
odp-init
# 或
python -m odp_platform.cli.init_project
```

**参数：** 无命令行参数

**工作流程：**
1. 配置日志 → 2. 采集系统信息 → 3. 遍历 `get_dirs_to_initialize()` 创建缺失目录 → 4. 检查 `data/raw/` 状态 → 5. 打印摘要表格

**输出示例：**
```
目录初始化结果:
data/raw/          [existed]
data/models/       [created]
runs/              [created]
...
```

---

### 2. odp-reset — 工作区重置

安全删除生成产物，保留代码和原始数据。

```bash
odp-reset                  # 干运行（预览）
odp-reset --yes --force    # 实际删除（跳过确认）
odp-reset --dry-run        # 显式干运行
```

| 参数 | 说明 |
|---|---|
| `--yes` | 实际执行删除（缺省为预览模式） |
| `--force` | 跳过交互确认（需配合 `--yes`） |
| `--dry-run` | 显式声明预览模式 |

**保护保证：**
- 绝不删除 `data/raw/`（原始数据）
- 绝不删除预训练权重
- 绝不删除 git 跟踪的代码/文档/配置
- 使用 `get_dirs_to_reset()`（白名单）+ `is_protected()`（黑名单）双重保护

---

### 3. odp-transform — 数据格式转换

将原始数据集从各种标注格式转换为 YOLO 格式，按比例切分为 train/val/test。

```bash
odp-transform --dataset PKLot --format pascal_voc --task detect
odp-transform --dataset my_data --format coco --train-rate 0.8 --val-rate 0.1 --split-strategy stratified
odp-transform --dataset my_yolo --format yolo --classes "car,person,bike"
```

| 参数 | 类型 | 说明 |
|---|---|---|
| `--dataset` | str（必填） | 数据集名称（`data/raw/` 子目录） |
| `--format` | str（必填） | 原始标注格式：yolo / coco / pascal_voc |
| `--task` | str | 任务类型：detect / segment（默认 detect） |
| `--train-rate` | float | 训练集比例（默认 0.8） |
| `--val-rate` | float | 验证集比例（默认 0.1） |
| `--random-state` | int | 随机种子（默认 42） |
| `--split-strategy` | str | random / stratified（默认 random） |
| `--classes` | str | 逗号分隔的类别名（YOLO 格式必填） |
| `--no-post-validate` | flag | 跳过转换后的自动质检 |
| `--no-cleanup-on-fail` | flag | 质检失败时不清理切分输出 |

**工作流程：**
1. 解析类别名 → 2. 创建 `DatasetPipeline` → 3. 检查原始数据覆盖率 → 4. 转换为 YOLO 格式（临时目录）→ 5. 图像-标签配对 → 6. train/val/test 切分 → 7. 文件物化到输出目录 → 8. 生成 `dataset.yaml` → 9. 自动质检（可选）→ 10. 清理失败产物（可选）

**退出码：** 0=成功, 1=异常, 2=数据不足, 3=参数错误

---

### 4. odp-validate — 数据集质检

对准备好的数据集进行只读质检，检查结构和内容问题。

```bash
odp-validate --dataset PKLot              # 按数据集名
odp-validate --yaml configs/datasets/my.yaml  # 按 YAML 路径
odp-validate --dataset PKLot --json report.json  # 输出 JSON 报告
odp-validate --dataset PKLot --quiet      # 安静模式，仅返回退出码
```

| 参数 | 类型 | 说明 |
|---|---|---|
| `--dataset` | str | 数据集名称（互斥 `--yaml`） |
| `--yaml` | str | dataset.yaml 路径（互斥 `--dataset`） |
| `--task` | str | 任务类型（默认 detect） |
| `--json` | str | 输出 JSON 报告路径 |
| `--quiet` | flag | 安静模式 |

**退出码：** 0=全部通过, 1=有警告, 2=有错误

---

### 5. odp-train — 模型训练

训练 YOLO 模型，编排 D5 配置 → D4 数据集质检 → Ultralytics 训练。

```bash
odp-train                                          # 使用默认 train.yaml
odp-train --config my_train.yaml --model yolo11n.pt   # 指定配置和模型
odp-train --data PKLot --epochs 100 --batch 16      # 覆盖关键参数
odp-train --no-pre-validate                          # 跳过训练前质检
odp-train --experiment-name exp_v1 --device 0        # 实验命名和设备
```

| 核心参数 | 类型 | 说明 |
|---|---|---|
| `--config` / `--yaml` | str | 训练配置文件（默认 `train.yaml`） |
| `--model` | str | 模型路径/文件名 |
| `--data` | str | 数据集 YAML 或名称 |
| `--task` | detect/segment | 任务类型 |
| `--epochs` | int | 训练轮数 |
| `--batch` | int/float | 批次大小（整数/-1自动/0~1.0比例） |
| `--imgsz` | int | 输入图像尺寸 |
| `--device` | str | 训练设备（0/cpu/0,1） |
| `--lr0` | float | 初始学习率 |
| `--optimizer` | str | 优化器名称 |
| `--workers` | int | DataLoader 线程数 |
| `--seed` | int | 随机种子 |
| `--experiment-name` | str | 实验名称 |
| `--no-pre-validate` | flag | 跳过训练前 D4 数据集质检 |
| `--academic-plots` | flag | 启用学术风格绘图 |
| `--log-level` | DEBUG/INFO/WARNING/ERROR | 日志级别 |

**训练流程（TrainService）：**
1. 配置加载与合并（D5 ConfigMerger：DEFAULT < YAML < ENV < CLI）
2. 日志系统信息采集
3. 模型路径解析
4. 数据集 YAML 解析
5. 训练前数据集质检（D4）
6. 执行 Ultralytics 训练
7. 日志文件重命名
8. 检查点归档
9. 训练指标提取
10. 审计快照写入

---

### 6. odp-eval — 模型评估

计算训练好的 YOLO 模型的 mAP、Precision、Recall。

```bash
odp-eval --weights best.pt --data PKLot
odp-eval --weights runs/train/weights/best.pt --data my_data --split test
odp-eval --weights best.pt --data PKLot --json metrics.json
```

| 核心参数 | 类型 | 说明 |
|---|---|---|
| `--weights` | str | 权重文件路径或名称（自动查找 CHECKPOINTS_DIR/预训练目录） |
| `--data` | str | 数据集 YAML 或名称 |
| `--config` / `--yaml` | str | 评估配置文件（默认 `val.yaml`） |
| `--split` | val/test/train | 评估用的数据集切分 |
| `--task` | detect/segment | 任务类型 |
| `--batch` | int | 批次大小 |
| `--imgsz` | int | 输入图像尺寸 |
| `--device` | str | 设备 |
| `--conf` | float | 置信度阈值（默认 0.001） |
| `--iou` | float | NMS IoU 阈值（默认 0.6） |
| `--workers` | int | DataLoader 线程数 |
| `--name` | str | 实验名称（输出子目录） |
| `--no-pre-validate` | flag | 跳过评估前数据集质检 |
| `--json` | str | 输出 JSON 指标文件 |
| `--quiet` | flag | 安静模式 |

---

### 7. odp-infer — 模型推理

在图片、视频、摄像头、RTSP 流上运行 YOLO 推理。

```bash
odp-infer --source 0                          # 摄像头（索引 0）
odp-infer --source video.mp4 --model best.pt   # 视频文件
odp-infer --source images/ --save              # 图片目录
odp-infer --source rtsp://... --show           # RTSP 流
odp-infer --source 0 --camera-motion fixed     # 固定摄像头 + 车位检测
```

| 核心参数 | 类型 | 说明 |
|---|---|---|
| `--source` | str | 输入源：摄像头索引/视频/图片目录/RTSP |
| `--model` | str | 模型文件名 |
| `--yaml` | str | D5 infer.yaml 路径 |
| `--pipeline-yaml` | str | 帧源 + 美化配置 YAML 路径 |
| `--name` / `--experiment-name` | str | 输出子目录名称 |
| `--conf` | float | 置信度阈值（0-1） |
| `--iou` | float | NMS IoU 阈值（0-1） |
| `--imgsz` | int | 推理输入尺寸 |
| `--max-det` | int | 最大检测数 |
| `--classes` | int... | 仅保留指定类别 ID |
| `--device` | str | cpu / 0 / 0,1 / mps |
| `--half` / `--no-half` | flag | FP16 精度开关 |
| `--show` / `--no-show` | flag | 显示窗口开关 |
| `--save` / `--no-save` | flag | 保存结果开关 |
| `--no-viz` | flag | 跳过美化，使用 YOLO 原生 plot() |
| `--no-hud` | flag | 隐藏 HUD 信息面板 |
| `--warmup` | int | 丢弃前 N 帧（摄像头稳定化） |
| `--camera-motion` | fixed/moving | 摄像头运动模式（交互式提示） |

---

## 依赖关系

```
cli/init_project.py  → common.paths, common.logging_utils, common.string_utils,
                        common.performance_utils, common.system_utils

cli/reset_project.py → common.paths, common.logging_utils, common.string_utils

cli/transform_data.py → common.constants, common.paths, common.logging_utils,
                         data_pipeline.orchestrator, data_validation

cli/validate_data.py → data_validation, common.constants, common.paths

cli/train_model.py   → common.logging_utils, common.paths, training.service

cli/eval_model.py    → common.logging_utils, common.paths, evaluation

cli/infer_model.py   → common.logging_utils, common.paths, inference
```

## 设计思想

1. **薄 CLI 层** — CLI 模块仅负责参数解析和日志初始化，业务逻辑完全委托给对应的业务子系统
2. **CLI → 服务 → 引擎** — 三层架构：CLI 解析参数 → Service 编排流程 → 引擎执行业务
3. **统一的退出码** — 0=成功, 1=失败, 2=数据/配置问题, 130=用户中断
4. **模块入口** — 各 CLI 文件均可作为 `python -m odp_platform.cli.<module>` 直接运行调试
