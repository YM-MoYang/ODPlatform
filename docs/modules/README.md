# ODPlatform 模块文档

## 架构总览

ODPlatform 是一个通用目标检测开发平台，采用 **CLI → Service → Engine** 三层架构。`apps/platform/src/odp_platform/` 下包含 10 个子系统模块。

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLI 命令行层                              │
│   odp-init │ odp-reset │ odp-transform │ odp-validate           │
│   odp-train │ odp-eval │ odp-infer                              │
└──────────────────────────┬──────────────────────────────────────┘
                           │ 委托调用
┌──────────────────────────▼──────────────────────────────────────┐
│                      Service 服务编排层                          │
│   training.TrainService  │  evaluation.ValService                │
│   inference.InferService │  data_pipeline.DatasetPipeline        │
│   data_validation.validate_dataset                               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                      Engine 引擎层                               │
│   runtime_config (配置)  │  frame_source (帧源)                  │
│   visualization (美化)   │  ultralytics.YOLO (训练/推理)         │
└─────────────────────────────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                    common 公共基础设施层                          │
│   paths │ constants │ logging │ model_path │ system_utils │ ...  │
└─────────────────────────────────────────────────────────────────┘
```

## 模块目录

| # | 模块 | 文档 | 职责 |
|---|---|---|---|
| 1 | **common** | [01-common.md](01-common.md) | 公共基础设施：路径解析、日志、常量、系统探测 |
| 2 | **cli** | [02-cli.md](02-cli.md) | 7 个 CLI 命令入口 (`odp-*`) |
| 3 | **data_pipeline** | [03-data-pipeline.md](03-data-pipeline.md) | 数据准备流水线：格式转换 + 数据集切分 |
| 4 | **data_validation** | [04-data-validation.md](04-data-validation.md) | 数据质检：7 项只读检查 + 结构化报告 |
| 5 | **runtime_config** | [05-runtime-config.md](05-runtime-config.md) | 运行时配置：Pydantic 模型 + 来源追踪合并 |
| 6 | **training** | [06-training.md](06-training.md) | 训练服务：编排训练流程 + 检查点归档 + 审计 |
| 7 | **evaluation** | [07-evaluation.md](07-evaluation.md) | 评估服务：mAP 计算 + 美化批次图 |
| 8 | **inference** | [08-inference.md](08-inference.md) | 推理服务：多线程流水线 + 车位检测 + 业务钩子 |
| 9 | **frame_source** | [09-frame-source.md](09-frame-source.md) | 帧输入源抽象：摄像头/视频/图片 统一接口 |
| 10 | **visualization** | [10-visualization.md](10-visualization.md) | 美化渲染引擎：中文标签 + 圆角框 + 图例面板 |

## 关键设计模式

| 模式 | 应用模块 | 说明 |
|---|---|---|
| **插件注册表 + 装饰器** | data_pipeline, data_validation | `@register` / `@register_check` — 新增功能只需加文件 |
| **延迟初始化 + 自动发现** | data_pipeline, data_validation | `pkgutil.iter_modules` 扫描目录，首次调用时加载 |
| **不可变数据流** | data_validation, common | frozen dataclass + MappingProxyType |
| **门面模式** | visualization, inference | 组合内部组件，暴露单一简洁 API |
| **策略模式** | data_pipeline/split, inference/sinks | 随机/分层切分、本地/远程输出 可互换 |
| **来源追踪链表** | runtime_config/merger | 每个字段记录 DEFAULT → YAML → ENV → CLI 覆盖链 |
| **接缝模式** | inference | OutputSink / InferHooks / CancelToken 三个定制点 |
| **防御式永不抛异常** | training, evaluation, inference | 所有异常打包进 Result 对象 |
| **标记文件工作区解析** | common/paths | 向上查找 `.odp-workspace` 定位项目根 |
| **SSoT（单一数据源）** | common/paths, constants | 路径和常量唯一定义处 |

## 端到端工作流

```
原始数据集 (Pascal VOC / COCO / YOLO)
       │
       ▼
  odp-transform ─── data_pipeline ─── YOLO txt + dataset.yaml
       │
       ▼
  odp-validate ─── data_validation ─── 质检报告
       │
       ├──────────────────────────┐
       ▼                          ▼
  odp-train                    odp-eval
  training.TrainService        evaluation.ValService
       │                          │
       ▼                          ▼
  best.pt / last.pt           mAP / P / R / F1
       │
       ▼
  odp-infer ─── inference.InferService
       │
       ├── frame_source (采集)
       ├── visualization (美化)
       └── parking (车位检测)
```

## 快速导航

- **想了解项目路径和常量？** → [01-common.md](01-common.md)
- **想使用命令行工具？** → [02-cli.md](02-cli.md)
- **想准备数据集？** → [03-data-pipeline.md](03-data-pipeline.md)
- **想检查数据质量？** → [04-data-validation.md](04-data-validation.md)
- **想调训练参数？** → [05-runtime-config.md](05-runtime-config.md)
- **想理解训练流程？** → [06-training.md](06-training.md)
- **想评估模型？** → [07-evaluation.md](07-evaluation.md)
- **想做实时推理？** → [08-inference.md](08-inference.md)
- **想接入自定义输入源？** → [09-frame-source.md](09-frame-source.md)
- **想美化检测结果？** → [10-visualization.md](10-visualization.md)
