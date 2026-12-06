# platform 通用底层公共平台模块详细说明文档
## 一、模块基础信息
| 项目 | 内容 |
| ---- | ---- |
| 模块路径 | `ODP/platform` |
| 开发语言 | Python3.12 / Python3.14 |
| 模块定位 | ODP车位检测系统**全局底层公共基座**，全项目（桌面端、Web后端、自动化脚本、AI训练推理）统一依赖，提供标准化配置、日志、工具函数、数据处理、模型调度、数据集管理、流水线调度等通用能力，消除各业务模块重复开发 |
| 架构分层 | 配置目录、日志存储目录、核心源码src、单元测试tests |
| 对外依赖 | `packages/shared-schemas` 统一数据结构；`models`模型权重目录 |
| 被依赖方 | `apps/desktop`桌面客户端、`web-backend`Web服务、`scripts`自动化脚本 |

## 二、模块顶层目录整体结构
```
platform
├── configs/                # 全局YAML配置文件目录
├── logging/                # 全项目日志持久化存储目录
├── src/odp_platform/       # 平台全部底层核心业务源码（核心模块）
├── tests/                  # 平台底层能力单元测试、功能测试用例
├── pyproject.toml          # platform模块独立依赖、代码规范配置
└── README.md               # 平台模块使用、扩展、开发规范文档
```

### 顶层文件夹简述
1. **configs/**
    存储项目全局静态配置文件，采用YAML格式统一管理推理、训练、数据集相关参数，所有业务模块统一读取此处配置，统一参数标准。
    - `PKLot.yaml`：车位数据集PKLot专用参数配置
    - `plantdoc.yaml`：通用图像数据集基础配置模板
    - `toy_voc.yaml`：VOC格式测试数据集配置
    - `runtimes/infer_pipeline.yaml`：AI推理流水线全局配置（摄像头、视频流、推理阈值、输出保存规则）
    - `runtimes/infer.yaml`：基础推理默认参数配置
2. **logging/**
    存放全系统运行日志，所有模块日志统一输出至此目录，按运行时间戳生成`.log`日志文件，支持日志分级、轮转、归档，用于故障排查、运行审计。
3. **src/odp_platform/**
    平台核心源码包，按功能垂直拆分为多个子包，覆盖工具、配置、数据集、训练、推理、流水线、图像源、可视化等全底层能力，下文详细拆解。
4. **tests/**
    平台底层代码自动化测试集，包含YOLO推理、视频流读取、数据处理、流水线调度等功能测试脚本，保障底层工具类迭代无兼容性bug。

## 三、src/odp_platform 核心源码分层详解
```
src/odp_platform
├── cli/                    # 命令行工具入口（训练、推理、项目初始化、重置命令）
│   ├── eval_model.py       # 模型精度评估命令
│   ├── infer_model.py      # 离线推理命令
│   ├── init_project.py     # 项目一键初始化命令
│   ├── reset_project.py    # 系统重置、缓存清理命令
│   ├── train_model.py      # YOLO车位模型训练命令
│   ├── transform_data.py   # 数据集格式转换命令
│   └── validate_data.py    # 数据集合法性校验命令
├── common/                 # 全局通用工具包（全模块复用基础工具）
│   ├── config_log.py       # 日志全局初始化、配置加载
│   ├── constants.py        # 全项目硬编码常量（目录路径、默认阈值、文件后缀）
│   ├── log_rename.py       # 日志文件重命名、归档工具
│   ├── logging_utils.py    # 日志打印、分级输出工具
│   ├── model_path.py       # 模型权重路径统一解析工具
│   ├── paths.py            # 项目全局目录路径统一管理
│   ├── performance_utils.py # 性能测速工具（推理FPS、内存占用统计）
│   ├── result.py           # 检测结果标准化封装工具
│   ├── string_utils.py     # 字符串格式化、校验工具
│   ├── system_utils.py     # 系统操作工具（文件夹创建、进程管理、文件清理）
├── data_pipeline/          # 数据集处理流水线模块
│   ├── orchestrator.py     # 流水线调度器，串联数据集加载、拆分、转换、校验
│   ├── registry.py         # 数据集策略注册中心（解耦新增数据集格式）
│   ├── service.py          # 数据集操作基础服务类
│   ├── core/
│   │   ├── coco.py         # COCO数据集解析、转换工具
│   │   ├── pascal_voc.py   # VOC数据集解析、转换工具
│   │   └── yolo.py         # YOLO标注数据集读写工具
│   ├── split/              # 数据集划分策略
│   │   ├── manifest.py     # 数据集清单生成
│   │   ├── materializer.py # 数据集文件实例化加载
│   │   ├── splitter.py     # 数据集拆分基类
│   │   ├── strategy_registry.py # 划分策略注册
│   │   ├── yaml_writer.py  # 数据集配置导出工具
│   │   └── strategies/
│   │       ├── random_split.py      # 随机划分训练/验证集
│   │       └── stratified_split.py # 分层均衡划分（车位类别均衡）
├── data_validation/        # 数据集合法性校验模块（标注完整性、图像损坏校验）
├── evaluation/             # 模型评估指标计算模块
│   └── service.py          # 计算mAP、精确率、召回率、车位识别准确率
├── frame_source/           # 图像/视频流数据源统一抽象层
│   ├── factory.py          # 数据源工厂，统一创建摄像头/本地图片/视频读取实例
│   ├── core/
│   │   ├── base.py         # 数据源抽象基类
│   │   ├── camera.py       # USB/RTSP摄像头读取实现
│   │   ├── image.py        # 单张图片/图片文件夹读取实现
│   │   └── video.py        # 本地视频文件读取实现
├── inference/              # AI推理核心流水线模块
│   ├── hooks.py            # 推理生命周期钩子（推理前/推理后回调）
│   ├── overlay.py          # 图像标注绘制工具（车位框、状态文字渲染）
│   ├── parking.py          # 车位业务推理封装（区分空闲/占用车位）
│   ├── pipeline_config.py  # 推理流水线参数配置解析
│   ├── service.py          # 推理顶层服务，整合模型加载、帧推理、结果输出
│   └── sinks.py            # 推理结果持久化输出（保存截图、写入本地记录）
├── runtime_config/         # 运行时动态配置管理
│   ├── base.py             # 动态配置基类
│   ├── generator.py        # 默认配置自动生成工具
│   ├── infer.py            # 推理运行时配置
│   ├── loaders.py          # YAML配置加载解析器
│   ├── merger.py           # 多配置文件合并工具
│   ├── train.py            # 训练运行时配置
│   └── validate.py         # 配置参数合法性校验
├── training/               # YOLO车位模型训练底层封装
│   ├── archive.py          # 训练权重、日志归档工具
│   └── service.py          # 模型训练顶层服务，封装数据集加载、训练循环、权重保存
└── visualization/          # 可视化工具包（报表图表、检测结果绘图）
    └── core/
        └── visualizer.py   # 统计图表、检测结果可视化生成工具
```

## 四、各子包核心功能详细说明
### 4.1 cli 命令行工具包
平台提供全套无界面命令行能力，可独立执行训练、推理、初始化等操作，被`scripts`脚本、开发调试场景复用：
1. `init_project.py`：项目一键初始化，自动创建缓存、日志、模型目录，生成默认YAML配置；
2. `reset_project.py`：系统重置，清理推理缓存、历史记录、临时文件，同步在项目`Reset`目录生成审计日志；
3. `train_model.py`：命令行启动车位YOLO模型训练，自动加载数据集、读取训练配置；
4. `infer_model.py`：离线批量推理，批量处理本地视频/图片，输出带标注结果与统计报表；
5. `eval_model.py`：批量计算模型精度指标，输出验证指标至`runs`目录`validation.json`；
6. `transform_data.py`：数据集格式互转（YOLO↔COCO↔VOC）；
7. `validate_data.py`：批量校验数据集图像、标注文件是否损坏、缺失。

### 4.2 common 通用基础工具包
全项目最底层依赖，所有模块均可导入使用，统一标准化基础操作，避免重复造轮子：
1. **路径管理（paths.py / constants.py）**：统一管理项目所有固定目录（模型、日志、缓存、配置），修改路径仅需维护一处；
2. **日志体系（config_log.py / logging_utils.py）**：全局唯一日志初始化入口，统一日志格式、分级（INFO/WARN/ERROR）、文件轮转规则；
3. **系统工具（system_utils.py）**：文件夹创建删除、进程控制、文件拷贝、缓存清理；
4. **性能工具（performance_utils.py）**：统计推理FPS、内存、耗时，用于优化视频流流畅度；
5. **结果封装（result.py）**：将原始推理输出转换为`shared-schemas`标准车位检测结构体，统一数据格式。

### 4.3 data_pipeline 数据集流水线模块
专门处理车位检测数据集加载、转换、划分，支撑模型训练流程：
1. 支持COCO、VOC、YOLO三类主流标注格式互相转换；
2. 提供随机划分、分层均衡划分两种数据集拆分策略，分层划分保证训练/验证集车位样本分布一致；
3. `orchestrator.py`流水线调度器，串行执行「加载→校验→拆分→转换→导出」完整数据集流程；
4. 策略注册中心设计，后续新增自定义数据集格式无需改动核心逻辑，直接注册扩展。

### 4.4 frame_source 图像源抽象层
**解耦视频/图像读取逻辑**，桌面端、Web后端推理统一调用该层，支持多数据源无缝切换：
1. 抽象基类统一接口：`read_frame()`、`start()`、`stop()`，摄像头、视频、图片文件夹共用同一套调用逻辑；
2. 工厂模式`factory.py`：输入数据源类型自动生成对应读取实例；
3. 支持USB本地摄像头、RTSP网络摄像头、本地MP4视频、单张图片、图片文件夹五种输入源。

### 4.5 inference AI推理流水线模块
项目AI检测核心底层能力，桌面端`detector.py`、Web后端推理接口均基于此封装：
1. `service.py`顶层推理服务：统一加载YOLO模型、接收图像帧、输出标准化车位识别结果；
2. `overlay.py`：自动在原图绘制车位矩形框、标注「空闲/占用」文字；
3. `parking.py`车位业务封装：基于原始检测框判断车位占用状态，过滤无效检测框；
4. `hooks.py`推理钩子：可自定义推理前预处理、推理后结果过滤逻辑；
5. `sinks.py`结果持久化：自动保存推理截图、结构化检测记录至本地。

### 4.6 runtime_config 动态运行配置
实现静态YAML配置 + 运行时动态参数合并，支持程序启动后修改推理阈值、画面保存规则：
1. 自动合并`configs/`静态文件与运行时传入参数；
2. 提供配置合法性校验，拦截错误阈值、非法路径参数；
3. 区分训练配置、推理配置两套独立参数体系，互不干扰。

### 4.7 training & evaluation 训练与模型评估
1. `training/service.py`：封装YOLO模型完整训练流程，自动读取划分好的数据集、保存训练权重至`models/checkpoints/detect`；
2. `evaluation/service.py`：读取模型预测结果与真实标注，计算车位检测mAP、精确率、召回率，输出评估指标文件至`runs`目录。

### 4.8 visualization 可视化工具
读取检测历史、模型评估指标，生成统计图表，供`scripts/gen_report.py`报表脚本调用，输出可视化检测报表。

## 五、模块核心设计优势
1. **全项目统一复用**：桌面端、Web后端、脚本、训练代码全部复用platform能力，一套底层逻辑统一维护；
2. **分层解耦、易扩展**：数据源、数据集、推理、配置均采用抽象基类+注册中心模式，新增摄像头类型、数据集格式、推理模型无需修改核心代码；
3. **标准化约束**：日志、文件路径、检测结果、配置格式全项目统一规范，减少多模块联调格式不一致问题；
4. **命令行+代码双接口**：既支持代码内导入调用，也支持独立命令行执行，适配开发、测试、运维多场景；
5. **完整配套测试**：tests目录覆盖底层核心能力，迭代修改底层工具可自动化验证，降低bug风险。

## 六、模块上下游依赖关系
### 1. 内部依赖（platform内部包依赖顺序）
`common通用工具` → `frame_source数据源` / `runtime_config配置` → `data_pipeline数据集` / `inference推理` / `training训练` / `evaluation评估`
### 2. 外部依赖（本模块依赖其他仓库包）
- `packages/shared-schemas`：标准车位检测数据结构体；
- `models`：YOLO预训练/微调权重文件目录；
### 3. 被上层业务模块依赖
1. `apps/desktop`：桌面端detector、stream_worker、settings全部调用platform推理、日志、路径工具；
2. `web-backend`：Web远程推理API复用inference、frame_source能力；
3. `scripts`：报表、初始化、重置脚本调用cli命令行工具；
4. 模型训练脚本：依赖data_pipeline、training、evaluation整套数据集训练流水线。

