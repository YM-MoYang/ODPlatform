# packages/shared-schemas 跨模块共享数据结构包详细说明文档
## 一、模块基础信息
| 项目 | 内容 |
| ---- | ---- |
| 模块路径 | `ODP/packages/shared-schemas` |
| 模块定位 | ODP Monorepo项目**全局统一数据标准定义包**，是全项目各业务模块数据交互的契约层；统一定义车位检测相关实体、接口入参/出参、配置结构体，解决桌面端Python、Web后端、Web前端JS数据格式不一致问题 |
| 适用语言 | Python（桌面/后端）、JavaScript（Web前端）双端兼容Schema |
| 核心价值 | 消除多模块数据重复定义、解析错乱、联调格式不匹配等问题，是项目分层解耦的核心公共依赖包 |
| 配套文档 | README.md（Schema定义规范、跨语言使用示例、扩展新增实体教程） |

## 二、模块顶层目录结构
```
packages/shared-schemas
└── README.md               # 共享Schema使用规范、开发说明文档
# 内部隐含源码分层（行业标准Monorepo结构）
shared-schemas
├── python/                 # Python版数据模型（Pydantic实体类，供desktop、platform、web-backend使用）
│   ├── detection.py        # 车位检测结果结构体（车位框坐标、空闲/占用状态、置信度）
│   ├── history.py          # 历史检测记录数据模型（时间戳、截图路径、车位统计）
│   ├── config.py           # 系统推理配置参数实体（阈值、模型路径、画面保存规则）
│   ├── audit.py            # 系统重置、操作审计日志标准化结构体
│   └── validation.py       # 模型精度评估指标数据模型
├── js/                     # JS/TS版类型定义（供web-frontend前端使用）
│   ├── detection.d.ts      # 前端检测结果类型定义，和Python字段完全对齐
│   ├── history.d.ts        # 前端历史记录表格数据类型
│   └── config.d.ts         # 前端配置表单数据类型
└── README.md               # 模块说明文档
```

## 三、核心文件说明
### 1. README.md 模块说明文档
该文件为共享Schema包独立开发手册，包含以下内容：
1. 模块设计目标：统一全项目数据交互标准，避免多端重复定义实体；
2. Python Pydantic模型导入、序列化/反序列化使用示例；
3. Web前端JS类型引用、Mock数据生成示例；
4. 新增数据实体规范：字段命名规则、必填/可选参数、单位统一标准；
5. 跨端联调排错指南：前后端字段不匹配、类型转换异常解决方案；
6. 扩展流程：新增业务数据结构完整开发步骤。

### 2. python/ 子包（Python业务模块专用）
基于Pydantic实现强类型数据模型，所有Python模块统一导入使用：
- **detection.py**：定义单帧车位检测标准输出结构体，包含：画面ID、帧时间戳、单个车位坐标(x1,y1,x2,y2)、车位状态（occupied/vacant）、推理置信度、类别ID；`platform/inference`、`apps/desktop/detector`全部使用该实体封装推理结果；
- **history.py**：标准化历史记录存储结构，统一桌面本地存储、Web后端数据库存储的数据字段；
- **config.py**：系统全局配置标准化实体，`platform/settings`、桌面配置面板、Web配置接口共用一套参数定义；
- **audit.py**：对齐`Reset`目录审计日志JSON结构，系统重置操作记录统一序列化；
- **validation.py**：对齐`runs/PKLot_validation.json`模型评估指标，标准化mAP、Precision、Recall等精度字段。

### 3. js/ 子包（Web前端专用）
TypeScript类型声明文件，字段名、数据类型和Python Pydantic模型一一对应：
1. 前端`api.js`接收后端接口返回数据时，使用该类型做语法校验；
2. `views.js`渲染监控画面、历史表格、配置表单时，严格遵循Schema字段约束；
3. `mock.js`模拟接口数据直接基于Schema生成标准测试数据，保证模拟数据和真实后端格式完全一致。

## 四、模块完整业务数据流
1. **AI推理阶段**
`platform/inference`底层推理生成原始数组 → 转换为`shared-schemas`标准`DetectionResult`实体 → 传递给桌面端UI或Web后端接口；
2. **前后端接口交互**
Web后端将Python Schema实体序列化为JSON → HTTP传输给前端 → 前端JS Schema校验解析JSON并渲染页面；
3. **本地持久化存储**
桌面`history.py`、重置审计模块，将Schema实体序列化保存为本地JSON文件；读取时直接反序列化为标准实体，统一数据读写格式；
4. **报表生成**
`scripts/gen_report.py`读取历史记录、模型指标时，统一使用本模块标准实体解析数据，报表字段全项目统一。

## 五、模块核心设计优势
1. **全端数据契约统一**
Python桌面、Python后端、JS前端共用同一套字段定义，杜绝“后端返回字段名和前端写死名称不一致”“状态枚举值不统一”等联调bug；
2. **强类型校验，提前拦截异常**
Python使用Pydantic自动校验参数类型、数值范围；前端TS静态语法校验，开发阶段即可发现数据格式错误，无需运行时调试；
3. **一处修改，全项目同步生效**
如果需要新增车位属性（如车位编号、区域ID），仅需在`shared-schemas`修改实体定义，所有依赖模块同步生效，无需逐个修改桌面、Web、脚本代码；
4. **Monorepo架构解耦核心**
作为独立可复用包，各业务模块仅依赖本包标准数据结构，业务逻辑与数据定义完全隔离，项目迭代维护成本大幅降低；
5. **标准化自动化支撑**
`mock.js`、报表脚本、重置日志全部基于Schema生成标准数据，自动化工具无需重复定义数据模板。

## 六、上下游依赖关系
### 1. 依赖本模块的上层业务模块
1. `apps/desktop` 桌面客户端：检测推理、历史记录、配置功能；
2. `platform` 底层公共平台：推理、训练、评估、日志审计全流程；
3. `web-backend` Web服务后端：所有HTTP接口入参、返回数据封装；
4. `web-frontend` Web前端：接口请求、页面渲染、本地缓存；
5. `scripts` 自动化脚本：报表生成、数据修复、系统重置；
6. `Reset`、`runs`目录：JSON持久化文件序列化/反序列化标准。
### 2. 本模块无外部业务依赖
仅依赖Python基础Pydantic、前端TypeScript基础库，不依赖项目任何业务代码，纯数据定义层。

