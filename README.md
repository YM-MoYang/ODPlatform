# ODPlatform

ODPlatform 是一个基于 YOLO 的目标检测开发平台，包含训练、评估、推理、桌面端和 Web 端。

## 项目结构

```text
apps/
├── platform/       # 数据处理、训练、评估、推理、可视化
├── desktop/        # PySide6 桌面客户端
├── web-frontend/   # 原生 HTML/CSS/JavaScript 前端
└── web-backend/    # FastAPI 图片推理服务
configs/             # 运行与数据集配置
docs/                # 架构和模块文档
models/              # 模型权重说明
scripts/             # 项目维护脚本
```

运行产物、数据集、日志和模型权重不会提交到 Git，详见 `.gitignore`。

## 环境

- Python 3.10+
- PyTorch
- Ultralytics
- OpenCV
- PySide6
- FastAPI

推荐使用独立的 Conda 环境：

```powershell
conda create -n odp_env python=3.10
conda activate odp_env
```

## 安装

在项目根目录执行：

```powershell
python -m pip install -e .\apps\platform
python -m pip install -e .\apps\desktop
python -m pip install -e .\apps\web-frontend
python -m pip install -e .\apps\web-backend
```

模型权重需要单独放入 `models/pretrained/`，详见 [models/README.md](models/README.md)。

## 初始化

```powershell
python -m odp_platform.cli.init_project
```

## 常用入口

### 真实图片推理

```powershell
python -m odp_platform.cli.infer_model `
  --source "path\to\image.jpg" `
  --model yolo26l.pt `
  --device 0 `
  --save `
  --no-show `
  --camera-motion fixed
```

结果默认输出到 `runs/detect_infer/`。

### Web 与 API

```powershell
python -m odp_web_backend
```

浏览器访问 `http://127.0.0.1:8000/`。FastAPI 文档位于
`http://127.0.0.1:8000/docs`。

### 桌面端

```powershell
python -m odp_desktop.app
```

## 数据与训练

原始数据集放在：

```text
data/raw/<dataset>/images/
data/raw/<dataset>/annotations/
```

支持 Pascal VOC、COCO 和 YOLO 标注：

```powershell
python -m odp_platform.cli.transform_data --dataset PKLot --format pascal_voc
python -m odp_platform.cli.validate_data --dataset PKLot
python -m odp_platform.cli.train_model --data PKLot --model yolo26n.pt --device 0
python -m odp_platform.cli.eval_model --weights best.pt --data PKLot
```

## 开发检查

```powershell
python -m pip check
python -m compileall apps
```

更多文档见 [docs/modules/README.md](docs/modules/README.md)。
