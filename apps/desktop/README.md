# ODPlatform Desktop（`apps/desktop`）

ODPlatform 的桌面端 GUI（Qt / PySide6）。本模块遵循 `apps-architecture.md` 的“**引擎—界面分离**”路线：  
桌面端专注于 **交互、可视化、任务编排**；推理能力可通过 **Mock** 演示或对接未来 `apps/web-backend`（FastAPI）。

## 功能一览

- 图像检测：单张图片推理，叠加检测框，可导出标注图
- 视频推理：本地视频抽帧推理（可配置推理间隔）
- 摄像头实时推理：摄像头抽帧推理（可配置推理间隔）
- 预览交互（专业桌面体验）：
  - 按住 `Ctrl`（Windows/Linux）或 `⌘`（macOS）+ 滚轮缩放（以鼠标为中心）
  - 左键拖拽平移
  - 重置缩放
- 设置与历史：
  - 后端地址、Mock 开关、超时、标签中英映射（JSON）
  - 本地历史记录（Qt `QSettings`）

## 目录结构

```
apps/desktop/
├── pyproject.toml
├── README.md
└── src/odp_desktop/
    ├── app.py                 # 程序入口（QApplication + MainWindow）
    ├── ui/
    │   ├── main_window.py     # 主窗口：侧边栏 + 页面栈
    │   └── style.py           # 深色专业风格 QSS
    ├── widgets/
    │   └── zoom_view.py       # 缩放/拖拽视图组件
    └── services/
        ├── detector.py        # Mock/HTTP 检测器（单帧推理）
        ├── stream_worker.py   # 视频/摄像头采集 + 抽帧推理线程
        ├── settings.py        # 设置持久化（QSettings）
        └── history.py         # 历史记录（QSettings）
```

## 安装与启动（推荐方式）

为什么不建议直接运行 `src/odp_desktop/app.py`？  
因为 `odp_desktop` 是一个包，直接运行文件会导致 Python 找不到包根目录，从而报错 `ModuleNotFoundError: No module named 'odp_desktop'`。

### 1）在 conda 环境中安装（可编辑模式）

在 `apps/desktop/` 目录下执行：

```bash
pip install -e .
```

> 如果你的环境强制要求，可改用：`pip install -e . --break-system-packages`

### 2）启动

启动命令（`pyproject.toml` 已注册脚本）：

```bash
odp-desktop
```

## 启动（不安装的方式）

在 `apps/desktop/src/` 目录下执行：

```bash
python -m odp_desktop.app
```

## IDE（PyCharm/VSCode）运行建议

如果希望点“运行”按钮启动：

- 运行目标：模块 `odp_desktop.app`
- Working Directory：设置为 `apps/desktop/src`
- 或把 `apps/desktop/src` 标记为 Sources Root（让 `odp_desktop` 可被 import）

## 后端对接（最小接口约定）

桌面端对视频/摄像头采用“抽帧 → 单图推理”的方式，因此后端只要先实现单图接口即可联通全部功能：

`POST /api/v1/infer/image`

`multipart/form-data`：

- `image`: 文件
- `conf`: float（可选）
- `iou`: float（可选）
- `model`: str（可选）

返回 JSON（像素坐标）：

```json
{
  "request_id": "20260615_xxx",
  "engine": "odp_platform",
  "elapsed_ms": 123,
  "image_width": 1920,
  "image_height": 1080,
  "detections": [
    { "label": "person", "score": 0.91, "box": [10, 20, 220, 460] }
  ]
}
```

在桌面端“设置”中填写 `baseUrl`（例如 `http://127.0.0.1:8000`）并关闭 Mock，即切换为真实后端推理。

### 与 web-backend 对齐的扩展字段

桌面端在请求中会额外携带（用于与你们已修改的 web-backend 对齐）：

- `sourceType`: `image` / `video` / `camera`
- `shotMode`: `fixed`（固定机位）/ `mobile`（运动机位）

其中 `shotMode` 可在“视频/实时推理”页面选择，视频和摄像头模式均适用。

## 后续建议（与架构文档一致）

- 当 `apps/web-backend` 落地后：建议补充视频离线任务接口与实时流接口，降低“抽帧 HTTP”方式的延迟与开销。
- 若追求更高性能：可进一步复用 `apps/platform/inference` 的 hooks / OutputSink，在桌面端以 Qt 渲染管线直接显示引擎输出。
