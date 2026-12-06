# ODPlatform Web Frontend

本目录是 ODPlatform 的 Web 前端界面（静态站点、零构建），用于把 `apps/platform` 的目标检测能力以更易用的方式交付给用户。

当前前端支持：

- 图像检测（单张图片）
- 视频推理（本地视频文件抽帧推理）
- 摄像头实时推理（浏览器摄像头抽帧推理）
- 统一的缩放交互：整体显示缩放 + 局部缩放/拖拽查看
- Mock 兜底：在 `web-backend` 未落地时也能演示完整流程

## 快速开始（推荐）

完整前后端一键启动（后端 FastAPI + 前端静态文件）：

```bash
odp-web
```

浏览器访问：

```text
http://127.0.0.1:8000/
```

> `odp-web` 会同时启动推理 API 服务和前端界面（使用 `yolo26l.pt` 最佳本地模型）。

### 前端独立开发模式

如果只需要开发前端 UI（不启动推理后端），可以单独启动前端开发服务器：

```bash
odp-web-dev
# 或者
python dev_server.py
```

浏览器访问：

```text
http://127.0.0.1:5173/
```

> 独立前端默认处于 Mock 模式（无后端也能演示推理 UI 流程）。可在”设置”中填写后端地址切换到真实推理。

## 页面结构

侧边栏同级入口：

- 概览（`#/dashboard`）
- 图像检测（`#/detect`）
- 视频/实时推理（`#/stream`）：视频文件 + 摄像头实时（合并在同一页）
- 历史记录（`#/history`）
- 设置（`#/settings`）
- 关于（`#/about`）

## 使用说明

### 图像检测

1. 进入“图像检测”
2. 拖拽/选择图片
3. 调整参数（`conf`、`iou`、`model` 可选）
4. 点击“开始推理”
5. 可下载标注后的结果图

### 视频推理 / 摄像头实时推理

进入“视频/实时推理”后：

- 选择“视频文件”：导入本地视频并播放，按“检测间隔”抽帧推理
- 选择“摄像头实时”：点击“启动摄像头”，按“检测间隔”抽帧推理

> 摄像头访问通常要求页面运行在 `localhost` 或 HTTPS 环境下。

### 缩放与查看

图像检测与视频/摄像头页都支持：

- 局部缩放：放大/缩小画面内容
- 按住 `Ctrl/⌘` + 鼠标滚轮，在鼠标位置缩放
- 按住拖拽平移查看局部区域
- “重置”恢复到 100%

## 关闭与资源释放

- 页面右上角提供“关闭”按钮：会停止摄像头/推理任务，并尝试调用 `POST /__shutdown__` 关闭本地服务端（仅 `dev_server.py` 支持）。
- 当你直接关闭终端/服务时，页面会自动停止任务并弹出提示层，避免持续报错；浏览器可能会阻止脚本自动关闭页面，此时请手动关闭标签页。

## 后端对接（`apps/web-backend`）

### 当前最小可用接口（推荐先实现）

前端对视频/摄像头采用“抽帧 → 按单图接口推理”的方式，因此后端只要先实现单图接口即可联通全功能：

`POST /api/v1/infer/image`

`multipart/form-data`：

- `image`: 文件
- `conf`: float，0~1（可选）
- `iou`: float，0~1（可选）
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

在“设置”中填写 Web API 基地址（例如 `http://127.0.0.1:8000`），前端将自动拼接 `/api/v1/infer/image`。

### 可选增强（后续）

- `POST /api/v1/infer/video`：离线视频任务（进度、导出视频、结果文件）
- `WS /api/v1/infer/realtime` 或 `POST /api/v1/infer/frame`：低延迟实时推理

## 配置与数据存储

“设置”和“历史记录”均存储在浏览器本地（localStorage）：

- `baseUrl`：后端基地址
- `useMock`：是否强制使用 Mock（无后端也可演示）
- `timeoutMs`：请求超时
- `labelMapping`：标签中英映射（JSON 字符串，仅影响展示）

## 目录说明

```
apps/web-frontend/
├── dev_server.py           # 便捷入口 (python dev_server.py)
├── pyproject.toml
└── src/odp_web_frontend/   # Python 包（静态文件与服务器同目录）
    ├── __init__.py
    ├── _version.py
    ├── server.py            # 开发服务器
    ├── index.html           # 入口页面
    └── assets/
        ├── app.css          # UI 样式
        ├── app.js           # 路由、推理、渲染、缩放交互
        ├── views.js         # 各页面 HTML 模板
        ├── api.js           # 后端调用（或 Mock）封装
        ├── mock.js          # 无后端时的推理模拟
        ├── storage.js       # localStorage（设置/历史）
        ├── profiles.js      # 运行配置管理
        └── favicon.svg      # 网站图标
```

## 常见问题排查

1. 页面只有框架、内容区空白：打开浏览器控制台（F12），检查是否有 JS 模块语法错误或资源 404。
2. CSS 不生效：确认 `index.html` 与 `assets/` 文件夹同级，并通过静态服务器打开。
3. 摄像头不可用：请用 `http://127.0.0.1:5173/` 或 HTTPS 打开，不要用 `file://`。
