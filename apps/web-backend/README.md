# ODPlatform Web Backend

FastAPI 服务，为桌面端和 Web 前端提供 YOLO 单图推理接口。

## 启动

```bash
python -m pip install -e .
odp-web
```

服务默认监听 `http://127.0.0.1:8000`，并同时托管 Web 前端静态页面。

也可以直接运行：

```bash
python -m odp_web_backend
```

## 接口

### `POST /api/v1/infer/image`

`multipart/form-data` 参数：

- `image`：待检测图片
- `conf`：置信度阈值，默认 `0.25`
- `iou`：NMS IoU 阈值，默认 `0.7`
- `model`：模型文件名，默认 `yolo26l.pt`
- `taskType`：`vehicle` 或 `general`
- `sourceType`：图片、视频帧或摄像头帧来源标识
- `shotMode`：`fixed` 或 `mobile`

返回兼容 Web/桌面客户端的检测结果 JSON。

## 可用环境变量

- `ODP_WEB_HOST`：监听地址，默认 `127.0.0.1`
- `ODP_WEB_PORT`：监听端口，默认 `8000`
- `ODP_DEVICE`：推理设备，默认自动选择 CUDA，否则使用 CPU
- `ODP_IMGSZ`：推理尺寸，默认 `1280`
- `ODP_MAX_UPLOAD_MB`：最大上传大小，默认 `20`
