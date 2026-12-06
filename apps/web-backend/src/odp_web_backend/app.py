from __future__ import annotations

import os
import threading
import time
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO

from odp_platform.common.model_path import resolve_model_path
from odp_platform.common.paths import CHECKPOINTS_DIR, PRETRAINED_MODELS_DIR, ROOT_DIR


DEFAULT_MODEL = "yolo26l.pt"
DEFAULT_IMGSZ = int(os.getenv("ODP_IMGSZ", "1280"))
MAX_UPLOAD_BYTES = int(float(os.getenv("ODP_MAX_UPLOAD_MB", "20")) * 1024 * 1024)

VEHICLE_CLASS_NAMES = {"bicycle", "car", "motorcycle", "bus", "truck"}


class DetectionOut(BaseModel):
    label: str
    score: float
    box: list[float]
    class_id: int


class InferenceResponse(BaseModel):
    request_id: str
    engine: str
    elapsed_ms: int
    image_width: int
    image_height: int
    detections: list[DetectionOut]


app = FastAPI(title="ODPlatform Web Backend", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_inference_lock = threading.Lock()


def _default_device() -> str:
    configured = os.getenv("ODP_DEVICE", "").strip()
    if configured:
        return configured
    return "0" if torch.cuda.is_available() else "cpu"


def _resolve_model(model: str | None) -> Path:
    requested = (model or DEFAULT_MODEL).strip()
    if not requested:
        requested = DEFAULT_MODEL

    candidate = Path(requested)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if not resolved.is_relative_to(ROOT_DIR):
            raise HTTPException(status_code=400, detail="模型路径必须位于 ODPlatform 项目目录内")
    else:
        resolved = resolve_model_path(
            requested,
            search_dirs=[CHECKPOINTS_DIR, PRETRAINED_MODELS_DIR],
        ).resolve()

    if not resolved.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"模型不存在: {requested}。请使用 models/pretrained 中已有的 .pt 文件。",
        )
    return resolved


@lru_cache(maxsize=4)
def _load_model(model_path: str) -> YOLO:
    return YOLO(model_path, task="detect")


def _decode_image(raw: bytes) -> np.ndarray:
    if not raw:
        raise HTTPException(status_code=400, detail="上传图片为空")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"图片超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 限制",
        )

    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="图片无法解码，请上传 JPG/PNG/BMP/WebP 文件")
    return image


@app.get("/api/v1/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "cuda": torch.cuda.is_available(),
        "device": _default_device(),
        "default_model": DEFAULT_MODEL,
        "imgsz": DEFAULT_IMGSZ,
    }


@app.post("/api/v1/infer/image", response_model=InferenceResponse)
def infer_image(
    image: Annotated[UploadFile, File(description="待检测图片")],
    conf: Annotated[float, Form(ge=0.0, le=1.0)] = 0.25,
    iou: Annotated[float, Form(ge=0.0, le=1.0)] = 0.7,
    model: Annotated[str | None, Form()] = None,
    task_type: Annotated[str, Form(alias="taskType")] = "vehicle",
    source_type: Annotated[str, Form(alias="sourceType")] = "image",
    shot_mode: Annotated[str, Form(alias="shotMode")] = "fixed",
) -> InferenceResponse:
    del source_type, shot_mode  # Accepted for client compatibility; single-image inference is unchanged.

    model_path = _resolve_model(model)
    raw = image.file.read(MAX_UPLOAD_BYTES + 1)
    frame = _decode_image(raw)

    started = time.perf_counter()
    try:
        with _inference_lock:
            yolo_model = _load_model(str(model_path))
            names = yolo_model.names or {}
            classes = (
                [
                    int(class_id)
                    for class_id, name in names.items()
                    if str(name) in VEHICLE_CLASS_NAMES
                ]
                if task_type == "vehicle"
                else None
            )
            results = yolo_model(
                frame,
                conf=conf,
                iou=iou,
                imgsz=DEFAULT_IMGSZ,
                device=_default_device(),
                classes=classes,
                verbose=False,
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"YOLO 推理失败: {exc}") from exc

    result = results[0]
    names = result.names or names
    detections: list[DetectionOut] = []
    if result.boxes is not None:
        xyxy = result.boxes.xyxy.detach().cpu().numpy()
        confidences = result.boxes.conf.detach().cpu().numpy()
        class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
        for box, score, class_id in zip(xyxy, confidences, class_ids):
            detections.append(
                DetectionOut(
                    label=str(names.get(int(class_id), class_id)),
                    score=float(score),
                    box=[float(value) for value in box.tolist()],
                    class_id=int(class_id),
                )
            )

    height, width = frame.shape[:2]
    request_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    return InferenceResponse(
        request_id=request_id,
        engine="odp_platform",
        elapsed_ms=int((time.perf_counter() - started) * 1000),
        image_width=width,
        image_height=height,
        detections=detections,
    )


def _frontend_root() -> Path | None:
    try:
        import odp_web_frontend
    except ImportError:
        return None
    path = Path(odp_web_frontend.__file__).resolve().parent
    return path if (path / "index.html").is_file() else None


WEB_ROOT = _frontend_root()
if WEB_ROOT is not None:
    app.mount("/", StaticFiles(directory=WEB_ROOT, html=True), name="web-frontend")
