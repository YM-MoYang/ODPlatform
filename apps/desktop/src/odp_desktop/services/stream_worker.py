from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from odp_desktop.services.detector import Detector, DetectResult


@dataclass
class StreamConfig:
    source: str  # file path or camera index string
    is_camera: bool
    interval_ms: int
    conf: float
    iou: float
    model: str | None
    source_type: str  # "video" | "camera"
    shot_mode: str  # "fixed" | "mobile"
    task_type: str  # "vehicle" | "general"


class StreamWorker(QThread):
    frameReady = Signal(object)  # np.ndarray(BGR)
    resultReady = Signal(object)  # DetectResult
    statusChanged = Signal(str)

    def __init__(self, detector: Detector, cfg: StreamConfig):
        super().__init__()
        self.detector = detector
        self.cfg = cfg
        self._stop = False
        self._infer = False
        self._paused = False
        self._last_infer_ms = 0
        self._last_frame: np.ndarray | None = None
        self._infer_error_streak = 0

    def request_stop(self) -> None:
        self._stop = True

    def set_infer(self, enabled: bool) -> None:
        self._infer = enabled
        if not enabled:
            self._infer_error_streak = 0

    def set_paused(self, paused: bool) -> None:
        # 仅对视频有效；摄像头不提供暂停
        if self.cfg.is_camera:
            self._paused = False
        else:
            self._paused = paused

    def last_frame(self) -> np.ndarray | None:
        return self._last_frame

    def run(self) -> None:
        src = int(self.cfg.source) if self.cfg.is_camera else self.cfg.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self.statusChanged.emit("无法打开输入源")
            return

        self.statusChanged.emit("输入源已就绪")
        self._last_infer_ms = int(time.time() * 1000)

        while not self._stop:
            if (not self.cfg.is_camera) and self._paused:
                # 暂停时保持最后一帧不变
                time.sleep(0.05)
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                if self.cfg.is_camera:
                    time.sleep(0.05)
                    continue
                break

            self._last_frame = frame
            self.frameReady.emit(frame)

            now = int(time.time() * 1000)
            if self._infer and (now - self._last_infer_ms) >= max(150, self.cfg.interval_ms):
                self._last_infer_ms = now
                try:
                    res: DetectResult = self.detector.detect_bgr(
                        frame_bgr=frame,
                        conf=self.cfg.conf,
                        iou=self.cfg.iou,
                        model=self.cfg.model,
                        extra={
                            "sourceType": self.cfg.source_type,
                            "shotMode": self.cfg.shot_mode,
                            "taskType": self.cfg.task_type,
                        },
                    )
                    self.resultReady.emit(res)
                    self.statusChanged.emit("推理进行中")
                    self._infer_error_streak = 0
                except Exception as e:
                    self._infer_error_streak += 1
                    self.statusChanged.emit(f"推理失败：{e}")
                    # 需求对齐（web-backend 已改）：当后端不可达/异常持续时，自动停止推理避免刷屏报错
                    if self._infer_error_streak >= 3:
                        self._infer = False
                        self.statusChanged.emit("推理已自动停止（连续失败）")

            # 限制 CPU 占用
            time.sleep(0.01)

        cap.release()
        self.statusChanged.emit("已停止")
