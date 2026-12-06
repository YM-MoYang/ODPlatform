from __future__ import annotations

import io
import random
import time
from dataclasses import dataclass

import cv2
import numpy as np
import requests


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1,y1,x2,y2 in pixels


@dataclass
class DetectResult:
    request_id: str
    engine: str
    elapsed_ms: int
    image_width: int
    image_height: int
    detections: list[Detection]


class Detector:
    def detect_bgr(
        self,
        frame_bgr: np.ndarray,
        conf: float,
        iou: float,
        model: str | None,
        extra: dict[str, str] | None = None,
    ) -> DetectResult:
        raise NotImplementedError


class MockDetector(Detector):
    LABELS = ["person", "car", "bus", "dog", "cat", "bicycle", "motorcycle"]

    def detect_bgr(
        self,
        frame_bgr: np.ndarray,
        conf: float,
        iou: float,
        model: str | None,
        extra: dict[str, str] | None = None,
    ) -> DetectResult:
        h, w = frame_bgr.shape[:2]
        n = random.randint(2, 6)
        dets: list[Detection] = []
        for i in range(n):
            bw = random.uniform(w * 0.12, w * 0.42)
            bh = random.uniform(h * 0.12, h * 0.42)
            x1 = random.uniform(0, max(1, w - bw))
            y1 = random.uniform(0, max(1, h - bh))
            x2 = x1 + bw
            y2 = y1 + bh
            score = min(0.98, max(0.05, random.uniform(conf + 0.05, 0.98)))
            dets.append(Detection(label=random.choice(self.LABELS), score=score, box=(x1, y1, x2, y2)))

        # 模拟耗时
        t0 = time.time()
        time.sleep(random.uniform(0.25, 0.55))
        elapsed = int((time.time() - t0) * 1000)
        return DetectResult(
            request_id=f"mock_{random.randint(100000, 999999)}",
            engine="mock",
            elapsed_ms=elapsed,
            image_width=w,
            image_height=h,
            detections=dets,
        )


class HttpDetector(Detector):
    def __init__(self, base_url: str, timeout_ms: int = 20000):
        self.base_url = base_url.rstrip("/")
        self.timeout_ms = timeout_ms

    def detect_bgr(
        self,
        frame_bgr: np.ndarray,
        conf: float,
        iou: float,
        model: str | None,
        extra: dict[str, str] | None = None,
    ) -> DetectResult:
        h, w = frame_bgr.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError("图像编码失败")

        url = f"{self.base_url}/api/v1/infer/image"
        files = {"image": ("frame.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")}
        data = {"conf": str(conf), "iou": str(iou)}
        if model:
            data["model"] = model
        if extra:
            for k, v in extra.items():
                if v is None or str(v).strip() == "":
                    continue
                data[str(k)] = str(v)

        t0 = time.time()
        r = requests.post(url, files=files, data=data, timeout=self.timeout_ms / 1000.0)
        if r.status_code != 200:
            raise RuntimeError(f"接口错误：HTTP {r.status_code} - {r.text[:180]}")
        j = r.json()
        elapsed = int((time.time() - t0) * 1000)

        dets: list[Detection] = []
        for d in j.get("detections", []) or []:
            box = d.get("box", d.get("bbox"))
            if not box or len(box) < 4:
                continue
            dets.append(Detection(label=str(d.get("label", "")), score=float(d.get("score", 0)), box=tuple(box[:4])))

        return DetectResult(
            request_id=str(j.get("request_id", "")),
            engine=str(j.get("engine", "backend")),
            elapsed_ms=int(j.get("elapsed_ms", elapsed)),
            image_width=int(j.get("image_width", w)),
            image_height=int(j.get("image_height", h)),
            detections=dets,
        )


def build_detector(*, base_url: str, use_mock: bool, timeout_ms: int) -> Detector:
    if use_mock or not base_url.strip():
        return MockDetector()
    return HttpDetector(base_url=base_url.strip(), timeout_ms=timeout_ms)
