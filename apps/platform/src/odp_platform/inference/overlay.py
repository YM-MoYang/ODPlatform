#!/usr/bin/env python
# @FileName  : overlay.py
# @Project   : ODPlatform
# @Function  : 画面信息面板(HUD) + 多维帧率采集 — 实时/顺序引擎共用
"""推理画面信息叠加 + 帧率指标.

提供:
  - FPSCounter : 滑动窗口 FPS, 带瞬时值 (当前画面帧率)
  - Metrics    : 一次推理的多维帧率 (捕获/推理/渲染/loop) + 模型 speed 分解, 可快照
  - draw_hud   : 在画面左上角画一个半透明信息面板 (开关 show_info 控制)
  - draw_pause : 暂停时的居中提示层

帧率口径 (写论文/快照都用得上):
  - capture(捕获) : 帧源读帧的速率
  - infer(推理)   : 模型推理速率, 取自 ultralytics result.speed (纯模型, 不含读帧/绘制)
  - render(渲染)  : 美化绘制 (BeautifyVisualizer.draw) 的速率
  - loop(端到端)  : 整个主循环一帧的速率 (批级测量, 均摊到帧 — 反映真实吞吐)
  - current(当前) : loop 的瞬时值 (最近一个样本)

★ loop 测量纪律 (在 pipeline.py 的主循环里兑现, 详见阶段 7.9):
  - 测量点: 每批派发完时算一次 (batch_end - last_batch_end) / batch_size
  - 这个值 update batch_size 次填窗口
  - 不在"批内 for 每一帧"测 —— 会得到几微秒的污染值
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any


class FPSCounter:
    """滑动窗口 FPS (按每帧耗时 ms 估算), 同时保留最近一帧的瞬时值."""

    def __init__(self, window_size: int = 30) -> None:
        self._samples: deque[float] = deque(maxlen=window_size)
        self._last_ms: float = 0.0

    def update(self, ms: float) -> None:
        if ms > 0:
            self._samples.append(ms)
            self._last_ms = ms

    @property
    def fps(self) -> float:
        """滑动平均 FPS."""
        if not self._samples:
            return 0.0
        avg = sum(self._samples) / len(self._samples)
        return 1000.0 / avg if avg > 0 else 0.0

    @property
    def inst(self) -> float:
        """瞬时 FPS (最近一帧)."""
        return 1000.0 / self._last_ms if self._last_ms > 0 else 0.0

    @property
    def last_ms(self) -> float:
        """最近一帧耗时 (ms), 给 HUD 显示推理延迟用."""
        return self._last_ms


@dataclass
class Metrics:
    """一次推理的多维帧率 + 模型 speed 分解."""
    capture: FPSCounter = field(default_factory=FPSCounter)
    infer:   FPSCounter = field(default_factory=FPSCounter)
    render:  FPSCounter = field(default_factory=FPSCounter)
    loop:    FPSCounter = field(default_factory=FPSCounter)

    # ultralytics result.speed 累计 (ms), 用于平均出 preprocess/inference/postprocess
    _spp: float = 0.0
    _sinf: float = 0.0
    _spost: float = 0.0
    _sn: int = 0

    def add_speed(self, speed: dict | None) -> None:
        """喂入 ultralytics result.speed (单位 ms). 同时更新 infer 帧率."""
        if not speed:
            return
        self._spp += float(speed.get("preprocess", 0.0))
        self._sinf += float(speed.get("inference", 0.0))
        self._spost += float(speed.get("postprocess", 0.0))
        self._sn += 1
        if speed.get("inference"):
            self.infer.update(float(speed["inference"]))

    def speed_avg_ms(self) -> dict[str, float]:
        if not self._sn:
            return {}
        return {
            "preprocess":  round(self._spp / self._sn, 2),
            "inference":   round(self._sinf / self._sn, 2),
            "postprocess": round(self._spost / self._sn, 2),
        }

    def snapshot(self) -> dict[str, Any]:
        """给日志 / audit 快照用的纯数据 (论文里可直接引用)."""
        return {
            "capture_fps": round(self.capture.fps, 1),
            "infer_fps":   round(self.infer.fps, 1),
            "render_fps":  round(self.render.fps, 1),
            "loop_fps":    round(self.loop.fps, 1),
            "current_fps": round(self.loop.inst, 1),
            "speed_ms":    self.speed_avg_ms(),
        }


# ============================================================================
# 画面叠加
# ============================================================================
# 颜色统一 BGR
_C_LABEL = (200, 200, 200)
_C_CAPTURE = (0, 200, 255)     # 橙黄
_C_INFER = (0, 230, 0)         # 绿
_C_RENDER = (255, 120, 220)    # 粉紫
_C_LOOP = (255, 200, 0)        # 青蓝
_C_CURRENT = (255, 255, 255)   # 白
_C_OBJ = (120, 220, 255)


def draw_hud(
    frame,
    metrics: Metrics,
    *,
    n_dets: int = 0,
    recording: bool = False,
    show_info: bool = True,
    # ---- 增强信息 (全部可选, 不传就不画对应行) ----
    frame_index: int = 0,
    camera_width: int = 0,
    camera_height: int = 0,
    camera_fps: float = 0.0,
    display_width: int = 0,
    display_height: int = 0,
    zoom_factor: float = 1.0,
    parking_state: Any = None,
) -> None:
    """左上角半透明信息面板. show_info=False 则不画.

    直接在传入的 frame (已是绘制后的副本) 上原地叠加.

    新增信息行 (按需显示):
      - 推理延迟 (ms) 取自 metrics.infer.last_ms
      - 帧序号 (Frame #N)
      - 摄像头实际参数 (Camera: WxH @ fps)
      - 显示输出尺寸 (Display: WxH)
      - 变焦倍率 (Zoom: N.Nx, 仅 > 1.0 时显示)
    """
    import cv2

    if not show_info:
        return

    infer_ms = metrics.infer.last_ms

    # ---- 按需组装行 ----
    rows: list[tuple[str, str, tuple[int, int, int]]] = [
        ("Capture", f"{metrics.capture.fps:5.1f} FPS", _C_CAPTURE),
        ("Infer",   f"{metrics.infer.fps:5.1f} FPS  ({infer_ms:4.1f} ms)", _C_INFER),
        ("Render",  f"{metrics.render.fps:5.1f} FPS", _C_RENDER),
        ("Loop",    f"{metrics.loop.fps:5.1f} FPS", _C_LOOP),
        ("Objects", f"{n_dets}", _C_OBJ),
    ]
    if frame_index > 0:
        rows.append(("Frame", f"#{frame_index}", _C_LABEL))
    if camera_width > 0 and camera_height > 0:
        rows.append(("Camera", f"{camera_width}x{camera_height} @ {camera_fps:.0f}fps", _C_CAPTURE))
    if display_width > 0 and display_height > 0:
        rows.append(("Display", f"{display_width}x{display_height}", _C_LABEL))
    if zoom_factor > 1.0:
        rows.append(("Zoom", f"{zoom_factor:.1f}x", (0, 255, 255)))
    if parking_state is not None:
        rows.append(("Parking", f"occupied {parking_state.occupied_count}, free {parking_state.empty_count}", (0, 200, 255)))

    font = cv2.FONT_HERSHEY_SIMPLEX
    fs, th, lh = 0.5, 1, 22
    pad = 10
    label_w = 84
    panel_w = 300
    panel_h = pad * 2 + lh * len(rows)
    x0, y0 = 12, 12

    # 半透明深色面板
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    # 左侧彩色装饰条
    cv2.rectangle(frame, (x0, y0), (x0 + 4, y0 + panel_h), (0, 200, 255), -1)

    y = y0 + pad + 14
    for label, value, color in rows:
        cv2.putText(frame, label, (x0 + pad + 6, y), font, fs, _C_LABEL, th, cv2.LINE_AA)
        cv2.putText(frame, value, (x0 + pad + label_w, y), font, fs, color, th, cv2.LINE_AA)
        y += lh

    # 录制指示 (右上角红点 + REC)
    if recording:
        h, w = frame.shape[:2]
        cv2.circle(frame, (w - 70, 24), 7, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (w - 56, 30), font, 0.6, (0, 0, 255), 2, cv2.LINE_AA)


def draw_pause(frame) -> None:
    """暂停: 暗化全屏 + 居中 PAUSED + 提示."""
    import cv2
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    text, fscale, fth = "PAUSED", 1.8, 3
    (tw, tht), _ = cv2.getTextSize(text, font, fscale, fth)
    cx, cy = (w - tw) // 2, (h + tht) // 2
    cv2.putText(frame, text, (cx, cy), font, fscale, (255, 255, 255), fth, cv2.LINE_AA)

    hint = "Press SPACE to resume  |  Q / Esc to quit"
    (hw, _), _ = cv2.getTextSize(hint, font, 0.6, 1)
    cv2.putText(frame, hint, ((w - hw) // 2, cy + 44), font, 0.6, (210, 210, 210), 1, cv2.LINE_AA)


# legend_position → controls 面板位置的映射:
#   图例在哪边, 操作面板就去对侧, 避免重叠.
#   HUD 始终在左上角, 所以面板也避免去左上角.
_CONTROLS_POSITION_MAP: dict[str, str] = {
    "top-right":     "bottom-left",
    "top-left":      "bottom-right",
    "bottom-right":  "top-right",
    "bottom-left":   "top-right",
}


def _calc_controls_position(
    frame_w: int, frame_h: int,
    panel_w: int, panel_h: int,
    position: str,
    margin: int = 10,
) -> tuple[int, int]:
    """根据位置字符串计算面板左上角坐标 (px, py)."""
    if "right" in position:
        px = frame_w - panel_w - margin
    else:
        px = margin

    if "top" in position:
        py = margin
    else:
        py = frame_h - panel_h - margin

    # 钳位到画面内
    px = max(0, min(px, frame_w - panel_w))
    py = max(0, min(py, frame_h - panel_h))
    return px, py


def draw_controls_panel(frame, *, legend_position: str = "top-right") -> None:
    """半透明操作提示面板 — 帮助用户发现交互功能.

    自动根据图例面板位置选对侧放置, 避免与图例/HUD 重叠:
      - 图例 top-right → 面板 bottom-left
      - 图例 top-left  → 面板 bottom-right
      - 其他情况     → 面板 top-right

    在传入的 frame 上原地叠加, 应在 zoom 之后调用以免面板被放大裁切.
    """
    import cv2

    controls: list[tuple[str, str]] = [
        ("Mouse Scroll", "Zoom in/out"),
        ("Trackbar",    "Zoom slider"),
        ("Key [1]",     "Shrink window"),
        ("Key [2]",     "Enlarge window"),
        ("Key [Space]", "Pause / Resume"),
        ("Key [Q/Esc]", "Quit"),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    h, w = frame.shape[:2]
    panel_w, row_h = 260, 22
    pad = 10
    title_h = 30
    panel_h = title_h + row_h * len(controls) + pad

    target = _CONTROLS_POSITION_MAP.get(legend_position, "top-right")
    px, py = _calc_controls_position(w, h, panel_w, panel_h, target)

    # 半透明深色背景
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (40, 40, 40), -1)
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (100, 100, 100), 2)

    # 标题
    cv2.putText(overlay, "Controls", (px + 10, py + 22),
                font, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.line(overlay, (px + 10, py + 28), (px + panel_w - 10, py + 28), (100, 100, 100), 1)

    # 操作项
    for i, (label, desc) in enumerate(controls):
        cy = py + title_h + 8 + i * row_h
        cv2.putText(overlay, label, (px + 10, cy),
                    font, 0.45, (255, 200, 0), 1, cv2.LINE_AA)
        cv2.putText(overlay, desc, (px + 120, cy),
                    font, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
