#!/usr/bin/env python
# @FileName  : draw_utils.py
# @Author    : 雨霓同学
# @Project   : ODPlatform / visualization
# @Function  : 绘制工具 — RoundedRect 圆角矩形 + LayoutCalculator 标签布局 + 碰撞检测
"""
绘制工具。

包含:
    - RoundedRect: 用 OpenCV 画圆角矩形(填充+边框),自适应角落
    - LayoutCalculator: 计算标签放置位置(ABOVE→INSIDE_TOP→BELOW)+右对齐+超宽处理
    - LabelPlacement: 碰撞检测后的最终布局结果
    - PlacementEngine: 排序+碰撞检测+钳位引擎
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .data_types import Detection, DrawStyle, LabelLayout, LabelPosition
from .text_cache import TextCache

# ══════════════════════════════════════════════════════════════
#  RoundedRect — OpenCV 圆角矩形
# ══════════════════════════════════════════════════════════════

class RoundedRect:
    """圆角矩形绘制工具(纯 cv2,任何 OpenCV 版本可用)。"""

    @staticmethod
    def filled(
        img: np.ndarray,
        pt1: tuple[int, int],
        pt2: tuple[int, int],
        color: tuple[int, int, int],
        radius: int,
        corners: tuple[bool, bool, bool, bool] = (True, True, True, True),
    ) -> None:
        """绘制填充圆角矩形(原地修改)。"""
        x1, y1 = pt1
        x2, y2 = pt2
        tl, tr, bl, br = corners

        # 顶部矩形
        cv2.rectangle(img,
            (x1 + (radius if tl else 0), y1),
            (x2 - (radius if tr else 0), y1 + radius), color, -1)
        # 底部矩形
        cv2.rectangle(img,
            (x1 + (radius if bl else 0), y2 - radius),
            (x2 - (radius if br else 0), y2), color, -1)
        # 中间矩形
        cv2.rectangle(img,
            (x1, y1 + (radius if tl or tr else 0)),
            (x2, y2 - (radius if bl or br else 0)), color, -1)
        # 四个圆角
        if tl:
            cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
        if tr:
            cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
        if bl:
            cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1, cv2.LINE_AA)
        if br:
            cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1, cv2.LINE_AA)

    @staticmethod
    def bordered(
        img: np.ndarray,
        pt1: tuple[int, int],
        pt2: tuple[int, int],
        color: tuple[int, int, int],
        thickness: int,
        radius: int,
        corners: tuple[bool, bool, bool, bool] = (True, True, True, True),
    ) -> None:
        """绘制边框圆角矩形(原地修改)。"""
        x1, y1 = pt1
        x2, y2 = pt2
        tl, tr, bl, br = corners

        # 4 条直线
        cv2.line(img, (x1 + (radius if tl else 0), y1), (x2 - (radius if tr else 0), y1),
                 color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + (radius if bl else 0), y2), (x2 - (radius if br else 0), y2),
                 color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + (radius if tl else 0)), (x1, y2 - (radius if bl else 0)),
                 color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + (radius if tr else 0)), (x2, y2 - (radius if br else 0)),
                 color, thickness, cv2.LINE_AA)

        # 4 段圆角弧
        if tl:
            cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius),
                        180, 0, 90, color, thickness, cv2.LINE_AA)
        if tr:
            cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius),
                        270, 0, 90, color, thickness, cv2.LINE_AA)
        if bl:
            cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius),
                        90, 0, 90, color, thickness, cv2.LINE_AA)
        if br:
            cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius),
                        0, 0, 90, color, thickness, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════
#  LayoutCalculator — 标签布局(contrast 风格)
# ══════════════════════════════════════════════════════════════

class LayoutCalculator:
    """标签布局计算器 — 计算标签放置位置、文本坐标、圆角配置。

    ABOVE(默认) → INSIDE_TOP(顶部越界) → BELOW(框太小放不下)。
    支持右对齐(标签超出画面右边界时自动翻到框右侧)。
    """

    @staticmethod
    def compute(
        det_box: tuple[int, int, int, int],
        text_size: tuple[int, int],
        img_size: tuple[int, int],
        style: DrawStyle,
    ) -> LabelLayout:
        """计算单个检测框的标签布局。

        Args:
            det_box: 检测框 (x1, y1, x2, y2)
            text_size: 文本 (width, height),不含 padding
            img_size: 图像 (height, width)
            style: 绘制样式
        """
        x1, y1, x2, y2 = det_box
        text_w, text_h = text_size
        img_h, img_w = img_size

        label_w = max(text_w + 2 * style.padding_x, 2 * style.radius)
        label_h = text_h + 2 * style.padding_y
        det_w = x2 - x1

        label_x1 = x1 - style.line_width // 2

        # ── 位置优先级: ABOVE → INSIDE_TOP → BELOW ──
        if y1 - label_h >= 0:
            position = LabelPosition.ABOVE
            label_y1 = y1 - label_h
            label_y2 = y1
        elif (y2 - y1) >= label_h + style.line_width * 2:
            position = LabelPosition.INSIDE_TOP
            label_y1 = y1 - style.line_width // 2
            label_y2 = y1 + label_h
        else:
            position = LabelPosition.BELOW
            label_y1 = y2 + style.line_width
            label_y2 = min(y2 + label_h + style.line_width, img_h)
            if label_y2 > img_h:
                label_y1 = img_h - label_h
                label_y2 = img_h

        label_x2 = label_x1 + label_w
        align_right = False

        # 右越界 → 翻到框右侧
        if label_x2 > img_w:
            align_right = True
            label_x1 = x2 + style.line_width // 2 - label_w
            label_x1 = max(0, label_x1)
            label_x2 = label_x1 + label_w

        # 文字居中
        text_x = label_x1 + (label_w - text_w) // 2
        text_y = label_y1 + (label_h - text_h) // 2

        return LabelLayout(
            box=(label_x1, label_y1, label_x2, label_y2),
            text_pos=(text_x, text_y),
            position=position,
            align_right=align_right,
            label_wider=label_w > det_w,
        )

    @staticmethod
    def get_corners(
        layout: LabelLayout,
        for_detection: bool = False,
    ) -> tuple[bool, bool, bool, bool]:
        """根据标签位置计算圆角配置(tl, tr, bl, br)。

        标签贴在框的哪一侧,那一侧重合处的角就不圆,视觉上连成一体。
        """
        pos = layout.position
        right = layout.align_right
        wider = layout.label_wider

        if for_detection:
            if pos == LabelPosition.ABOVE:
                return (not wider, False, True, True) if right else (False, not wider, True, True)
            elif pos == LabelPosition.BELOW:
                return (True, True, not wider, False) if right else (True, True, False, not wider)
            else:  # INSIDE_TOP
                return (False, False, True, True)
        else:
            if pos == LabelPosition.ABOVE:
                return (True, True, wider, False) if right else (True, True, False, wider)
            elif pos == LabelPosition.BELOW:
                return (not wider, False, True, True) if right else (False, not wider, True, True)
            else:
                return (True, True, wider, False) if right else (True, True, False, True)


# ══════════════════════════════════════════════════════════════
#  LabelPlacement + PlacementEngine — 碰撞检测(保留)
# ══════════════════════════════════════════════════════════════

@dataclass
class LabelPlacement:
    """碰撞检测后的最终布局结果。

    Attributes:
        detection: 对应的检测结果引用
        label: 最终要画的文字("空车位 0.95")
        layout: LayoutCalculator 输出的标签布局
        box_rect: 检测框矩形
        color: 颜色(BGR)
        should_draw: 是否应该绘制(False = 被碰撞跳过)
    """
    detection: Detection
    label: str
    layout: LabelLayout
    box_rect: tuple[int, int, int, int]
    color: tuple[int, int, int] = (0, 255, 0)
    should_draw: bool = True


class PlacementEngine:
    """标签碰撞检测引擎 — 排序 + 布局 + 碰撞 + 钳位。

    用法:
        engine = PlacementEngine(style, max_labels=50, collision_thresh=0.2)
        placements = engine.compute(detections, text_cache, frame_shape)
    """

    def __init__(
        self,
        style: DrawStyle | None = None,
        max_labels: int = 50,
        collision_thresh: float = 0.2,
    ):
        self._style = style or DrawStyle()
        self._max = max_labels
        self._threshold = collision_thresh

    @property
    def style(self) -> DrawStyle:
        return self._style

    @property
    def max_labels(self) -> int:
        return self._max

    @property
    def collision_threshold(self) -> float:
        return self._threshold

    def compute(
        self,
        detections: list[Detection],
        text_cache: TextCache,
        frame_shape: tuple[int, int],
    ) -> list[LabelPlacement]:
        """计算本帧所有标签的布局(含碰撞检测)。"""
        fh, fw = frame_shape
        drawn_rects: list[tuple[int, int, int, int]] = []
        placements: list[LabelPlacement] = []

        for det in detections:
            if len(placements) >= self._max:
                break

            placement = self._compute_one(det, text_cache, fh, fw, drawn_rects)
            placements.append(placement)

            if placement.should_draw:
                drawn_rects.append(placement.layout.box)

        return placements

    def _compute_one(
        self, det: Detection, cache: TextCache, fh: int, fw: int,
        drawn: list[tuple[int, int, int, int]],
    ) -> LabelPlacement:
        from .data_types import get_color

        label_text = cache.get_label_text(det.class_name, det.confidence)
        text_w, text_h = cache.get(det.class_name, det.confidence)
        # 去掉 padding 拿纯文本尺寸给 LayoutCalculator
        raw_text_size = (
            text_w - self._style.padding_x,
            text_h - self._style.padding_y,
        )

        layout = LayoutCalculator.compute(
            det.box, raw_text_size, (fh, fw), self._style,
        )

        color = get_color(det.class_id)
        should_draw = True
        if self._has_overlap(layout.box, drawn):
            should_draw = False

        return LabelPlacement(
            detection=det, label=label_text, layout=layout,
            box_rect=det.box, color=color, should_draw=should_draw,
        )

    def _has_overlap(
        self,
        rect: tuple[int, int, int, int],
        existing: list[tuple[int, int, int, int]],
    ) -> bool:
        ax1, ay1, ax2, ay2 = rect
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        if area_a <= 0:
            return False
        for bx1, by1, bx2, by2 in existing:
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            if iw * ih > area_a * self._threshold:
                return True
        return False
