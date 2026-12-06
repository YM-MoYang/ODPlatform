#!/usr/bin/env python
# @FileName  : renderers.py
# @Author    : 雨霓同学
# @Project   : ODPlatform / visualization
# @Function  : 渲染器 — Pillow 批量文本(BGR 原生) + OpenCV 回退
"""
渲染器。

特点:
    - PillowTextRenderer: 全帧批量渲染,不做 BGR↔RGB 颜色转换(框由 cv2 画,文本由 Pillow 画)
    - OpenCVRenderer: cv2.putText 回退(无中文,但不需要 Pillow)
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data_types import DrawStyle
from .draw_utils import LabelPlacement, LayoutCalculator, RoundedRect
from .text_cache import TextSizeCache, _resolve_font_path

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
#  抽象接口
# ══════════════════════════════════════════════════════════════

class Renderer(ABC):
    def __init__(self, style: DrawStyle | None = None):
        self._style = style or DrawStyle()

    @property
    def style(self) -> DrawStyle:
        return self._style

    @abstractmethod
    def draw_box(self, image: np.ndarray, rect: tuple, color: tuple,
                 corners: tuple[bool, bool, bool, bool] = (True, True, True, True)) -> None: ...

    @abstractmethod
    def draw_label(self, image: np.ndarray, rect: tuple, color: tuple,
                   corners: tuple[bool, bool, bool, bool] = (True, True, True, True)) -> None: ...

    @abstractmethod
    def render_texts(self, image: np.ndarray,
                     texts: list[tuple[str, tuple[int, int], tuple[int, int, int]]]) -> np.ndarray: ...

    def draw_placement(self, image: np.ndarray, p: LabelPlacement) -> None:
        """从 LabelPlacement 一站式绘制检测框+标签。"""
        det_corners = LayoutCalculator.get_corners(p.layout, for_detection=True)
        label_corners = LayoutCalculator.get_corners(p.layout, for_detection=False)

        self.draw_box(image, p.box_rect, p.color, det_corners)
        self.draw_label(image, p.layout.box, p.color, label_corners)
        # 文本暂不在此绘制,统一走 render_texts 批量


# ══════════════════════════════════════════════════════════════
#  PillowTextRenderer — BGR 原生批量文本
# ══════════════════════════════════════════════════════════════

class PillowTextRenderer(Renderer):
    """Pillow 文本渲染器(BGR 进 BGR 出,支持中文,支持批量)。"""

    def __init__(self, cache: TextSizeCache | None = None, style: DrawStyle | None = None):
        super().__init__(style)
        self._cache = cache
        self._fallback_warned = False

    def set_cache(self, cache: TextSizeCache) -> None:
        self._cache = cache

    # ── 检测框 + 标签背景(用 RoundedRect) ──
    def draw_box(self, image: np.ndarray, rect: tuple, color: tuple,
                 corners: tuple[bool, bool, bool, bool] = (True, True, True, True)) -> None:
        x1, y1, x2, y2 = rect
        s = self._style
        if s.box_fill_alpha > 0:
            overlay = image.copy()
            RoundedRect.filled(overlay, (x1, y1), (x2, y2), color, s.radius)
            cv2.addWeighted(overlay, s.box_fill_alpha, image, 1.0 - s.box_fill_alpha, 0, image)
        RoundedRect.bordered(image, (x1, y1), (x2, y2), color, s.line_width, s.radius, corners)

    def draw_label(self, image: np.ndarray, rect: tuple, color: tuple,
                   corners: tuple[bool, bool, bool, bool] = (True, True, True, True)) -> None:
        lx1, ly1, lx2, ly2 = rect
        RoundedRect.filled(image, (lx1, ly1), (lx2, ly2), color, self._style.radius, corners)

    # ── 批量文本渲染(BGR 原生,无颜色转换!) ──
    def render_texts(
        self, image: np.ndarray,
        texts: list[tuple[str, tuple[int, int], tuple[int, int, int]]],
    ) -> np.ndarray:
        """批量渲染文本(不做 BGR↔RGB 转换)。

        Args:
            image: BGR 图像(会被原地修改)
            texts: [(text, (x, y), (b, g, r)), ...] — 注意:颜色是 BGR 形式传入

        Returns:
            原地修改后的 BGR 图像
        """
        if not texts:
            return image

        # Pillow 直接画在 ndarray 上,不转换颜色通道
        pil_img = Image.fromarray(image)
        draw = ImageDraw.Draw(pil_img)
        font = self._get_font()

        for text, pos, color in texts:
            draw.text(pos, text, font=font, fill=color)

        # np.array 不拷贝内存,直接写回
        result = np.array(pil_img)
        image[:, :, :] = result
        return image

    def render_texts_batch(
        self, image: np.ndarray, placements: list[LabelPlacement],
    ) -> np.ndarray:
        """从 placements 提取文本并批量渲染。"""
        texts = [
            (p.label, p.layout.text_pos, self._style.text_color)
            for p in placements if p.should_draw
        ]
        return self.render_texts(image, texts)

    def get_text_size(self, text: str, font_size: int | None = None) -> tuple[int, int]:
        if self._cache is not None:
            sz = font_size or self._style.font_size
            parts = text.rsplit(" ", 1)
            if len(parts) == 2:
                return self._cache.get_size(parts[0], sz)
        font = self._get_font(font_size)
        bbox = font.getbbox(text)
        return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])

    def _get_font(self, size: int | None = None) -> ImageFont.FreeTypeFont:
        sz = size or self._style.font_size
        if self._cache is not None:
            return self._cache.get_font(sz)

        font_path = _resolve_font_path(self._style.font_path)
        try:
            return ImageFont.truetype(font_path, sz)
        except OSError as e:
            if not self._fallback_warned:
                logger.warning(f"字体 '{font_path}' 加载失败({e}),已回退到 PIL 默认 bitmap 字体。")
                self._fallback_warned = True
            return ImageFont.load_default()


# ══════════════════════════════════════════════════════════════
#  OpenCV 回退渲染器(无中文,但不需要 Pillow)
# ══════════════════════════════════════════════════════════════

class OpenCVRenderer(Renderer):
    """OpenCV 回退渲染器 — 不支持中文,仅 ASCII。"""

    def draw_box(self, image: np.ndarray, rect: tuple, color: tuple,
                 corners: tuple[bool, bool, bool, bool] = (True, True, True, True)) -> None:
        x1, y1, x2, y2 = rect
        s = self._style
        if s.box_fill_alpha > 0:
            overlay = image.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, s.box_fill_alpha, image, 1.0 - s.box_fill_alpha, 0, image)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, s.line_width)

    def draw_label(self, image: np.ndarray, rect: tuple, color: tuple,
                   corners: tuple[bool, bool, bool, bool] = (True, True, True, True)) -> None:
        lx1, ly1, lx2, ly2 = rect
        cv2.rectangle(image, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.rectangle(image, (lx1, ly1), (lx2, ly2), (255, 255, 255), 1)

    def render_texts(
        self, image: np.ndarray,
        texts: list[tuple[str, tuple[int, int], tuple[int, int, int]]],
    ) -> np.ndarray:
        s = self._style
        for text, (x, y), color in texts:
            cv2.putText(image, text, (x + s.padding_x // 2, y + s.padding_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        return image


# ══════════════════════════════════════════════════════════════
#  工厂
# ══════════════════════════════════════════════════════════════

def create_renderer(cache: TextSizeCache | None = None,
                    style: DrawStyle | None = None) -> Renderer:
    return PillowTextRenderer(cache, style)
