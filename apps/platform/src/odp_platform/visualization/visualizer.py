#!/usr/bin/env python
# @FileName  : visualizer.py
# @Author    : 雨霓同学
# @Project   : ODPlatform / visualization
# @Function  : BeautifyVisualizer 门面 — cv2 画框 + Pillow 画文本,中英文+圆角+标签映射
"""
美化可视化器。

职责: 美化绘制 YOLO 检测结果(支持中英文)。
适用: 需要圆角框 / 自定义字体 / 中文标签 / 标签映射的场景。

特点:
    - cv2 绘制智能圆角框(角落自适应)
    - Pillow 绘制文本(无 BGR↔RGB 颜色转换)
    - 文本尺寸启动期预计算,运行期 O(1) 查表
    - style 每次 draw() 传入,不同帧可不同样式
    - color_mapping 按类别名指定颜色
"""
from __future__ import annotations

import logging
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .core.data_types import Detection, DrawStyle, LegendEntry, from_ultralytics
from .core.draw_utils import LayoutCalculator, PlacementEngine, RoundedRect
from .core.labels import translate as _default_translate
from .core.renderers import PillowTextRenderer, Renderer
from .core.text_cache import TextSizeCache

logger = logging.getLogger(__name__)


class BeautifyVisualizer:
    """YOLO 检测结果美化可视化器。

    用例:
        # 基础
        viz = BeautifyVisualizer(labels=model.names)
        annotated = viz.draw(frame, detections)

        # 中文标签
        viz = BeautifyVisualizer(
            labels=model.names,
            label_mapping={"person":"人", "car":"车"},
        )
        annotated = viz.draw(frame, detections, use_label_mapping=True)

        # 自适应样式
        style = DrawStyle.from_image_size(720, 1280)
        annotated = viz.draw(frame, detections, style=style)
    """

    def __init__(
        self,
        labels: list[str],
        label_mapping: dict[str, str] | None = None,
        color_mapping: dict[str, tuple[int, int, int]] | None = None,
        default_color: tuple[int, int, int] = (0, 255, 0),
        font_path: str | None = None,
        font_sizes: tuple[int, ...] | None = None,
    ):
        """
        Args:
            labels: 标签列表(英文原始标签,如 YOLO 模型的 names)
            label_mapping: 标签映射字典(例如:{"person": "人员", "car": "汽车"})
            color_mapping: 颜色映射字典,键为原始标签,值为 BGR 颜色
            default_color: 默认颜色(BGR)
            font_path: 字体绝对路径;None 时使用模块内置字体
            font_sizes: 预计算的字号范围
        """
        self.label_mapping = label_mapping or {}
        self.color_mapping = color_mapping or {}
        self.default_color = default_color
        self._class_names = list(labels)

        # 对不在显式映射中的类别，自动用内置 labels.py 中英文字典补全
        for cn in self._class_names:
            if cn not in self.label_mapping:
                translated = _default_translate(cn)
                if translated != cn:  # translate() 在未找到时返回原名
                    self.label_mapping[cn] = translated

        # 最近一次 draw() 的各类别统计
        self._last_stats: dict[str, int] = {}
        self._last_stats_origin: dict[str, str] = {}  # 显示名 → 原始英文类名
        self._last_total: int = 0

        # 文本尺寸缓存
        self._size_cache = TextSizeCache(
            labels=list(labels),
            label_mapping=label_mapping,
            font_path=font_path,
            font_sizes=font_sizes,
        )

        # 渲染器
        self._renderer = PillowTextRenderer(cache=self._size_cache)

    # ── 属性 ────────────────────────────────────────────────
    @property
    def class_names(self) -> list[str]:
        return self._class_names

    @property
    def size_cache(self) -> TextSizeCache:
        return self._size_cache

    @property
    def renderer(self) -> Renderer:
        return self._renderer

    @property
    def last_stats(self) -> dict[str, int]:
        """最近一次 draw() 的各类别检测计数（按显示名分组）."""
        return dict(self._last_stats)

    @property
    def last_total(self) -> int:
        """最近一次 draw() 的检测总数."""
        return self._last_total

    # ── 主入口 ──────────────────────────────────────────────

    def draw(
        self,
        image: np.ndarray,
        detections: list[Detection],
        style: DrawStyle | None = None,
        use_label_mapping: bool = False,
        mode: Literal["full", "legend", "both"] = "full",
        legend_position: Literal[
            "top-left", "top-right", "bottom-left", "bottom-right"
        ] = "top-right",
    ) -> np.ndarray:
        """美化绘制检测结果。

        Args:
            image:           输入图像(BGR)
            detections:      检测结果列表
            style:           绘制样式(None 则根据图像尺寸自动生成)
            use_label_mapping: 是否使用标签映射
            mode:            绘制模式
                             - "full":   框 + 标签文字（默认，旧行为）
                             - "legend": 框 + 侧边图例面板（无标签文字，密集场景推荐）
                             - "both":   框 + 标签文字 + 图例面板
            legend_position: 图例面板位置（默认右上角）

        Returns:
            绘制后的图像(BGR)

        每次调用后可通过 last_stats / last_total 获取各类别统计::

            annotated = viz.draw(frame, detections, mode="legend")
            print(viz.last_stats)  # {"空车位": 12, "已占用": 47}
            print(viz.last_total)  # 59
        """
        h, w = image.shape[:2]
        style = style or DrawStyle.from_image_size(h, w)

        show_labels = mode in ("full", "both")
        show_legend = mode in ("legend", "both")

        # ── 统计各类别计数 ──
        self._count_detections(detections, use_label_mapping)

        # ── 无检测时也画图例（展示 0 计数）──
        if not detections:
            result = image.copy()
            if show_legend:
                self._draw_legend_panel(result, style, legend_position)
            return result

        result = image.copy()

        # ── 收集文本（仅 full / both 模式）──
        texts: list[tuple[str, tuple[int, int], tuple[int, int, int]]] = []

        for det in detections:
            x1, y1, x2, y2 = det.box
            color = self._get_color(det)

            # 标签文字
            display_label = (
                self.label_mapping.get(det.class_name, det.class_name)
                if use_label_mapping else det.class_name
            )

            if show_labels:
                label_text = f"{display_label} {det.confidence * 100:.1f}%"
                text_w, text_h = self._size_cache.get_size(display_label, style.font_size)
                text_size = (text_w, text_h)
                layout = LayoutCalculator.compute(det.box, text_size, (h, w), style)
                det_corners = LayoutCalculator.get_corners(layout, for_detection=True)
                label_corners = LayoutCalculator.get_corners(layout, for_detection=False)

                # 标签背景
                RoundedRect.filled(
                    result,
                    (layout.box[0], layout.box[1]),
                    (layout.box[2], layout.box[3]),
                    color, style.radius, label_corners,
                )
                texts.append((label_text, layout.text_pos, style.text_color))
            else:
                # legend 模式：只画框，四角全圆角
                det_corners = (True, True, True, True)

            # 检测框
            RoundedRect.bordered(
                result, (x1, y1), (x2, y2), color, style.line_width, style.radius, det_corners,
            )

        # 批量渲染文本
        if texts:
            result = self._renderer.render_texts(result, texts)

        # 图例面板
        if show_legend:
            self._draw_legend_panel(result, style, legend_position)

        return result

    def draw_from_ultralytics(
        self,
        image: np.ndarray,
        results,
        style: DrawStyle | None = None,
        use_label_mapping: bool = False,
        mode: Literal["full", "legend", "both"] = "full",
        legend_position: Literal[
            "top-left", "top-right", "bottom-left", "bottom-right"
        ] = "top-right",
    ) -> np.ndarray:
        """从 ultralytics Results 直接绘制。"""
        detections = from_ultralytics(results, self._class_names)
        return self.draw(
            image, detections, style, use_label_mapping,
            mode=mode, legend_position=legend_position,
        )

    @staticmethod
    def from_yolo_results(
        boxes, confidences, labels,
        color_mapping: dict[str, tuple[int, int, int]] | None = None,
        class_ids: list[int] | None = None,
    ) -> list[Detection]:
        """从 YOLO 推理结果创建 Detection 列表(兼容旧调用方)。

        Args:
            boxes: (N,4) xyxy 坐标
            confidences: (N,) 置信度
            labels: [str] 标签列表
            color_mapping: 可选颜色映射
            class_ids: 类别索引列表(None 时自动根据 labels 长度生成 0..N-1)
        """
        color_mapping = color_mapping or {}
        if class_ids is None:
            class_ids = list(range(len(labels)))
        return [
            Detection(
                x1=float(box[0]), y1=float(box[1]),
                x2=float(box[2]), y2=float(box[3]),
                class_name=str(label),
                confidence=float(conf),
                class_id=cid,
            )
            for box, conf, label, cid in zip(boxes, confidences, labels, class_ids, strict=False)
        ]

    # ── 内部：统计 ──────────────────────────────────────────

    def _count_detections(
        self, detections: list[Detection], use_label_mapping: bool,
    ) -> None:
        """按显示名统计各类别检测数，存入 _last_stats / _last_total.

        同时记录 显示名→原始英文名 的映射，供图例颜色查找。
        即使没有检测结果也会预填所有类别为 0，确保图例面板始终显示。
        """
        stats: dict[str, int] = {}
        origin: dict[str, str] = {}

        # 预填：所有已知类别计数为 0（确保空检测时图例仍显示）
        for cn in self._class_names:
            display = (
                self.label_mapping.get(cn, cn)
                if use_label_mapping else cn
            )
            stats[display] = 0
            origin[display] = cn

        for det in detections:
            display = (
                self.label_mapping.get(det.class_name, det.class_name)
                if use_label_mapping else det.class_name
            )
            stats[display] = stats.get(display, 0) + 1
            origin[display] = det.class_name
        self._last_stats = stats
        self._last_stats_origin = origin
        self._last_total = len(detections)

    # ── 内部：图例面板 ──────────────────────────────────────

    @staticmethod
    def _measure_text_width(text: str, font: "ImageFont.FreeTypeFont") -> int:
        """用 PIL 测量单行文本像素宽度."""
        tmp = Image.new("RGB", (1, 1))
        draw = ImageDraw.Draw(tmp)
        bbox = draw.textbbox((0, 0), text, font=font)
        return int(bbox[2] - bbox[0])

    def _draw_legend_panel(
        self,
        image: np.ndarray,
        style: DrawStyle,
        position: str = "top-right",
    ) -> None:
        """在图像上绘制半透明图例面板（原地修改）.

        面板内容：标题 + 各类颜色色块 + 类别名 + 计数 + 总计.
        """
        if not self._last_stats:
            return

        h, w = image.shape[:2]

        # ── 图例字体（基于图像尺寸独立计算，不受 text_scale 影响）──
        # 用图像短边的 0.025 作为基准字号（720p → 18px, 1080p → 27px），
        # 确保图例面板在中小分辨率下依然可读
        base_legend_fs = int(min(h, w) * 0.025)
        legend_fs = max(16, min(base_legend_fs, 36))
        title_fs = legend_fs + 4
        try:
            font = self._size_cache.get_font(legend_fs)
            title_font = self._size_cache.get_font(title_fs)
        except Exception:
            logger.debug("图例字体加载失败，跳过面板绘制", exc_info=True)
            return

        # ── 准备条目（按计数降序）──
        entries: list[LegendEntry] = []
        for display_name, count in sorted(
            self._last_stats.items(), key=lambda kv: -kv[1],
        ):
            # 用原始英文名查颜色（_last_stats_origin 保证一定有该 key）
            origin_name = self._last_stats_origin.get(display_name, display_name)
            color = self.color_mapping.get(origin_name, None) if self.color_mapping else None
            if color is None:
                # 按原始名在 _class_names 中的索引取固定色板颜色
                try:
                    idx = self._class_names.index(origin_name)
                except ValueError:
                    idx = len(entries)
                from .core.data_types import get_color
                color = get_color(idx)
            entries.append(LegendEntry(class_name=display_name, color=color, count=count))

        # ── 测量布局 ──
        pad = 18
        swatch = 18
        gap = 12
        row_h = legend_fs + 14
        title_text = "图例"

        # 各类别名最大宽度
        max_name_w = max(
            self._measure_text_width(e.class_name, font) for e in entries
        ) if entries else 60
        # 计数最大宽度
        max_count_w = max(
            self._measure_text_width(str(e.count), font) for e in entries
        ) if entries else 30
        # 总计行宽度
        total_text = f"总计: {self._last_total}"
        total_w = self._measure_text_width(total_text, title_font)
        title_w = self._measure_text_width(title_text, title_font)

        content_w = swatch + gap + max_name_w + 24 + max_count_w
        panel_w = pad + max(content_w, total_w, title_w) + pad
        title_h = title_fs + 6
        sep_h = 12  # 分隔线上下间距
        panel_h = (
            pad + title_h + 10
            + len(entries) * row_h
            + sep_h + row_h + pad
        )

        # ── 面板位置（钳位到画面内）──
        margin = 20
        positions = {
            "top-right":     (w - panel_w - margin, margin),
            "top-left":      (margin, margin),
            "bottom-right":  (w - panel_w - margin, h - panel_h - margin),
            "bottom-left":   (margin, h - panel_h - margin),
        }
        px, py = positions.get(position, positions["top-right"])
        px = max(0, min(px, w - panel_w))
        py = max(0, min(py, h - panel_h))

        # ── 半透明背景 ──
        overlay = image.copy()
        cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (35, 35, 35), -1)
        cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)
        # 边框
        cv2.rectangle(image, (px, py), (px + panel_w, py + panel_h), (70, 70, 70), 1)

        # ── 收集所有文本 ──
        texts: list[tuple[str, tuple[int, int], tuple[int, int, int]]] = []

        # 标题
        title_x = px + pad
        title_y = py + pad
        texts.append((title_text, (title_x, title_y), (230, 230, 230)))

        # 各类别行
        row_y = py + pad + title_h + 10
        for entry in entries:
            # 颜色色块（小圆角填充矩形）
            sx = px + pad
            sy = row_y + (row_h - swatch) // 2
            RoundedRect.filled(
                image, (sx, sy), (sx + swatch, sy + swatch),
                entry.color, 3, (True, True, True, True),
            )
            # 类别名
            name_x = sx + swatch + gap
            texts.append((entry.class_name, (name_x, row_y), (210, 210, 210)))
            # 计数（右对齐）
            count_text = str(entry.count)
            count_w = self._measure_text_width(count_text, font)
            count_x = px + panel_w - pad - count_w
            texts.append((count_text, (count_x, row_y), (210, 210, 210)))

            row_y += row_h

        # ── 分隔线 ──
        sep_y = row_y + sep_h // 2
        cv2.line(
            image,
            (px + pad, sep_y),
            (px + panel_w - pad, sep_y),
            (80, 80, 80), 1, cv2.LINE_AA,
        )

        # ── 总计行 ──
        total_y = sep_y + sep_h // 2 + 4
        texts.append((total_text, (px + pad, total_y), (230, 230, 230)))

        # ── 批量渲染 ──
        self._renderer.render_texts(image, texts)

    # ── 内部：颜色 ──────────────────────────────────────────

    def _get_color(self, det: Detection) -> tuple[int, int, int]:
        """获取检测结果的绘制颜色。

        优先级: color_mapping 里显式指定的颜色 > class_id 色板索引.
        关键: 只有类名确实在映射中才用映射色, 没找到则回退到 class_id 分色,
        避免所有未知类别都吃 default_color.
        """
        if self.color_mapping:
            color = self.color_mapping.get(det.class_name)
            if color is not None:
                return color
        from .core.data_types import get_color
        return get_color(det.class_id)


# ══════════════════════════════════════════════════════════════
#  别名(兼容旧 Visualizer API)
# ══════════════════════════════════════════════════════════════

class Visualizer(BeautifyVisualizer):
    """兼容旧 Visualizer API 的包装器。"""

    def __init__(
        self,
        class_names: list[str],
        style: DrawStyle | None = None,
        font_size: int = 22,
        max_labels: int = 50,
        collision_thresh: float = 0.2,
        label_padding_w: int = 10,
        label_padding_h: int = 4,
        label_map: dict[str, str] | None = None,
    ):
        super().__init__(
            labels=list(class_names),
            label_mapping=label_map,
            font_sizes=tuple(range(max(10, font_size - 4), font_size + 6, 2)),
        )
        self._style = style or DrawStyle(
            font_size=font_size, padding_x=label_padding_w, padding_y=label_padding_h,
        )
        self._engine = PlacementEngine(self._style, max_labels, collision_thresh)

    @property
    def style(self) -> DrawStyle:
        return self._style

    @property
    def layout(self) -> PlacementEngine:
        return self._engine

    @property
    def text_cache(self) -> TextSizeCache:
        return self._size_cache

    def draw(
        self, image: np.ndarray, detections: list[Detection],
        style: DrawStyle | None = None,
        mode: Literal["full", "legend", "both"] = "full",
        legend_position: Literal[
            "top-left", "top-right", "bottom-left", "bottom-right"
        ] = "top-right",
    ) -> np.ndarray:
        s = style or self._style
        h, w = image.shape[:2]

        show_labels = mode in ("full", "both")
        show_legend = mode in ("legend", "both")

        # ── 统计 ──
        self._count_detections(detections, use_label_mapping=False)

        # ── 无检测 ──
        if not detections:
            result = image.copy()
            if show_legend:
                self._draw_legend_panel(result, s, legend_position)
            return result

        # ── 碰撞检测（legend 模式下跳过标签碰撞，但仍需检测以获取颜色）──
        translated = self._translate_detections(detections)
        placements = self._engine.compute(translated, self._size_cache, (h, w))

        result = image.copy()
        texts: list[tuple[str, tuple[int, int], tuple[int, int, int]]] = []

        for p in placements:
            if show_labels and not p.should_draw:
                # full/both 模式：碰撞跳过
                # 框还是要画的（被碰撞的框也画，只是不写标签）
                x1, y1, x2, y2 = p.box_rect
                RoundedRect.bordered(
                    result, (x1, y1), (x2, y2),
                    p.color, s.line_width, s.radius, (True, True, True, True),
                )
                continue

            x1, y1, x2, y2 = p.box_rect

            if show_labels:
                det_corners = LayoutCalculator.get_corners(p.layout, for_detection=True)
                label_corners = LayoutCalculator.get_corners(p.layout, for_detection=False)
                lx1, ly1, lx2, ly2 = p.layout.box
                RoundedRect.filled(
                    result, (lx1, ly1), (lx2, ly2), p.color, s.radius, label_corners,
                )
                texts.append((p.label, p.layout.text_pos, s.text_color))
            else:
                det_corners = (True, True, True, True)

            RoundedRect.bordered(
                result, (x1, y1), (x2, y2), p.color, s.line_width, s.radius, det_corners,
            )

        if texts:
            result = self._renderer.render_texts(result, texts)

        if show_legend:
            self._draw_legend_panel(result, s, legend_position)

        return result

    def _translate_detections(self, detections: list[Detection]) -> list[Detection]:
        from .core.data_types import Detection as D
        translated = []
        for d in detections:
            cn = self.label_mapping.get(d.class_name, None) if self.label_mapping else None
            if cn is None:
                cn = _default_translate(d.class_name)
            if cn != d.class_name:
                translated.append(D(
                    x1=d.x1, y1=d.y1, x2=d.x2, y2=d.y2,
                    class_name=cn, confidence=d.confidence,
                    class_id=d.class_id, extra=d.extra,
                ))
            else:
                translated.append(d)
        return translated
