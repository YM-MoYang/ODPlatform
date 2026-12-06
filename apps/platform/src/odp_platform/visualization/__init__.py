#!/usr/bin/env python
# @FileName  : __init__.py
# @Author    : 雨霓同学
# @Project   : ODPlatform / visualization
# @Function  : 可视化模块 — 检测结果美绘引擎
"""
visualization — 目标检测结果美化渲染引擎。

提供:
    - BeautifyVisualizer: cv2 画框 + Pillow 画文本,圆角+中文+标签映射
    - Visualizer: 兼容旧 API(含碰撞检测)
    - RoundedRect: OpenCV 圆角矩形(自适应角落)
    - LayoutCalculator: 三位置标签布局(ABOVE→INSIDE_TOP→BELOW)+右对齐
    - TextSizeCache: 多字号文本尺寸预计算 + assets/字体自动搜索
    - PillowTextRenderer: BGR 原生批量文本渲染(无颜色转换)

快速使用:
    from odp_platform.visualization import BeautifyVisualizer

    viz = BeautifyVisualizer(
        labels=model.names,
        label_mapping={"person":"人", "car":"车"},
    )
    annotated = viz.draw(frame, detections, use_label_mapping=True)

自适应样式:
    from odp_platform.visualization import DrawStyle

    style = DrawStyle.from_image_size(720, 1280)
    annotated = viz.draw(frame, detections, style=style)
"""
from __future__ import annotations

from .core.data_types import (
    Detection,
    DrawStyle,
    FrameInput,
    LabelLayout,
    LabelPosition,
    LegendEntry,
    from_ultralytics,
    get_color,
)
from .core.draw_utils import (
    LabelPlacement,
    LayoutCalculator,
    PlacementEngine,
    RoundedRect,
)
from .core.labels import (
    load_from_configs_dir,
    load_from_dataset_yaml,
    register,
    register_batch,
    translate,
)
from .core.renderers import (
    OpenCVRenderer,
    PillowTextRenderer,
    Renderer,
    create_renderer,
)
from .core.text_cache import TextSizeCache
from .visualizer import BeautifyVisualizer, Visualizer

__version__ = "2.0.0"
__author__ = "雨霓同学"

__all__ = [
    # 版本
    "__version__",
    "__author__",
    # 门面
    "BeautifyVisualizer",
    "Visualizer",
    # 数据类型
    "Detection",
    "DrawStyle",
    "FrameInput",
    "LabelLayout",
    "LabelPosition",
    "LegendEntry",
    "from_ultralytics",
    "get_color",
    # 文本缓存
    "TextSizeCache",
    # 中文标签映射
    "translate",
    "register",
    "register_batch",
    "load_from_dataset_yaml",
    "load_from_configs_dir",
    # 布局 + 圆角
    "LayoutCalculator",
    "PlacementEngine",
    "LabelPlacement",
    "RoundedRect",
    # 渲染器
    "Renderer",
    "PillowTextRenderer",
    "OpenCVRenderer",
    "create_renderer",
]
