#!/usr/bin/env python
# @FileName  : __init__.py
# @Author    : 雨霓同学
# @Project   : ODPlatform / visualization
# @Function  : core 子包 — 数据类型 / 文本缓存 / 布局 / 渲染器
"""visualization.core — 可视化核心引擎。"""
from __future__ import annotations

from .data_types import (
    Detection,
    DrawStyle,
    FrameInput,
    LabelLayout,
    LabelPosition,
    from_ultralytics,
    get_color,
)
from .draw_utils import (
    LabelPlacement,
    LayoutCalculator,
    PlacementEngine,
    RoundedRect,
)
from .labels import (
    load_from_configs_dir,
    load_from_dataset_yaml,
    register,
    register_batch,
    translate,
)
from .renderers import (
    OpenCVRenderer,
    PillowTextRenderer,
    Renderer,
    create_renderer,
)
from .text_cache import TextSizeCache

__all__ = [
    # 数据
    "Detection",
    "DrawStyle",
    "FrameInput",
    "LabelLayout",
    "LabelPosition",
    "from_ultralytics",
    "get_color",
    # 文本
    "TextSizeCache",
    # 中文标签映射
    "translate",
    "register",
    "register_batch",
    "load_from_dataset_yaml",
    "load_from_configs_dir",
    # 布局 + 绘制
    "LayoutCalculator",
    "PlacementEngine",
    "LabelPlacement",
    "RoundedRect",
    # 渲染
    "Renderer",
    "PillowTextRenderer",
    "OpenCVRenderer",
    "create_renderer",
]
