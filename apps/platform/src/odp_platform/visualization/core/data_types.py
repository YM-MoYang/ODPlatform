#!/usr/bin/env python
# @FileName  : data_types.py
# @Author    : 雨霓同学
# @Project   : ODPlatform / visualization
# @Function  : 可视化核心数据类型 — 与具体模型无关的中间表示
"""
可视化核心数据类型。

设计原则:
    Detection 是模型无关的中间表示 —— YOLO / RT-DETR / OpenCV DNN 的
    推理结果都先转成 Detection, visualizer 只认这一种格式。换模型只需
    改 from_xxx() 转换器,可视化代码完全不动。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
from ultralytics.engine.results import Results as UltralyticsResults

# ══════════════════════════════════════════════════════════════
#  颜色色板 — 20 种固定颜色,同类别同色
# ══════════════════════════════════════════════════════════════

_COLORS = [
    (0, 255, 0),     # 绿
    (255, 0, 0),     # 蓝
    (0, 0, 255),     # 红
    (255, 255, 0),   # 青
    (0, 255, 255),   # 黄
    (255, 0, 255),   # 品红
    (128, 255, 0),   # 黄绿
    (255, 128, 0),   # 天蓝
    (0, 128, 255),   # 橙
    (128, 0, 255),   # 紫
    (255, 255, 128), # 浅青
    (255, 128, 255), # 浅品
    (128, 255, 255), # 浅黄
    (0, 160, 160),   # 深青
    (160, 0, 160),   # 深品
    (160, 160, 0),   # 深黄
    (0, 80, 0),      # 深绿
    (80, 0, 0),      # 深蓝
    (0, 0, 80),      # 深红
    (200, 200, 200), # 浅灰
]


def get_color(index: int) -> tuple[int, int, int]:
    """按索引取固定颜色,同类别始终同色。"""
    return _COLORS[index % len(_COLORS)]


# ══════════════════════════════════════════════════════════════
#  检测结果
# ══════════════════════════════════════════════════════════════

@dataclass
class Detection:
    """单条检测结果(模型无关中间表示)。

    Attributes:
        x1, y1, x2, y2: 归一化或像素坐标(由上游约定,visualizer 按像素处理)
        class_name: 类别名称
        confidence: 置信度 [0, 1]
        class_id:   类别索引
        extra:      扩展字段(掩码 / 关键点等,具体格式由下游约定)
    """
    x1: float
    y1: float
    x2: float
    y2: float
    class_name: str
    confidence: float
    class_id: int = 0
    extra: dict | None = field(default_factory=dict)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def box(self) -> tuple[int, int, int, int]:
        """检测框坐标 (x1, y1, x2, y2),整数。"""
        return int(self.x1), int(self.y1), int(self.x2), int(self.y2)

    def to_int(self) -> tuple[int, int, int, int]:
        """转为整数坐标(等价于 box 属性)。"""
        return self.box


@dataclass
class FrameInput:
    """可视化输入 — 一帧图像 + 检测结果。

    Attributes:
        image: BGR 格式 ndarray(OpenCV 标准)
        detections: 本帧所有检测结果
        frame_index: 帧序号(可选)
        timestamp:   时间戳(可选)
    """
    image: np.ndarray
    detections: list[Detection]
    frame_index: int = 0
    timestamp: float = 0.0


# ══════════════════════════════════════════════════════════════
#  模型转换器
# ══════════════════════════════════════════════════════════════

def from_ultralytics(results: UltralyticsResults, class_names: list[str]) -> list[Detection]:
    """将 ultralytics Results 转换为 Detection 列表。

    Args:
        results: ultralytics 推理结果
        class_names: 类别名称列表(model.names)

    Returns:
        Detection 列表,按置信度降序排列
    """
    if results.boxes is None:
        return []

    detections = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}"
        detections.append(Detection(
            x1=float(box.xyxy[0][0]),
            y1=float(box.xyxy[0][1]),
            x2=float(box.xyxy[0][2]),
            y2=float(box.xyxy[0][3]),
            class_name=cls_name,
            confidence=float(box.conf[0]),
            class_id=cls_id,
        ))

    # 按置信度降序
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


# ══════════════════════════════════════════════════════════════
#  标签定位策略
# ══════════════════════════════════════════════════════════════

class LabelPosition(Enum):
    """标签相对于检测框的放置策略。"""
    ABOVE = auto()       # 框上方外侧(默认)
    INSIDE_TOP = auto()  # 框内顶部(画面顶部越界时)
    BELOW = auto()       # 框下方外侧


# ══════════════════════════════════════════════════════════════
#  绘制样式配置(Pydantic v2)
# ══════════════════════════════════════════════════════════════

class DrawStyle(BaseModel):
    """绘制样式配置 — 集中管理所有视觉参数。

    字段约束:
        - font_path=None 表示用模块内置字体
        - 数值字段全部带上下界,防止负 padding / 巨型字号
        - text_color 是 BGR 三元组,每个分量 0-255
        - extra="forbid":字段名拼错(如 padding_X)当场 raise
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        frozen=False,
    )

    font_path: str | None = Field(
        default=None,
        description="字体绝对路径;None 时由 TextCache 自动查找系统字体",
    )
    font_size: int = Field(default=26, gt=0, le=500, description="字号(像素)")
    line_width: int = Field(default=2, gt=0, le=50, description="检测框边框宽度")
    padding_x: int = Field(default=8, ge=0, le=500, description="标签内左右内边距")
    padding_y: int = Field(default=6, ge=0, le=500, description="标签内上下内边距")
    radius: int = Field(default=4, ge=0, le=500, description="标签/框圆角半径")
    text_color: tuple[int, int, int] = Field(
        default=(30, 30, 30),
        description="标签文字 BGR 颜色",
    )
    label_bg_alpha: int = Field(
        default=200, ge=0, le=255, description="标签背景透明度(0=全透明)"
    )
    box_fill_alpha: float = Field(
        default=0.12, ge=0.0, le=1.0, description="检测框填充透明度"
    )
    label_position: LabelPosition = Field(
        default=LabelPosition.ABOVE,
        description="标签默认放置策略",
    )

    @field_validator("text_color")
    @classmethod
    def _validate_color(cls, v: tuple[int, int, int]) -> tuple[int, int, int]:
        for c in v:
            if not isinstance(c, int) or not (0 <= c <= 255):
                raise ValueError(f"text_color 每个分量必须是 0-255 之间的整数,得到 {v}")
        return v

    @classmethod
    def from_image_size(
        cls,
        height: int,
        width: int,
        ref_dim: int = 720,
        base_font_size: int = 26,
        base_line_width: int = 2,
        base_padding_x: int = 8,
        base_padding_y: int = 6,
        base_radius: int = 4,
        **kwargs,
    ) -> DrawStyle:
        """根据图像尺寸自适应计算样式参数。

        透传 kwargs 给 cls(),允许调用方覆盖任意字段(如 text_color / label_bg_alpha)。
        如果 kwargs 中已包含某个自适应字段,优先使用调用方的显式覆盖值。
        """
        scale = min(height, width) / max(ref_dim, 1)

        # 从 kwargs 中弹出用户显式覆盖的字段, 避免传给 cls() 时与自适应值冲突
        font_size_override = kwargs.pop("font_size", None)
        line_width_override = kwargs.pop("line_width", None)
        padding_x_override = kwargs.pop("padding_x", None)
        padding_y_override = kwargs.pop("padding_y", None)
        radius_override = kwargs.pop("radius", None)

        # 自适应缩放
        font_size_adaptive = max(10, int(base_font_size * scale))
        line_width_adaptive = max(1, int(base_line_width * scale))
        padding_x_adaptive = max(4, int(base_padding_x * scale))
        padding_y_adaptive = max(3, int(base_padding_y * scale))
        radius_adaptive = max(2, int(base_radius * scale))

        # font_size 特殊处理: 如果传入的是纯小数 (< 1.0), 视为自适应值的缩放系数
        # 例如 infer_pipeline.yaml 中 text_scale: 0.6 → font_size=0.6 → 用 60% 的自适应字号
        def _resolve_font_size(override: object | None, adaptive: int) -> int:
            if override is None:
                return adaptive
            if isinstance(override, (int, float)):
                if override < 1.0:
                    return max(10, int(adaptive * float(override)))
                return int(override)
            return int(override)

        return cls(
            font_size=_resolve_font_size(font_size_override, font_size_adaptive),
            line_width=line_width_override
            if line_width_override is not None
            else line_width_adaptive,
            padding_x=padding_x_override
            if padding_x_override is not None
            else padding_x_adaptive,
            padding_y=padding_y_override
            if padding_y_override is not None
            else padding_y_adaptive,
            radius=radius_override
            if radius_override is not None
            else radius_adaptive,
            **kwargs,
        )


# ══════════════════════════════════════════════════════════════
#  标签布局结果(contrast 风格)
# ══════════════════════════════════════════════════════════════

@dataclass
class LegendEntry:
    """图例条目 — 一个类别的颜色+名称+计数.

    Attributes:
        class_name: 类别显示名（可能已被 label_mapping 翻译）
        color: BGR 颜色元组
        count: 本帧该类别的检测数
    """

    class_name: str
    color: tuple[int, int, int]
    count: int = 0


@dataclass
class LabelLayout:
    """标签布局计算结果 — LayoutCalculator 的内部输出。

    Attributes:
        box: 标签矩形 (x1, y1, x2, y2)
        text_pos: 文字左上角坐标 (x, y)
        position: 标签放置策略
        align_right: 标签是否右对齐(超出画面边界时)
        label_wider: 标签宽度是否超过检测框
    """
    box: tuple[int, int, int, int]
    text_pos: tuple[int, int]
    position: LabelPosition = LabelPosition.ABOVE
    align_right: bool = False
    label_wider: bool = False
