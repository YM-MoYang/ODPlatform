#!/usr/bin/env python
# @FileName  : text_cache.py
# @Author    : 雨霓同学
# @Project   : ODPlatform / visualization
# @Function  : 文本尺寸预计算缓存 — 多字号 + assets/ 内置字体 + 系统递归搜索
"""
文本尺寸预计算缓存。

设计:
    - 初始化时一次性计算所有 (label, font_size) 组合
    - 运行时 O(1) 查表
    - font_path=None 自动解析到模块内置 fonts/ 目录
    - 找不到字体时显式 warning + 回退到 PIL 默认字体
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# 模块内置字体目录(整包拷走后依然有效)
_FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"
_DEFAULT_FONT_NAME = "LXGWWenKai-Bold"
_FONT_EXTENSIONS = (".ttf", ".otf", ".ttc")


# ══════════════════════════════════════════════════════════════
#  字体搜索
# ══════════════════════════════════════════════════════════════

def _iter_system_font_dirs() -> list[Path]:
    """按操作系统返回存在的系统字体目录。"""
    dirs: list[Path] = []
    if sys.platform.startswith("win"):
        win = os.environ.get("WINDIR", r"C:\Windows")
        dirs.append(Path(win) / "Fonts")
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Microsoft" / "Windows" / "Fonts")
    elif sys.platform == "darwin":
        dirs += [
            Path("/System/Library/Fonts"),
            Path("/Library/Fonts"),
            Path.home() / "Library" / "Fonts",
        ]
    else:
        dirs += [
            Path("/usr/share/fonts"),
            Path("/usr/local/share/fonts"),
            Path.home() / ".fonts",
            Path.home() / ".local" / "share" / "fonts",
        ]
    return [d for d in dirs if d.is_dir()]


def _match_font_in_dir(directory: Path, name: str, recursive: bool) -> str | None:
    """在 directory 中按文件名查字体(大小写不敏感)。"""
    has_ext = Path(name).suffix.lower() in _FONT_EXTENSIONS
    if not recursive:
        if has_ext:
            cand = directory / name
            return str(cand) if cand.is_file() else None
        for ext in _FONT_EXTENSIONS:
            cand = directory / f"{name}{ext}"
            if cand.is_file():
                return str(cand)
        return None

    name_lower = name.lower()
    try:
        for f in directory.rglob("*"):
            if f.suffix.lower() not in _FONT_EXTENSIONS:
                continue
            if f.name.lower() == name_lower or f.stem.lower() == name_lower:
                return str(f)
    except (OSError, PermissionError):
        pass
    return None


def _resolve_font_path(font: str | None) -> str:
    """将字体名/路径/None 解析为可加载的字体路径。

    顺序: 1)已存在文件 2)modules/fonts/ 3)系统字体目录 4)原样返回(兜底)
    """
    name = font if font else _DEFAULT_FONT_NAME

    if Path(name).is_file():
        return str(name)

    hit = _match_font_in_dir(_FONTS_DIR, name, recursive=False)
    if hit:
        return hit

    for d in _iter_system_font_dirs():
        hit = _match_font_in_dir(d, name, recursive=True)
        if hit:
            return hit

    return name


# ══════════════════════════════════════════════════════════════
#  TextSizeCache
# ══════════════════════════════════════════════════════════════

class TextSizeCache:
    """文本尺寸预计算缓存(多字号)。

    用例:
        cache = TextSizeCache.create(["人","车","空车位"])
        w, h = cache.get_size("空车位", 26)
        font = cache.get_font(26)
    """

    def __init__(
        self,
        labels: list[str],
        label_mapping: dict[str, str] | None = None,
        font_path: str | None = None,
        font_sizes: tuple[int, ...] | None = None,
        confidence_template: str = "99.0%",
    ):
        self.font_path = _resolve_font_path(font_path)
        self.label_mapping = label_mapping or {}
        self.font_sizes = font_sizes or tuple(range(10, 42, 2))
        self.confidence_template = confidence_template

        self._fallback_warned = False
        self._size_cache: dict[tuple[str, int], tuple[int, int]] = {}
        self._font_cache: dict[int, ImageFont.FreeTypeFont] = {}

        self._precompute(labels)

    @classmethod
    def create(
        cls,
        class_names: list[str],
        font_size: int = 24,
        padding_w: int = 10,
        padding_h: int = 4,
        font_path: str | None = None,
    ) -> TextSizeCache:
        """便捷工厂: 只预计算需要的字号范围。"""
        return cls(
            labels=list(class_names),
            font_path=font_path,
            font_sizes=tuple(range(max(10, font_size - 4), font_size + 6, 2)),
        )

    # ── 内部 ────────────────────────────────────────────────
    def _load_font(self, size: int) -> ImageFont.FreeTypeFont:
        try:
            return ImageFont.truetype(self.font_path, size)
        except OSError as e:
            if not self._fallback_warned:
                logger.warning(
                    f"字体 '{self.font_path}' 加载失败({e}),已回退到 PIL 默认 bitmap 字体。"
                    f"后果: 中文无法正常显示,标签框尺寸可能错位。"
                    f"修复: 把 .ttf 放到 visualization/fonts/ 下"
                    f"或把字体名(如 'LXGWWenKai-Bold' / 'msyh')传给 font_path。"
                )
                self._fallback_warned = True
            return ImageFont.load_default()

    def _load_fonts(self) -> None:
        for size in self.font_sizes:
            self._font_cache[size] = self._load_font(size)

    def _precompute(self, labels: list[str]) -> None:
        self._load_fonts()

        measure_img = Image.new("RGB", (1, 1))
        measure_draw = ImageDraw.Draw(measure_img)

        display_labels = set(labels)
        for label in labels:
            if label in self.label_mapping:
                display_labels.add(self.label_mapping[label])

        for display_label in display_labels:
            full_text = f"{display_label} {self.confidence_template}"
            for size in self.font_sizes:
                font = self._font_cache[size]
                bbox = measure_draw.textbbox((0, 0), full_text, font=font)
                self._size_cache[(display_label, size)] = (
                    int(bbox[2] - bbox[0]),
                    int(bbox[3] - bbox[1]),
                )

    # ── 公共 API ────────────────────────────────────────────
    def get_size(self, display_label: str, font_size: int) -> tuple[int, int]:
        """O(1) 获取文本尺寸;字号不在预计算集合时按比例缩放最近邻。"""
        key = (display_label, font_size)
        if key in self._size_cache:
            return self._size_cache[key]

        nearest_size = min(self.font_sizes, key=lambda s: abs(s - font_size))
        fallback = self._size_cache.get((display_label, nearest_size))
        if fallback:
            w, h = fallback
            scale = font_size / nearest_size
            return int(w * scale), int(h * scale)

        return (100, 30)

    def get_font(self, font_size: int) -> ImageFont.FreeTypeFont:
        """获取缓存的字体对象;未缓存的字号现场加载。"""
        if font_size in self._font_cache:
            return self._font_cache[font_size]
        font = self._load_font(font_size)
        self._font_cache[font_size] = font
        return font

    # ── 兼容旧 API ──────────────────────────────────────────
    def get(self, class_name: str, confidence: float | None = None,
            font_size: int | None = None) -> tuple[int, int]:
        """兼容旧 TextCache.get() 接口。"""
        sz = font_size or max(self.font_sizes)
        text = f"{class_name} {confidence:.2f}" if confidence is not None else class_name
        return self.get_size(text, sz)

    def get_label_text(self, class_name: str, confidence: float) -> str:
        return f"{class_name} {confidence:.2f}"


# ══════════════════════════════════════════════════════════════
#  别名(兼容旧代码)
# ══════════════════════════════════════════════════════════════

TextCache = TextSizeCache
TextMeasurer = TextSizeCache  # 不再需要单独的 measurer 层次,TextCache 即是
