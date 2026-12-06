#!/usr/bin/env python
# @FileName  :__init__.py.py
# @Time      :2026/6/13 14:22:58
# @Author    :雨霓同学
# @Project   :ODPlatform-stu
# @Function  :
from __future__ import annotations

from .camera import CameraSource
from .image import ImageFolderSource, ImageSource
from .video import VideoSource

__all__ = [
    "CameraSource",
    "VideoSource",
    "ImageSource",
    "ImageFolderSource",
]
