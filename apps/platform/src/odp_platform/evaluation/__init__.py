#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :__init__.py
# @Project   :ODPlatform
# @Function  :evaluation 子系统公开 API（仅 4 符号）
"""evaluation — 模型评估子系统.

与训练高度同构，复用 common 全部工具。不 import training；不设 archive。

公开 API（仅 4 符号）::

    from odp_platform.evaluation import (
        ValService,
        ValResult,
        ValMetrics,
        evaluate_yolo,
    )

    # 一行评估
    r = evaluate_yolo(weights="best.pt", data="PKLot")
    print(r.metrics.mAP50)
"""

from __future__ import annotations

from odp_platform.evaluation.service import (
    PerClassAP,
    ValMetrics,
    ValResult,
    ValService,
    ValSpeed,
    evaluate_yolo,
)

__all__ = [
    "ValService",
    "ValResult",
    "ValMetrics",
    "evaluate_yolo",
]
