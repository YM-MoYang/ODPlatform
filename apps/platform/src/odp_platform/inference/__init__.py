#!/usr/bin/env python
# @FileName  : __init__.py
# @Project   : ODPlatform
# @Function  : inference 子系统对外公共 API
"""ODPlatform ``inference/`` 子系统对外面板.

新增 3 个接缝导出, 让 web-backend / desktop 等业务端能直接 import.
原有 4 个符号 (InferService / InferResult / InferStats / infer_yolo) 完全保留, 签名不变.

★ 新增导出:
  - OutputSink, LocalFileSink, NullSink  — 输出适配器 (从 .sinks)
  - InferHooks, FrameEvent, ProgressEvent — 生命周期回调 (从 .hooks)
  - CancelToken, InferenceCancelled       — 取消信号 (从 .cancel)

★ 不导出 ThreadedPipeline / _Reader / _Renderer / _Display / _Controller / _FrameProcessor —
  那些是引擎内部细节, 外部不应该直接持有 (持有了一升级就坏).
"""
from __future__ import annotations

from .cancel import CancelToken, InferenceCancelled
from .hooks import FrameEvent, InferHooks, ProgressEvent
from .parking import (
    MovingSlotTracker,
    ParkingConfig,
    ParkingSlotConfig,
    SlotRecord,
    SlotStats,
    SlotTracker,
)
from .pipeline_config import PipelineConfig, load_pipeline_config
from .service import InferResult, InferService, InferStats, infer_yolo, log_infer_stats
from .sinks import LocalFileSink, NullSink, OutputSink

__all__ = [
    # 主入口 (跟 D6 train_yolo 平行)
    "infer_yolo",
    # Service / Result / Stats
    "InferService", "InferResult", "InferStats", "log_infer_stats",
    # 配置
    "PipelineConfig", "load_pipeline_config",
    # ★ 接缝 1: 输出
    "OutputSink", "LocalFileSink", "NullSink",
    # ★ 接缝 2: 事件
    "InferHooks", "FrameEvent", "ProgressEvent",
    # ★ 接缝 3: 取消
    "CancelToken", "InferenceCancelled",
    # ★ 接缝 4: 停车场
    "ParkingConfig", "ParkingSlotConfig", "SlotTracker", "SlotStats",
    "MovingSlotTracker", "SlotRecord",
]
