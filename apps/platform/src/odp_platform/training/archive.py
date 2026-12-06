#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :archive.py
# @Project   :ODPlatform
# @Function  :训练后归档 best/last.pt 到 CHECKPOINTS_DIR — 防覆盖、可追溯
"""权重归档工具.

ultralytics 训练完产出 ``<train_dir>/weights/best.pt`` 和 ``last.pt``，
本模块将它们复制到 CHECKPOINTS_DIR，文件名带时间戳防止跨实验覆盖。

命名格式: ``<train_dir_name>-<timestamp>-<model_stem>-<best|last>.pt``
例: ``train3-20260523-103045-yolo11n-best.pt``

设计要点:
  - 原文件保留在 train_dir/weights/（供 ultralytics resume/val 用）
  - 归档文件供验证/推理等下游模块通过 CHECKPOINTS_DIR 引用
  - 全程 best-effort：任何失败记 warning，不抛异常，不阻断训练流程

使用示例::

    from odp_platform.training.archive import archive_checkpoints

    archived = archive_checkpoints(
        train_dir=Path("runs/detect/train3"),
        model_stem="yolo11n",
        task="detect",
    )
    print(archived)  # {'best': Path(...), 'last': Path(...)}
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path

from odp_platform.common.paths import CHECKPOINTS_DIR

logger = logging.getLogger(__name__)


def archive_checkpoints(
    train_dir: Path,
    model_stem: str,
    *,
    task: str | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Path]:
    """归档 best.pt 和 last.pt 到 CHECKPOINTS_DIR。

    Args:
        train_dir:      ultralytics 训练输出目录 (e.g. runs/detect/train3)
        model_stem:     模型 stem，用于归档文件名 (e.g. "yolo11n")
        task:           任务类型，传入时归档到 ``CHECKPOINTS_DIR/<task>/`` 子目录
                        (e.g. "detect", "segment")；为 None 时直接放 CHECKPOINTS_DIR 根
        checkpoint_dir: 归档根目录，默认 CHECKPOINTS_DIR；测试时可注入临时目录

    Returns:
        ``{'best': Path, 'last': Path}`` — 只包含成功归档的条目；
        文件不存在或复制失败时对应 key 不在字典中，调用方自行判空。

    永不抛异常。
    """
    base_dir = checkpoint_dir or CHECKPOINTS_DIR

    # ── 防御 1：train_dir 必须存在且是目录 ──
    if not train_dir.is_dir():
        logger.warning(f"训练目录不存在或不是目录，跳过归档: {train_dir}")
        return {}

    # ── 防御 2：归档目录 mkdir（幂等）──
    target_dir = base_dir / task if task else base_dir
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.warning(f"创建归档目录失败，跳过归档: {e}")
        return {}

    # ── 准备命名组件 ──
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    train_suffix = train_dir.name  # e.g. "train3"

    results: dict[str, Path] = {}

    # ── 逐个复制 best / last ──
    for model_type in ("best", "last"):
        src = train_dir / "weights" / f"{model_type}.pt"
        if not src.exists():
            logger.warning(f"未找到权重文件，跳过: {src}")
            continue

        dest_name = f"{train_suffix}-{timestamp}-{model_stem}-{model_type}.pt"
        dest = target_dir / dest_name

        try:
            shutil.copy2(src, dest)  # copy2 保留 mtime/permissions
            logger.info(f"权重已归档: {dest.name}")
            results[model_type] = dest
        except (OSError, shutil.Error) as e:
            logger.warning(f"归档 {model_type}.pt 失败: {e}")

    return results
