#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :model_path.py
# @Project   :ODPlatform
# @Function  :模型路径解析 — 统一查找逻辑，供训练/验证/推理等模块共用
"""模型路径解析工具.

提供统一的模型文件查找逻辑，查找优先级：
  1. 绝对路径 → 直接返回
  2. 当前目录可解析 → 本地文件命中
  3. 在 search_dirs 中按顺序查找（先根目录, 再递归子目录）→ 首个命中
  4. 都不命中 → 返回原始 spec + warning（交由 ultralytics 自动下载）

使用示例::

    from odp_platform.common.model_path import resolve_model_path

    path = resolve_model_path("yolo11n.pt")
    path = resolve_model_path("/abs/path/best.pt")
    path = resolve_model_path("my_model.pt", search_dirs=[Path("./custom_models")])
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from collections.abc import Sequence

from odp_platform.common.paths import PRETRAINED_MODELS_DIR

logger = logging.getLogger(__name__)

# 当用户未指定模型时的兜底默认值（触发 ultralytics 自动下载）
_DEFAULT_MODEL = "yolo11n.pt"

# 模型尺寸优先级：越大越好（l > x > m > s > n）
_SIZE_RANK: dict[str, int] = {"n": 0, "s": 1, "m": 2, "x": 3, "l": 3}


def discover_best_model(
    *,
    search_dirs: Sequence[Path] | None = None,
    fallback: str = _DEFAULT_MODEL,
) -> str:
    """在本地模型目录中自动发现最佳可用模型。

    当 YAML 配置中 ``model: null`` 时调用此函数，
    扫描本地已有的 .pt 文件，按尺寸优先级（l/x > m > s > n）和版本号
    （越高越好）选出最佳模型，避免不必要的下载。

    Args:
        search_dirs: 搜索目录列表；默认只搜索 PRETRAINED_MODELS_DIR
        fallback:     本地无模型时的兜底值（触发 ultralytics 下载）

    Returns:
        模型规格字符串（文件名或路径），可直接传给 resolve_model_path()
    """
    dirs: Sequence[Path] = (
        search_dirs if search_dirs is not None else [PRETRAINED_MODELS_DIR]
    )

    candidates: list[tuple[int, int, str]] = []  # (size_rank, version, name)
    pattern = re.compile(r"^yolo(\d+)([nsmlx])\.pt$", re.IGNORECASE)

    for d in dirs:
        if not d.exists():
            continue
        for p in d.iterdir():
            if not p.is_file() or p.suffix.lower() != ".pt":
                continue
            m = pattern.match(p.name)
            if m:
                version = int(m.group(1))
                size = m.group(2).lower()
                rank = _SIZE_RANK.get(size, -1)
                candidates.append((rank, version, p.name))

    if candidates:
        # 按尺寸优先级降序，同尺寸按版本号降序
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best = candidates[0][2]
        logger.info(
            "未指定模型，自动发现本地最佳模型: %s（共 %d 个候选）",
            best,
            len(candidates),
        )
        return best

    logger.info("本地未发现 .pt 模型文件，将使用兜底默认值 %s", fallback)
    return fallback


def resolve_model_path(
    model: str | Path,
    *,
    search_dirs: Sequence[Path] | None = None,
) -> Path:
    """解析模型路径，按优先级查找模型文件。

    Args:
        model:      模型规格（路径或文件名，如 "yolo11n.pt" 或 "/models/best.pt"）
        search_dirs: 额外搜索目录；默认只搜索 PRETRAINED_MODELS_DIR；
                     传入时会替换默认目录（不会合并）

    Returns:
        解析后的模型路径。若本地未找到，返回原始值（ultralytics 将自动下载）。
    """
    model_path = Path(model)

    # ── 分支1：绝对路径 → 直接返回 ──
    if model_path.is_absolute():
        return model_path

    # ── 分支2：当前目录可解析 → 本地文件命中 ──
    local = model_path.resolve()
    if local.exists():
        logger.info(f"模型文件已找到（本地）: {local}")
        return local

    # ── 分支3：在指定目录中按顺序查找（先根目录, 再递归子目录）──
    dirs: Sequence[Path] = (
        search_dirs if search_dirs is not None else [PRETRAINED_MODELS_DIR]
    )
    for d in dirs:
        # 3a: 先在目录根下直接查找
        candidate = (d / model_path.name).resolve()
        if candidate.exists():
            logger.info(f"模型文件已找到: {candidate}")
            return candidate

        # 3b: 根下未命中 → 递归搜索子目录
        if d.exists():
            matches = sorted(d.rglob(model_path.name))
            if matches:
                chosen = matches[0]
                if len(matches) > 1:
                    logger.warning(
                        "在 %s 下找到 %d 个同名模型文件，使用第一个: %s\n"
                        "全部匹配: %s",
                        d,
                        len(matches),
                        chosen,
                        [str(m) for m in matches],
                    )
                else:
                    logger.info(f"模型文件已找到（子目录）: {chosen}")
                return chosen

    # ── 分支4：fallback — 交由 ultralytics 处理（自动下载或从其他位置加载）──
    logger.warning(
        f"模型文件未找到: {model_path}\n"
        f"已搜索目录: {[str(d) for d in dirs]}\n"
        f"将交由 ultralytics 自动下载或从其他位置加载"
    )
    return model_path
