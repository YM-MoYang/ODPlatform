#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :transform_data.py
# @Time      :2026/6/9 15:44:45
# @Author    :雨霓同学
# @Project   :ODPlatform
# @Function  :
"""odp-transform: 原始数据集 -> YOLO格式 + 划分 + dataset yaml。"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from odp_platform.common.constants import (
    AnnotationFormat, DEFAULT_RANDOM_STATE, DEFAULT_SPLIT_STRATEGY,
    SplitStrategy, Task,
)
from odp_platform.common.paths import (
    LOGGING_DIR,
    RUNS_DIR,
    TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR,
    VAL_IMAGES_DIR, VAL_LABELS_DIR,
    TEST_IMAGES_DIR, TEST_LABELS_DIR,
    dataset_yaml_path,
    raw_dataset_root,
)
from odp_platform.common.logging_utils import get_logger
from odp_platform.data_pipeline.orchestrator import DatasetPipeline
from odp_platform.data_validation.checks import report_to_json, validate_dataset

logger = logging.getLogger(__name__)
get_logger(
    base_path = LOGGING_DIR,   # ← v4: 写到 .odp-meta/logs/
    log_type="transform_data",
    temp_log=False,
)

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="odp-transform",
        description="把 data/raw/<dataset>/ 转成 YOLO 格式并划分, 生成 dataset yaml。",
    )
    p.add_argument("--dataset", required=True, help="数据集名 (= data/raw/ 下子目录名)")
    p.add_argument(
        "--format",
        required=True,
        choices=list(AnnotationFormat.all()),
        help="原始标注格式",
    )
    p.add_argument("--task", default=Task.DETECT, choices=list(Task.all()))
    p.add_argument("--train-rate", type=float, default=0.8)
    p.add_argument("--val-rate", type=float, default=0.1)
    p.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    p.add_argument(
        "--split-strategy",
        default=DEFAULT_SPLIT_STRATEGY,
        choices=list(SplitStrategy.all()),
        help="划分策略: random (纯随机, 默认) / stratified (主类别分层, 类别不平衡时用)",
    )
    p.add_argument(
        "--classes",
        default=None,
        help=(
            "类别名列表(仅 yolo 格式需要)。"
            "可用逗号分隔: --classes space-empty,space-occupied。"
            "若不提供, 将尝试从 data/raw/<dataset>/data.yaml 的 names 读取。"
        ),
    )
    p.add_argument(
        "--no-post-validate",
        action="store_true",
        help="不在 transform 完成后自动执行数据质检",
    )
    p.add_argument(
        "--no-cleanup-on-fail",
        action="store_true",
        help="质检失败时不自动清理本次划分产物(默认会清理)",
    )
    return p


def main() -> int:
    args = build_parser().parse_args()

    classes = _resolve_classes(
        dataset_name=args.dataset,
        annotation_format=args.format,
        classes_arg=args.classes,
    )

    try:
        result = DatasetPipeline(
            dataset_name=args.dataset,
            annotation_format=args.format,
            task=args.task,
            train_rate=args.train_rate,
            val_rate=args.val_rate,
            classes=classes,
            random_state=args.random_state,
            split_strategy=args.split_strategy,
        ).run()
    except FileNotFoundError as e:
        logger.error(f"数据缺失: {e}")
        return 2
    except ValueError as e:
        logger.error(f"参数/数据非法: {e}")
        return 3
    except Exception as e:
        logger.exception(f"未预期错误: {e}")
        return 1

    yaml_path = Path(result["yaml"]) if isinstance(result, dict) and "yaml" in result else dataset_yaml_path(args.dataset)

    if not args.no_post_validate:
        report = validate_dataset(yaml_path, task=args.task)
        report_path = RUNS_DIR / f"{args.dataset}_validation.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_to_json(report), encoding="utf-8")
        logger.info(f"质检报告已落盘: {report_path}")

        if report.exit_code == 2:
            logger.error("质检未通过(overall=ERROR)，将回滚本次划分产物")
            if not args.no_cleanup_on_fail:
                removed = _cleanup_split_outputs(args.dataset, yaml_path)
                logger.warning(f"已清理产物: {removed}")
            return 2

    logger.info(f"完成! 划分计数: {result['counts']}, yaml: {result['yaml']}")
    return 0


def _resolve_classes(
    *,
    dataset_name: str,
    annotation_format: str,
    classes_arg: Optional[str],
) -> Optional[List[str]]:
    if annotation_format != AnnotationFormat.YOLO:
        return None

    if classes_arg:
        parts = [p.strip() for p in classes_arg.split(",")]
        classes = [p for p in parts if p]
        if not classes:
            raise ValueError("--classes 为空")
        return classes

    raw_root = raw_dataset_root(dataset_name)
    dataset_yaml = raw_root / "data.yaml"
    if not dataset_yaml.exists():
        raise FileNotFoundError(
            f"yolo 格式需要类别名, 但未提供 --classes 且未找到 {dataset_yaml}"
        )

    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{dataset_yaml} 顶层结构必须是 dict")

    names = data.get("names")
    if isinstance(names, list):
        classes = [str(x) for x in names]
        if not classes:
            raise ValueError(f"{dataset_yaml} 的 names 不能为空")
        return classes

    if isinstance(names, dict):
        try:
            items = sorted(((int(k), str(v)) for k, v in names.items()), key=lambda x: x[0])
        except Exception as e:
            raise ValueError(f"{dataset_yaml} 的 names 键必须可转 int") from e
        classes = [v for _, v in items]
        if not classes:
            raise ValueError(f"{dataset_yaml} 的 names 不能为空")
        return classes

    raise ValueError(
        f"{dataset_yaml} 缺少可用的 names(list/dict). 你可以手动传 --classes"
    )


def _cleanup_split_outputs(dataset_name: str, yaml_path: Path) -> Dict[str, int]:
    prefix = f"{dataset_name}_"
    removed: Dict[str, int] = {
        "train_images": 0,
        "train_labels": 0,
        "val_images": 0,
        "val_labels": 0,
        "test_images": 0,
        "test_labels": 0,
        "yaml": 0,
    }

    removed["train_images"] = _remove_prefixed_files(TRAIN_IMAGES_DIR, prefix)
    removed["train_labels"] = _remove_prefixed_files(TRAIN_LABELS_DIR, prefix)
    removed["val_images"] = _remove_prefixed_files(VAL_IMAGES_DIR, prefix)
    removed["val_labels"] = _remove_prefixed_files(VAL_LABELS_DIR, prefix)
    removed["test_images"] = _remove_prefixed_files(TEST_IMAGES_DIR, prefix)
    removed["test_labels"] = _remove_prefixed_files(TEST_LABELS_DIR, prefix)

    if yaml_path.exists():
        yaml_path.unlink()
        removed["yaml"] += 1

    return removed


def _remove_prefixed_files(directory: Path, prefix: str) -> int:
    if not directory.exists():
        return 0
    n = 0
    for p in directory.glob(f"{prefix}*"):
        if p.is_file():
            p.unlink()
            n += 1
    return n


if __name__ == "__main__":
    sys.exit(main())