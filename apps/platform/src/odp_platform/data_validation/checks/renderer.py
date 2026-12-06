from __future__ import annotations

import json
import logging
from typing import Any, Dict

from odp_platform.data_validation.checks.contracts import CheckResult, CheckSeverity, ValidationReport


def report_to_dict(report: ValidationReport) -> Dict[str, Any]:
    return {
        "summary": {
            "dataset_name": report.summary.dataset_name,
            "task": report.summary.task,
            "nc": report.summary.nc,
            "class_names": dict(report.summary.class_names),
            "split_image_counts": dict(report.summary.split_image_counts),
            "split_label_counts": dict(report.summary.split_label_counts),
            "class_instance_counts": dict(report.summary.class_instance_counts),
            "class_image_counts": dict(report.summary.class_image_counts),
            "split_class_instance_counts": {
                split: dict(counts)
                for split, counts in report.summary.split_class_instance_counts.items()
            },
            "split_class_image_counts": {
                split: dict(counts)
                for split, counts in report.summary.split_class_image_counts.items()
            },
            "total_images": report.summary.total_images,
            "total_labels": report.summary.total_labels,
            "total_objects": report.summary.total_objects,
        },
        "overall_severity": report.overall_severity.name,
        "exit_code": report.exit_code,
        "results": [_result_to_dict(result) for result in report.results],
    }


def report_to_json(report: ValidationReport, *, indent: int = 2) -> str:
    return json.dumps(report_to_dict(report), ensure_ascii=False, indent=indent)


def render_to_logger(report: ValidationReport, logger: logging.Logger | None = None) -> None:
    active_logger = logger or logging.getLogger(__name__)

    active_logger.info("=== 数据集概览 ===")
    active_logger.info(
        "dataset=%s task=%s nc=%s total_images=%s total_labels=%s total_objects=%s",
        report.summary.dataset_name,
        report.summary.task,
        report.summary.nc,
        report.summary.total_images,
        report.summary.total_labels,
        report.summary.total_objects,
    )
    active_logger.info("split_image_counts=%s", report.summary.split_image_counts)
    active_logger.info("split_label_counts=%s", report.summary.split_label_counts)

    _log_mapping(active_logger, "class_names", report.summary.class_names)
    _log_mapping(active_logger, "class_image_counts", report.summary.class_image_counts)
    _log_mapping(active_logger, "class_instance_counts", report.summary.class_instance_counts)
    _log_class_overview(active_logger, report)

    _log_rare_classes(active_logger, report, top_k=10)

    active_logger.info("=== 检查结果 ===")
    for result in report.results:
        active_logger.info("[%s] %s: %s", result.severity.name, result.name, result.summary)
        if result.severity >= CheckSeverity.WARNING and result.details:
            _log_result_details(active_logger, result)


def _result_to_dict(result: CheckResult) -> Dict[str, Any]:
    return {
        "name": result.name,
        "severity": result.severity.name,
        "passed": result.passed,
        "summary": result.summary,
        "details": result.details,
    }


def _log_mapping(
    logger: logging.Logger,
    name: str,
    mapping: Dict[Any, Any],
    *,
    max_items_per_line: int = 8,
    max_line_length: int = 160,
) -> None:
    if not mapping:
        logger.info("%s={}", name)
        return

    def _fmt_item(key: Any, value: Any) -> str:
        if isinstance(value, str):
            return f"{key}:{value!r}"
        return f"{key}:{value}"

    try:
        items = sorted(mapping.items(), key=lambda kv: kv[0])
    except TypeError:
        items = list(mapping.items())

    item_strs = [_fmt_item(k, v) for k, v in items]

    chunks: list[list[str]] = []
    current: list[str] = []
    current_len = 0

    for item in item_strs:
        sep_len = 2 if current else 0
        would_len = current_len + sep_len + len(item)
        if current and (len(current) >= max_items_per_line or would_len > max_line_length):
            chunks.append(current)
            current = [item]
            current_len = len(item)
            continue
        current.append(item)
        current_len = would_len

    if current:
        chunks.append(current)

    if len(chunks) == 1:
        logger.info("%s={%s}", name, ", ".join(chunks[0]))
        return

    logger.info("%s={", name)
    for chunk in chunks:
        logger.info("  %s", ", ".join(chunk))
    logger.info("}")


def _log_rare_classes(logger: logging.Logger, report: ValidationReport, *, top_k: int = 10) -> None:
    instance_items = list(report.summary.class_instance_counts.items())
    if not instance_items:
        return

    instance_items.sort(key=lambda kv: (kv[1], kv[0]))
    rare = instance_items[:top_k]

    logger.info("rare_classes_by_instances(top_%s)=[", top_k)
    for cls_id, n in rare:
        cls_name = report.summary.class_names.get(cls_id, "<unknown>")
        img_n = report.summary.class_image_counts.get(cls_id)
        if img_n is None:
            logger.info("  {id:%s, name:%r, instances:%s}", cls_id, cls_name, n)
        else:
            logger.info(
                "  {id:%s, name:%r, instances:%s, images:%s}",
                cls_id,
                cls_name,
                n,
                img_n,
            )
    logger.info("]")


def _log_class_overview(logger: logging.Logger, report: ValidationReport) -> None:
    if not report.summary.class_names:
        return

    logger.info("class_overview=[")
    for cls_id, cls_name in sorted(report.summary.class_names.items()):
        train_instances = report.summary.split_class_instance_counts.get("train", {}).get(cls_id, 0)
        val_instances = report.summary.split_class_instance_counts.get("val", {}).get(cls_id, 0)
        test_instances = report.summary.split_class_instance_counts.get("test", {}).get(cls_id, 0)
        total_instances = report.summary.class_instance_counts.get(cls_id, 0)
        total_images = report.summary.class_image_counts.get(cls_id, 0)
        logger.info(
            "  {id:%s, name:%r, images:%s, instances:%s, train:%s, val:%s, test:%s}",
            cls_id,
            cls_name,
            total_images,
            total_instances,
            train_instances,
            val_instances,
            test_instances,
        )
    logger.info("]")


def _log_result_details(logger: logging.Logger, result: CheckResult) -> None:
    example_paths = _extract_example_paths(result.details)
    logger.info("%s.details=详见 JSON 报告", result.name)
    if not example_paths:
        return
    logger.info("%s.example_image_paths=[", result.name)
    for path in example_paths[:10]:
        logger.info("  %s", path)
    logger.info("]")


def _extract_example_paths(details: Dict[str, Any]) -> list[str]:
    paths: list[str] = []

    def _walk(value: Any) -> None:
        if isinstance(value, dict):
            maybe_paths = value.get("example_image_paths")
            if isinstance(maybe_paths, list):
                for item in maybe_paths:
                    if isinstance(item, str) and item not in paths:
                        paths.append(item)
            for child in value.values():
                _walk(child)
            return
        if isinstance(value, list):
            for child in value:
                _walk(child)

    _walk(details)
    return paths