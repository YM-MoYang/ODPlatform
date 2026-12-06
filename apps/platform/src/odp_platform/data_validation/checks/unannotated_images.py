from __future__ import annotations

from odp_platform.data_validation.checks.contracts import CheckResult, CheckSeverity
from odp_platform.data_validation.checks.registry import register_check
from odp_platform.common.constants import (
    PAIR_MISSING_ERROR_RATIO,
    PAIR_MISSING_WARN_RATIO,
    Task,
)


@register_check("unannotated_images", supported_tasks=(Task.DETECT,), order=25)
def unannotated_images(ctx) -> CheckResult:
    total_images = ctx.snapshot.summary.total_images
    if total_images == 0:
        return CheckResult(
            name="unannotated_images",
            severity=CheckSeverity.ERROR,
            summary="数据集中没有扫描到任何图像",
            details={
                "status": "no_images",
                "total_images": 0,
                "unannotated_images": 0,
                "ratio": 0.0,
            },
        )

    missing_label = []
    unreadable_label = []
    empty_or_invalid = []
    for sample in ctx.snapshot.samples:
        if sample.label_path is None:
            missing_label.append(str(sample.image_path))
            continue
        if sample.label_read_error:
            unreadable_label.append(str(sample.label_path))
            continue

        valid_annotations = [
            anno
            for anno in sample.annotations
            if anno.cls_id is not None and anno.coords is not None and anno.parse_error is None
        ]
        if not valid_annotations:
            empty_or_invalid.append(str(sample.image_path))

    unannotated_total = len(missing_label) + len(unreadable_label) + len(empty_or_invalid)
    ratio = unannotated_total / total_images
    if ratio >= PAIR_MISSING_ERROR_RATIO:
        severity = CheckSeverity.ERROR
    elif ratio >= PAIR_MISSING_WARN_RATIO:
        severity = CheckSeverity.WARNING
    else:
        severity = CheckSeverity.INFO

    if unannotated_total == 0:
        summary = "没有无标注图：所有图像都有至少一个有效标注"
        status = "all_annotated"
    else:
        summary = f"无标注图占比 {unannotated_total}/{total_images} ({ratio:.2%})"
        status = "has_unannotated_images"

    return CheckResult(
        name="unannotated_images",
        severity=severity,
        summary=summary,
        details={
            "status": status,
            "total_images": total_images,
            "unannotated_images": unannotated_total,
            "ratio": ratio,
            "warn_ratio": PAIR_MISSING_WARN_RATIO,
            "error_ratio": PAIR_MISSING_ERROR_RATIO,
            "missing_label_images": len(missing_label),
            "unreadable_label_images": len(unreadable_label),
            "empty_or_invalid_label_images": len(empty_or_invalid),
            "missing_label_examples": missing_label[:10],
            "unreadable_label_examples": unreadable_label[:10],
            "empty_or_invalid_examples": empty_or_invalid[:10],
        },
    )
