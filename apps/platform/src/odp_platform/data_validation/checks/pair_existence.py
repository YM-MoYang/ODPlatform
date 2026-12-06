from __future__ import annotations

from odp_platform.data_validation.checks.contracts import CheckResult, CheckSeverity
from odp_platform.data_validation.checks.registry import register_check
from odp_platform.common.constants import (
    PAIR_MISSING_ERROR_RATIO,
    PAIR_MISSING_WARN_RATIO,
    Task,
)


@register_check("pair_existence", supported_tasks=(Task.DETECT, Task.SEGMENT), order=20)
def pair_existence(ctx) -> CheckResult:
    total_images = ctx.snapshot.summary.total_images
    missing_samples = [sample for sample in ctx.snapshot.samples if sample.label_path is None]
    missing_count = len(missing_samples)

    if total_images == 0:
        return CheckResult(
            name="pair_existence",
            severity=CheckSeverity.ERROR,
            summary="数据集中没有扫描到任何图像",
            details={
                "status": "no_images",
                "total_images": 0,
                "missing_labels": 0,
                "ratio": 0.0,
                "warn_ratio": PAIR_MISSING_WARN_RATIO,
                "error_ratio": PAIR_MISSING_ERROR_RATIO,
            },
        )

    if missing_count == 0:
        return CheckResult(
            name="pair_existence",
            severity=CheckSeverity.INFO,
            summary="没有遗漏：所有图像都有对应标签",
            details={
                "status": "no_missing",
                "total_images": total_images,
                "missing_labels": 0,
                "ratio": 0.0,
                "warn_ratio": PAIR_MISSING_WARN_RATIO,
                "error_ratio": PAIR_MISSING_ERROR_RATIO,
            },
        )

    ratio = missing_count / total_images
    if ratio >= PAIR_MISSING_ERROR_RATIO:
        severity = CheckSeverity.ERROR
    elif ratio >= PAIR_MISSING_WARN_RATIO:
        severity = CheckSeverity.WARNING
    else:
        severity = CheckSeverity.INFO

    return CheckResult(
        name="pair_existence",
        severity=severity,
        summary=f"有遗漏：{missing_count}/{total_images} 张图像缺少标签",
        details={
            "status": "missing_labels",
            "total_images": total_images,
            "missing_labels": missing_count,
            "ratio": ratio,
            "warn_ratio": PAIR_MISSING_WARN_RATIO,
            "error_ratio": PAIR_MISSING_ERROR_RATIO,
            "examples": [str(sample.image_path) for sample in missing_samples[:10]],
        },
    )
