from __future__ import annotations

from odp_platform.data_validation.checks.contracts import CheckResult, CheckSeverity
from odp_platform.data_validation.checks.registry import register_check
from odp_platform.common.constants import Task


@register_check("label_format", supported_tasks=(Task.DETECT,), order=30)
def label_format(ctx) -> CheckResult:
    field_count_errors = []
    type_errors = []
    io_errors = []
    cls_range_errors = []
    coord_range_errors = []
    inspected_labels = 0
    nc = ctx.snapshot.summary.nc

    for sample in ctx.snapshot.samples:
        if sample.label_path is None:
            continue
        inspected_labels += 1

        if sample.label_read_error:
            io_errors.append(f"{sample.label_path}: {sample.label_read_error}")
            continue

        for anno in sample.annotations:
            location = f"{sample.label_path}:{anno.line_no}"
            if anno.parse_error == "field_count":
                field_count_errors.append(location)
                continue
            if anno.parse_error == "type_error":
                type_errors.append(location)
                continue
            if anno.cls_id is None or anno.coords is None:
                type_errors.append(location)
                continue
            if not (0 <= anno.cls_id < nc):
                cls_range_errors.append(f"{location} cls_id={anno.cls_id}")
            if not all(0.0 <= value <= 1.0 for value in anno.coords):
                coord_range_errors.append(location)

    total_errors = (
        len(field_count_errors)
        + len(type_errors)
        + len(io_errors)
        + len(cls_range_errors)
        + len(coord_range_errors)
    )
    if total_errors == 0:
        return CheckResult(
            name="label_format",
            severity=CheckSeverity.INFO,
            summary=f"label_format 通过 (检查了 {inspected_labels} 个标签文件)",
            details={"inspected_labels": inspected_labels, "nc": nc},
        )

    return CheckResult(
        name="label_format",
        severity=CheckSeverity.ERROR,
        summary=(
            "标签格式存在问题: "
            f"field_count={len(field_count_errors)}, "
            f"type_error={len(type_errors)}, "
            f"io_error={len(io_errors)}, "
            f"cls_out_of_range={len(cls_range_errors)}, "
            f"coord_out_of_range={len(coord_range_errors)}"
        ),
        details={
            "inspected_labels": inspected_labels,
            "nc": nc,
            "field_count_examples": field_count_errors[:10],
            "type_error_examples": type_errors[:10],
            "io_error_examples": io_errors[:10],
            "cls_out_of_range_examples": cls_range_errors[:10],
            "coord_out_of_range_examples": coord_range_errors[:10],
        },
    )
