from __future__ import annotations

from odp_platform.data_validation.checks.contracts import CheckResult, CheckSeverity
from odp_platform.data_validation.checks.registry import register_check
from odp_platform.common.constants import Task


@register_check("degenerate_boxes", supported_tasks=(Task.DETECT,), order=35)
def degenerate_boxes(ctx) -> CheckResult:
    degenerate = []
    inspected_boxes = 0

    for sample in ctx.snapshot.samples:
        if sample.label_path is None or sample.label_read_error:
            continue

        for anno in sample.annotations:
            if anno.cls_id is None or anno.coords is None or anno.parse_error is not None:
                continue

            inspected_boxes += 1
            _, _, width, height = anno.coords
            if width <= 0.0 or height <= 0.0:
                degenerate.append(
                    {
                        "label_path": str(sample.label_path),
                        "line_no": anno.line_no,
                        "cls_id": anno.cls_id,
                        "class_name": ctx.snapshot.summary.class_names.get(anno.cls_id, "<unknown>"),
                        "width": width,
                        "height": height,
                    }
                )

    if not degenerate:
        return CheckResult(
            name="degenerate_boxes",
            severity=CheckSeverity.INFO,
            summary=f"没有检测到退化框 (检查了 {inspected_boxes} 个 bbox)",
            details={"inspected_boxes": inspected_boxes, "degenerate_count": 0},
        )

    return CheckResult(
        name="degenerate_boxes",
        severity=CheckSeverity.ERROR,
        summary=f"检测到 {len(degenerate)} 个退化框 (width<=0 或 height<=0)",
        details={
            "inspected_boxes": inspected_boxes,
            "degenerate_count": len(degenerate),
            "examples": degenerate[:10],
        },
    )
