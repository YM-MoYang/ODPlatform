from __future__ import annotations

from collections import defaultdict

from odp_platform.data_validation.checks.contracts import CheckResult, CheckSeverity
from odp_platform.data_validation.checks.registry import register_check
from odp_platform.common.constants import Task


@register_check("split_uniqueness", supported_tasks=(Task.DETECT, Task.SEGMENT), order=40)
def split_uniqueness(ctx) -> CheckResult:
    sample_splits = defaultdict(set)
    for sample in ctx.snapshot.samples:
        sample_splits[sample.sample_id].add(sample.split)

    duplicates = {
        sample_id: sorted(splits)
        for sample_id, splits in sample_splits.items()
        if len(splits) > 1
    }
    if not duplicates:
        return CheckResult(
            name="split_uniqueness",
            severity=CheckSeverity.INFO,
            summary="train/val/test 之间没有检测到重复样本",
            details={"duplicate_count": 0},
        )

    examples = [
        {"sample_id": sample_id, "splits": splits}
        for sample_id, splits in list(sorted(duplicates.items()))[:10]
    ]
    return CheckResult(
        name="split_uniqueness",
        severity=CheckSeverity.ERROR,
        summary=f"检测到 {len(duplicates)} 个样本同时出现在多个 split 中",
        details={
            "duplicate_count": len(duplicates),
            "examples": examples,
            "note": "当前 sample_id 基于 split 下相对路径构造; 若上游有 manifest id, 建议替换为 manifest id。",
        },
    )
