from __future__ import annotations

from typing import Any, Dict

from odp_platform.data_validation.checks.contracts import CheckResult, CheckSeverity
from odp_platform.data_validation.checks.registry import register_check
from odp_platform.common.constants import Task

SPLITS = ("train", "val", "test")


@register_check("yaml_schema", supported_tasks=(Task.DETECT, Task.SEGMENT), order=10)
def yaml_schema(ctx) -> CheckResult:
    if not ctx.yaml_exists:
        return CheckResult(
            name="yaml_schema",
            severity=CheckSeverity.ERROR,
            summary="yaml 文件不存在",
            details={"yaml_path": str(ctx.yaml_path)},
        )

    if ctx.yaml_load_error:
        return CheckResult(
            name="yaml_schema",
            severity=CheckSeverity.ERROR,
            summary=ctx.yaml_load_error,
            details={"yaml_path": str(ctx.yaml_path)},
        )

    if ctx.yaml_top_level_type is not None:
        return CheckResult(
            name="yaml_schema",
            severity=CheckSeverity.ERROR,
            summary=f"yaml 顶层不是 dict: {ctx.yaml_top_level_type}",
            details={"yaml_path": str(ctx.yaml_path)},
        )

    problems = []
    names = ctx.cfg.get("names")
    nc = ctx.cfg.get("nc")
    normalized_names = _normalize_names(names)
    names_count = len(normalized_names)

    if names_count == 0:
        problems.append("names 缺失或不是合法的 list[str] / dict[int, str]")

    if not isinstance(nc, int) or nc <= 0:
        problems.append(f"nc 缺失或不是正整数: {nc!r}")
    elif names_count and names_count != nc:
        problems.append(f"nc ({nc}) 跟 names 长度 ({names_count}) 不一致")

    configured_splits = [split for split in SPLITS if ctx.cfg.get(split)]
    if not configured_splits:
        problems.append("train/val/test 至少要配置一个 split")

    if problems:
        return CheckResult(
            name="yaml_schema",
            severity=CheckSeverity.ERROR,
            summary="; ".join(problems),
            details={
                "nc": nc,
                "names_count": names_count,
                "configured_splits": configured_splits,
            },
        )

    return CheckResult(
        name="yaml_schema",
        severity=CheckSeverity.INFO,
        summary="yaml_schema 通过",
        details={
            "nc": nc,
            "names_count": names_count,
            "configured_splits": configured_splits,
        },
    )


def _normalize_names(names: Any) -> Dict[int, str]:
    if isinstance(names, list):
        if all(isinstance(value, str) and value for value in names):
            return {idx: value for idx, value in enumerate(names)}
        return {}

    if isinstance(names, dict):
        result: Dict[int, str] = {}
        for key, value in names.items():
            if not isinstance(value, str) or not value:
                return {}
            if isinstance(key, int):
                result[key] = value
            elif isinstance(key, str) and key.isdigit():
                result[int(key)] = value
            else:
                return {}
        return dict(sorted(result.items())) if result else {}

    return {}