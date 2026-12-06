from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from odp_platform.data_validation.checks.contracts import (
    CheckContext,
    CheckResult,
    CheckSeverity,
    ValidationReport,
)
from odp_platform.data_validation.checks.registry import list_checks
from odp_platform.data_validation.checks.snapshot import build_snapshot
from odp_platform.common.constants import Task
from odp_platform.common.performance_utils import time_it

logger = logging.getLogger(__name__)


@time_it(logger_instance=logger, name="validate_dataset", iterations=1)
def validate_dataset(yaml_path: Path, *, task: str = Task.DETECT) -> ValidationReport:
    cfg, yaml_exists, yaml_load_error, yaml_top_level_type = _load_yaml(yaml_path)
    snapshot = build_snapshot(yaml_path, cfg, task=task)
    ctx = CheckContext(
        yaml_path=yaml_path,
        task=task,
        cfg=cfg,
        snapshot=snapshot,
        yaml_exists=yaml_exists,
        yaml_load_error=yaml_load_error,
        yaml_top_level_type=yaml_top_level_type,
    )

    results = []
    for check_name, entry in list_checks().items():
        if not entry.supports(task):
            continue

        try:
            def _run_check() -> CheckResult:
                return entry.func(ctx)

            result = time_it(logger_instance=logger, name=f"check:{check_name}", iterations=1)(_run_check)()
        except Exception as exc:  # pragma: no cover - 防守式兜底
            result = CheckResult(
                name=check_name,
                severity=CheckSeverity.ERROR,
                summary=f"{check_name} 执行异常: {exc}",
                details={"traceback": traceback.format_exc()},
            )
        results.append(result)

    return ValidationReport(summary=snapshot.summary, results=tuple(results))


def _load_yaml(yaml_path: Path) -> Tuple[Dict[str, Any], bool, Optional[str], Optional[str]]:
    if not yaml_path.exists():
        return {}, False, f"yaml 文件不存在: {yaml_path}", None

    try:
        with open(yaml_path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        return {}, True, f"yaml 解析失败: {exc}", None

    if loaded is None:
        return {}, True, None, "NoneType"
    if not isinstance(loaded, dict):
        return {}, True, None, type(loaded).__name__
    return loaded, True, None, None
