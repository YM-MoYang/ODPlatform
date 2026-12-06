from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from odp_platform.data_validation.checks import (
    render_to_logger,
    report_to_json,
    validate_dataset,
)
from odp_platform.common.constants import Task
from odp_platform.common.logging_utils import get_logger
from odp_platform.common.paths import DATASET_CONFIGS_DIR, LOGGING_DIR, dataset_yaml_path

logger = logging.getLogger(__name__)
get_logger(
    base_path=LOGGING_DIR,
    log_type="validate_data",
    temp_log=False,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="odp-validate",
        description="对数据集 data.yaml 做只读质检，输出分级报告与语义化退出码。",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="数据集名 (= configs/datasets/<name>.yaml)")
    src.add_argument(
        "--yaml",
        dest="yaml_path",
        help="直接指定 data.yaml 路径；若为相对路径，默认优先相对 configs/datasets/ 查找",
    )
    p.add_argument("--task", default=Task.DETECT, choices=list(Task.all()))
    p.add_argument("--json", dest="json_path", help="将报告落盘为 JSON 文件")
    p.add_argument("--quiet", action="store_true", help="不打印报告到日志，仅返回退出码")
    return p


def main() -> int:
    args = build_parser().parse_args()
    yaml_path = _resolve_yaml_path(args.dataset, args.yaml_path)
    try:
        report = validate_dataset(yaml_path, task=args.task)
    except Exception as e:
        logger.exception(f"未预期错误: {e}")
        return 1

    if args.json_path:
        _write_json(Path(args.json_path), report_to_json(report))

    if not args.quiet:
        render_to_logger(report, logger=logger)

    return report.exit_code


def _resolve_yaml_path(dataset: Optional[str], yaml_path: Optional[str]) -> Path:
    if dataset:
        return dataset_yaml_path(dataset)

    if yaml_path:
        p = Path(yaml_path)
        if p.is_absolute():
            return p

        candidate_in_configs = (DATASET_CONFIGS_DIR / p)
        if candidate_in_configs.exists():
            return candidate_in_configs

        if p.exists():
            return p

        return candidate_in_configs

    raise ValueError("必须指定 --dataset 或 --yaml")


def _write_json(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)


if __name__ == "__main__":
    sys.exit(main())
