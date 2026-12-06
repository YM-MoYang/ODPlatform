#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :train_model.py
# @Time      :2026/6/12 14:34:41
# @Author    :雨霓同学
# @Project   :ODPlatform-stu
# @Function  :
#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :train_model.py
# @Time      :2026/5/26 10:55:58
# @Author    :雨霓同学
# @Project   :ODPlatform
# @Function  :
#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  : train_model.py
# @Project   : ODPlatform
# @Function  : odp-train CLI 入口 — argparse + 装日志 handler + 调 TrainService
"""odp-train CLI 入口.

★ 职责边界:
  - 解析 argparse (把 CLI 字段变成 dict, 交给 D5 build_train_config 合并)
  - 装文件日志 handler (业务模块只发声纪律的兑现位 — 唯一装 handler 的地方)
  - 调 TrainService.train(...) 跑训练
  - 把退出码翻译给操作系统 (0/1/130)

CLI 不做的事:
  - 不合并配置(那是 D5 的事)
  - 不校验数据集(那是 D4 的事, 由 service 自动调)
  - 不动 ultralytics(那是 service 的事)
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Any, Dict

from odp_platform.common.logging_utils import get_logger
from odp_platform.common.paths import LOGGING_DIR
from odp_platform.training.service import TrainService


def _parse_int_or_float(value: str) -> int | float:
    try:
        return int(value)
    except ValueError:
        return float(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="odp-train",
        description="YOLO 训练 — 调 D5 配置 + D4 校验 + ultralytics 训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  odp-train
  odp-train --yaml train.yaml --epochs 200
  odp-train --batch 32 --device 0
  odp-train --device 0,1
  odp-train --no-pre-validate
  odp-train --academic-plots
        """,
    )

    parser.add_argument(
        "--config",
        "--yaml",
        dest="yaml_path",
        default="train.yaml",
        help=(
            "训练配置文件路径；仅给文件名时默认从 configs/runtimes/ 查找；"
            "若包含目录或为绝对路径则直接使用"
        ),
    )

    parser.add_argument("--model", type=str, help="模型路径 / 文件名")
    parser.add_argument("--data", type=str, help="数据集 yaml 或数据集名")
    parser.add_argument("--task", choices=["detect", "segment"], help="任务类型")
    parser.add_argument("--epochs", type=int, help="训练轮数")
    parser.add_argument("--batch", type=_parse_int_or_float, help="batch (int/-1/0-1.0)")
    parser.add_argument("--imgsz", type=int, help="输入图像尺寸")
    parser.add_argument("--device", type=str, help="训练设备(0/cpu/0,1)")
    parser.add_argument("--lr0", type=float, help="初始学习率")
    parser.add_argument("--optimizer", type=str, help="优化器")
    parser.add_argument("--workers", type=int, help="DataLoader workers")
    parser.add_argument("--seed", type=int, help="随机种子")
    parser.add_argument("--project", type=str, help="输出根目录")
    parser.add_argument("--name", type=str, help="运行名(yolo 用)")
    parser.add_argument(
        "--experiment-name",
        dest="experiment_name",
        type=str,
        help="实验名(目录组织)",
    )

    parser.add_argument(
        "--no-pre-validate",
        dest="no_pre_validate",
        action="store_true",
        help="跳过训练前 D4 数据集校验(不推荐)",
    )
    parser.add_argument(
        "--academic-plots",
        dest="academic_plots",
        action="store_true",
        help="启用统一学术绘图风格",
    )

    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别",
    )

    return parser


def _setup_logging(log_level: str) -> None:
    get_logger(
        base_path=LOGGING_DIR,
        log_type="train_model",
        log_level=getattr(logging, log_level),
        temp_log=False,
    )


def _build_cli_args(args: argparse.Namespace) -> Dict[str, Any]:
    raw = vars(args).copy()
    for key in ("yaml_path", "no_pre_validate", "academic_plots", "log_level"):
        raw.pop(key, None)
    return {k: v for k, v in raw.items() if v is not None}


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    _setup_logging(args.log_level)
    log = logging.getLogger("odp_platform.cli.train_model")

    cli_args = _build_cli_args(args)
    log.info("启动 odp-train, CLI 字段: %s", list(cli_args.keys()))

    try:
        service = TrainService()
        result = service.train(
            yaml_path=args.yaml_path,
            cli_args=cli_args,
            no_pre_validate=args.no_pre_validate,
            academic_plots=args.academic_plots,
        )
    except KeyboardInterrupt:
        log.warning("用户中断 (Ctrl+C)")
        return 130

    if result.success:
        log.info("✓ 训练成功")
    else:
        log.error("✗ 训练失败: %s", result.error)

    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
