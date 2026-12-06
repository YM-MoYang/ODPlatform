#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :eval_model.py
# @Project   :ODPlatform
# @Function  :odp-eval CLI 入口 — argparse + 调 ValService
"""odp-eval CLI 入口.

职责边界:
  - 解析 argparse（把 CLI 字段变成 dict，交给 runtime_config 合并）
  - 调 ValService.evaluate(...) 跑评估
  - 把退出码翻译给操作系统（0/1/130）

CLI 不做的事:
  - 不合并配置（那是 runtime_config 的事）
  - 不校验数据集（那是 data_validation 的事，由 service 自动调）
  - 不动 ultralytics（那是 service 的事）

用法::

    odp-eval --weights best.pt --data PKLot
    odp-eval --weights train-7-20260614-yolo26n-best.pt --data rsod.yaml --split test
    odp-eval --yaml my_val.yaml --weights /path/to/best.pt
    odp-eval --weights best.pt --data PKLot --no-pre-validate --json report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from odp_platform.common.logging_utils import get_logger
from odp_platform.common.paths import LOGGING_DIR
from odp_platform.evaluation import ValResult, ValService


def build_parser() -> argparse.ArgumentParser:
    """构建 argparse 解析器."""
    parser = argparse.ArgumentParser(
        prog="odp-eval",
        description="YOLO 模型评估 — 加载训练权重，在验证/测试集上计算 mAP/Precision/Recall",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  odp-eval --weights best.pt --data PKLot
  odp-eval --weights train-7-20260614-yolo26n-best.pt --data rsod.yaml
  odp-eval --weights best.pt --data PKLot --split test
  odp-eval --yaml val.yaml --weights /abs/path/best.pt --no-pre-validate
  odp-eval --weights best.pt --data PKLot --json eval_report.json
        """,
    )

    # ── 必填参数 ──
    parser.add_argument(
        "--weights",
        type=str,
        help=(
            "权重文件路径或归档文件名。"
            "优先级：绝对路径 > 当前目录 > CHECKPOINTS_DIR > pretrained 目录。"
            "仅给文件名时自动在 CHECKPOINTS_DIR 中查找训练归档权重。"
        ),
    )

    # ── 数据集 ──
    parser.add_argument(
        "--data",
        type=str,
        help="数据集 yaml 路径或数据集名（如 PKLot、rsod）",
    )

    # ── 配置文件 ──
    parser.add_argument(
        "--config",
        "--yaml",
        dest="yaml_path",
        default="val.yaml",
        help=(
            "val 配置文件路径；仅给文件名时默认从 configs/runtimes/ 查找；"
            "若包含目录或为绝对路径则直接使用"
        ),
    )

    # ── 可选覆盖 ──
    parser.add_argument(
        "--split",
        choices=["val", "test", "train"],
        help="数据集划分（val / test / train），覆盖 yaml 配置",
    )
    parser.add_argument("--task", choices=["detect", "segment"], help="任务类型")
    parser.add_argument("--batch", type=int, help="批次大小")
    parser.add_argument("--imgsz", type=int, help="输入图像尺寸")
    parser.add_argument("--device", type=str, help="推理设备（0 / cpu / 0,1）")
    parser.add_argument("--conf", type=float, help="置信度阈值（默认 0.001）")
    parser.add_argument("--iou", type=float, help="NMS IoU 阈值（默认 0.6）")
    parser.add_argument("--workers", type=int, help="DataLoader 线程数")
    parser.add_argument("--name", type=str, help="实验名称（输出子目录）")

    # ── 开关 ──
    parser.add_argument(
        "--no-pre-validate",
        dest="no_pre_validate",
        action="store_true",
        help="跳过评估前 D4 数据集校验（不推荐）",
    )

    # ── 输出 ──
    parser.add_argument(
        "--json",
        dest="json_path",
        type=str,
        help="将评估指标落盘为 JSON 文件",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="静默模式，仅输出退出码",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别（默认 INFO）",
    )

    return parser


def _setup_logging(log_level: str) -> None:
    """初始化文件日志 handler."""
    get_logger(
        base_path=LOGGING_DIR,
        log_type="eval_model",
        log_level=getattr(logging, log_level),
        temp_log=False,
    )


def _build_cli_args(args: argparse.Namespace) -> Dict[str, Any]:
    """从 argparse namespace 提取 CLI 参数字典."""
    raw = vars(args).copy()
    # 排除非配置字段
    for key in (
        "yaml_path",
        "weights",
        "no_pre_validate",
        "json_path",
        "quiet",
        "log_level",
    ):
        raw.pop(key, None)
    return {k: v for k, v in raw.items() if v is not None}


def _write_json(path: Path, metrics_dict: dict) -> None:
    """将指标字典写为 JSON 文件."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics_dict, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logging.getLogger(__name__).info("评估报告已写入: %s", path)


def main() -> int:
    """odp-eval CLI 主入口."""
    parser = build_parser()
    args = parser.parse_args()

    _setup_logging(args.log_level)
    log = logging.getLogger("odp_platform.cli.eval_model")

    if not args.quiet:
        log.info("启动 odp-eval")

    # 权重必须通过 --weights 或 yaml 提供
    if not args.weights:
        log.warning("未指定 --weights，将由 yaml 配置的 model 字段决定")

    cli_args = _build_cli_args(args)
    if not args.quiet:
        log.info("CLI 参数: %s", {k: v for k, v in cli_args.items()})

    try:
        service = ValService()
        result = service.evaluate(
            weights=args.weights,
            yaml_path=args.yaml_path,
            cli_args=cli_args,
            no_pre_validate=args.no_pre_validate,
        )
    except KeyboardInterrupt:
        log.warning("用户中断 (Ctrl+C)")
        return 130

    # ── JSON 输出 ──
    if args.json_path and result.metrics:
        _write_json(Path(args.json_path), result.metrics.to_dict())

    # ── 结果汇报 ──
    if not args.quiet:
        if result.success:
            m = result.metrics
            if m:
                log.info("✓ 评估成功 | mAP@0.5=%.4f | mAP@0.5:0.95=%.4f | F1=%.4f",
                         m.mAP50, m.mAP50_95, m.f1_score)
            else:
                log.info("✓ 评估成功")
        else:
            log.error("✗ 评估失败: %s", result.error)

    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
