from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from odp_platform.common.config_log import log_effective_config, log_override_chains
from odp_platform.common.constants import Task
from odp_platform.common.log_rename import rename_log_to_save_dir
from odp_platform.common.logging_utils import get_logger
from odp_platform.common.model_path import discover_best_model, resolve_model_path
from odp_platform.common.paths import (
    DATASET_CONFIGS_DIR,
    LOGGING_DIR,
    RUNS_DIR,
    dataset_yaml_path,
)
from odp_platform.common.result import TrainMetrics, log_train_metrics
from odp_platform.training.archive import archive_checkpoints
from odp_platform.data_validation.checks import ValidationReport, validate_dataset
from odp_platform.runtime_config import ConfigMerger, YOLOTrainConfig, build_train_config

logger = logging.getLogger(__name__)


def _find_project_log_path() -> Path | None:
    """从 'odp_platform' 根 logger 找 FileHandler 的实际文件路径。

    只读检查，不操作 handler。供 audit JSON 和 TrainResult 使用。
    """
    root = logging.getLogger("odp_platform")
    for h in root.handlers:
        if isinstance(h, logging.FileHandler):
            return Path(h.baseFilename)
    return None


@dataclass(frozen=True)
class TrainResult:
    """训练服务返回值。"""

    success: bool
    exit_code: int
    error: Optional[str] = None
    metrics: Optional[TrainMetrics] = None
    run_dir: Optional[Path] = None
    best_checkpoint: Optional[Path] = None
    last_checkpoint: Optional[Path] = None
    audit_path: Optional[Path] = None
    train_time: Optional[float] = None
    log_path: Optional[Path] = None


class TrainService:
    """训练编排器：配置 -> 可选数据校验 -> 训练 -> 归档 -> 审计。"""

    def train(
        self,
        *,
        yaml_path: Optional[Union[str, Path]] = "train.yaml",
        cli_args: Optional[Mapping[str, Any]] = None,
        no_pre_validate: bool = False,
        academic_plots: bool = False,
        archive: bool = True,
        rename_log: bool = True,
        env_prefix: Optional[str] = "ODP_",
        track_sources: bool = True,
        merge_strategy: str = "shallow",
        none_policy: str = "skip",
    ) -> TrainResult:
        merger: Optional[ConfigMerger] = None
        config: Optional[YOLOTrainConfig] = None
        validation_report: Optional[ValidationReport] = None
        audit_path: Optional[Path] = None
        start = datetime.now()

        try:
            config, merger = build_train_config(
                yaml_path=yaml_path,
                cli_args=dict(cli_args or {}),
                env_prefix=env_prefix,
                track_sources=track_sources,
                merge_strategy=merge_strategy,
                none_policy=none_policy,
            )
            if config is None:
                raise ValueError("训练配置加载失败：未生成有效的 YOLOTrainConfig 实例")

            effective_config = self._build_effective_config(config)
            self._init_logger(effective_config)

            # ── 阶段 1：配置概览 ──
            logger.info("=" * 60)
            logger.info(f"开始 YOLO 训练 (task={effective_config.task})".center(60))
            logger.info("=" * 60)
            logger.info("任务类型:    %s", effective_config.task)
            logger.info("数据集(声明): %s", config.data)
            logger.info("数据集(解析): %s", effective_config.data)
            logger.info("模型(声明):  %s", config.model or "(自动发现)")
            logger.info("模型(解析):  %s", effective_config.model)
            if effective_config.name:
                logger.info("实验名:      %s", effective_config.name)

            logger.info("训练配置来源报告(按来源分组):\n%s", merger.get_source_report())
            logger.info("训练配置覆盖报告(仅被覆盖项):\n%s", merger.get_conflict_report())
            log_effective_config(effective_config, merger)
            log_override_chains(effective_config, merger)

            if academic_plots:
                self._apply_academic_plot_style()

            # ── 阶段 2：数据集预校验 ──
            if not no_pre_validate:
                logger.info("=" * 60)
                logger.info("数据集预校验".center(60))
                logger.info("=" * 60)
                validation_report = validate_dataset(
                    Path(effective_config.data),
                    task=effective_config.task,
                )
                if not validation_report.passed:
                    error = (
                        "训练前数据校验未通过，已中止训练。"
                        f" overall_severity={validation_report.overall_severity.name}"
                    )
                    logger.error(error)
                    audit_path = self._write_audit(
                        config=effective_config,
                        merger=merger,
                        validation_report=validation_report,
                        run_dir=self._planned_run_dir(effective_config),
                        metrics=None,
                        archived={},
                        success=False,
                        error=error,
                        train_time=(datetime.now() - start).total_seconds(),
                    )
                    return TrainResult(
                        success=False,
                        exit_code=2,
                        error=error,
                        audit_path=audit_path,
                        train_time=(datetime.now() - start).total_seconds(),
                        log_path=_find_project_log_path(),
                    )

            # ── 阶段 3：执行训练 ──
            logger.info("=" * 60)
            logger.info("启动训练".center(60))
            logger.info("=" * 60)
            training_output = self._run_training(effective_config)
            run_dir = self._extract_run_dir(training_output, effective_config)

            # ── 阶段 4：整理输出 ──
            model_stem = Path(str(effective_config.model)).stem

            if rename_log:
                rename_log_to_save_dir(run_dir, model_stem)

            archived: Dict[str, Path] = {}
            if archive:
                archived = self._archive_checkpoints(run_dir, model_stem, effective_config.task)

            # ── 阶段 5：结果指标 ──
            logger.info("=" * 60)
            logger.info("训练完成".center(60))
            logger.info("=" * 60)
            metrics = self._extract_metrics(training_output)
            log_train_metrics(metrics)

            # ── 阶段 6：审计快照 ──
            train_time = (datetime.now() - start).total_seconds()
            log_path = _find_project_log_path()
            audit_path = self._write_audit(
                config=effective_config,
                merger=merger,
                validation_report=validation_report,
                run_dir=run_dir,
                metrics=metrics,
                archived=archived,
                success=True,
                error=None,
                train_time=train_time,
                log_path=log_path,
            )

            # ── 收尾 ──
            logger.info("训练总耗时: %.2f 秒", train_time)
            logger.info("输出目录:   %s", run_dir)
            best_pt = archived.get("best") or (run_dir / "weights" / "best.pt")
            logger.info("最佳权重:   %s", best_pt)
            if log_path:
                logger.info("本次日志:   %s", log_path)
            logger.info("=" * 60)

            return TrainResult(
                success=True,
                exit_code=0,
                metrics=metrics,
                run_dir=run_dir,
                best_checkpoint=archived.get("best"),
                last_checkpoint=archived.get("last"),
                audit_path=audit_path,
                train_time=train_time,
                log_path=log_path,
            )
        except (FileNotFoundError, ValueError) as exc:
            logger.error("训练失败: %s", exc)
            if config is not None and merger is not None:
                audit_path = self._write_audit(
                    config=config,
                    merger=merger,
                    validation_report=validation_report,
                    run_dir=self._planned_run_dir(config),
                    metrics=None,
                    archived={},
                    success=False,
                    error=str(exc),
                    train_time=(datetime.now() - start).total_seconds(),
                )
            return TrainResult(
                success=False,
                exit_code=2,
                error=str(exc),
                audit_path=audit_path,
                train_time=(datetime.now() - start).total_seconds(),
                log_path=_find_project_log_path(),
            )
        except Exception as exc:  # pragma: no cover - 运行期兜底
            logger.exception("未预期训练错误: %s", exc)
            if config is not None and merger is not None:
                audit_path = self._write_audit(
                    config=config,
                    merger=merger,
                    validation_report=validation_report,
                    run_dir=self._planned_run_dir(config),
                    metrics=None,
                    archived={},
                    success=False,
                    error=str(exc),
                    train_time=(datetime.now() - start).total_seconds(),
                )
            return TrainResult(
                success=False,
                exit_code=1,
                error=str(exc),
                audit_path=audit_path,
                train_time=(datetime.now() - start).total_seconds(),
                log_path=_find_project_log_path(),
            )

    def _build_effective_config(self, config: YOLOTrainConfig) -> YOLOTrainConfig:
        """解析路径并补足输出目录默认值。"""
        updates: Dict[str, Any] = {
            "data": str(self._resolve_dataset_yaml(config.data)),
            "project": config.project or str(RUNS_DIR / config.task),
        }

        if config.model is not None:
            updates["model"] = self._resolve_model_source(config.model)
        else:
            best = discover_best_model()
            updates["model"] = self._resolve_model_source(best)

        if config.name is None and config.experiment_name:
            updates["name"] = config.experiment_name

        return config.model_copy(update=updates)

    def _init_logger(self, config: YOLOTrainConfig) -> None:
        model_name = config.experiment_name or config.name or Path(str(config.model)).stem
        get_logger(
            base_path=LOGGING_DIR,
            log_type="train",
            model_name=model_name,
            temp_log=False,
        )

    def _resolve_dataset_yaml(self, spec: Optional[str]) -> Path:
        if not spec:
            raise ValueError("训练配置缺少 data，请指定数据集 yaml 路径或数据集名")

        candidate = Path(spec)
        if candidate.is_absolute():
            return candidate

        if candidate.suffix in {".yaml", ".yml"}:
            in_configs = DATASET_CONFIGS_DIR / candidate
            if in_configs.exists():
                return in_configs.resolve()
            return candidate.resolve()

        return dataset_yaml_path(spec).resolve()

    def _resolve_model_source(self, spec: str) -> str:
        """委托公共工具 resolve_model_path 解析，返回字符串供配置合并使用。"""
        return str(resolve_model_path(spec))

    def _run_training(self, config: YOLOTrainConfig) -> Any:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - 依赖缺失时更友好的错误
            raise RuntimeError(
                "未安装 ultralytics，无法执行训练。"
                "请先安装训练依赖后再运行 odp-train。"
            ) from exc

        model = YOLO(str(config.model), task=config.task if config.task in Task.all() else None)
        kwargs = config.to_ultralytics_kwargs()
        logger.info("开始训练，参数摘要: task=%s, project=%s, name=%s", config.task, config.project, config.name)
        return model.train(**kwargs)

    def _extract_run_dir(self, training_output: Any, config: YOLOTrainConfig) -> Path:
        save_dir = getattr(training_output, "save_dir", None)
        if save_dir:
            return Path(save_dir)
        return self._planned_run_dir(config)

    def _planned_run_dir(self, config: YOLOTrainConfig) -> Path:
        project = Path(str(config.project or (RUNS_DIR / config.task)))
        name = config.name or config.experiment_name or "exp"
        return project / name

    def _archive_checkpoints(self, run_dir: Path, model_stem: str, task: str) -> Dict[str, Path]:
        """委托公共工具 archive_checkpoints 归档，传入 task 按任务分子目录。"""
        return archive_checkpoints(run_dir, model_stem=model_stem, task=task)

    def _extract_metrics(self, training_output: Any) -> TrainMetrics:
        """委托 common.result.TrainMetrics.from_yolo_results 构造指标快照。"""
        return TrainMetrics.from_yolo_results(training_output)

    def _write_audit(
        self,
        *,
        config: YOLOTrainConfig,
        merger: ConfigMerger,
        validation_report: Optional[ValidationReport],
        run_dir: Path,
        metrics: Optional[TrainMetrics],
        archived: Mapping[str, Path],
        success: bool,
        error: Optional[str],
        train_time: Optional[float] = None,
        log_path: Optional[Path] = None,
    ) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        audit_path = run_dir / "odp_audit.json"
        payload = {
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "success": success,
            "error": error,
            "config_snapshot": config.to_audit_snapshot(),
            "config_sources": merger.to_audit_log(),
            "validation": self._validation_to_dict(validation_report),
            "run_dir": str(run_dir),
            "checkpoints": {key: str(value) for key, value in archived.items()},
            "metrics": metrics.to_dict() if metrics else None,
            "train_time_sec": train_time,
            "log_path": str(log_path) if log_path else None,
        }
        audit_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return audit_path

    def _validation_to_dict(self, report: Optional[ValidationReport]) -> Optional[Dict[str, Any]]:
        if report is None:
            return None
        return {
            "passed": report.passed,
            "overall_severity": report.overall_severity.name,
            "exit_code": report.exit_code,
            "dataset_name": report.summary.dataset_name,
            "total_images": report.summary.total_images,
            "total_labels": report.summary.total_labels,
            "total_objects": report.summary.total_objects,
        }

    def _apply_academic_plot_style(self) -> None:
        try:
            import matplotlib.pyplot as plt
        except Exception:
            logger.warning("academic_plots 已开启，但 matplotlib 不可用，跳过样式设置")
            return

        plt.style.use("seaborn-v0_8-whitegrid")
        logger.info("已应用 academic_plots 学术绘图风格")

def train_yolo(
    *,
    yaml_path: Optional[Union[str, Path]] = "train.yaml",
    cli_args: Optional[Mapping[str, Any]] = None,
    no_pre_validate: bool = False,
    academic_plots: bool = False,
    archive: bool = True,
    rename_log: bool = True,
) -> TrainResult:
    """训练便捷函数。"""
    return TrainService().train(
        yaml_path=yaml_path,
        cli_args=cli_args,
        no_pre_validate=no_pre_validate,
        academic_plots=academic_plots,
        archive=archive,
        rename_log=rename_log,
    )
