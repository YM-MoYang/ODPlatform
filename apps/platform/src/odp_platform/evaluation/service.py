from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from odp_platform.common.constants import Task
from odp_platform.common.logging_utils import get_logger
from odp_platform.common.model_path import resolve_model_path
from odp_platform.common.paths import (
    CHECKPOINTS_DIR,
    DATASET_CONFIGS_DIR,
    LOGGING_DIR,
    PRETRAINED_MODELS_DIR,
    RUNS_DIR,
    dataset_yaml_path,
)
from odp_platform.common.string_utils import (
    format_table_row,
    format_table_separator,
    pad_to_width,
)
from odp_platform.data_validation.checks import ValidationReport, validate_dataset
from odp_platform.runtime_config import (
    ConfigMerger,
    YOLOValConfig,
    build_val_config,
)

logger = logging.getLogger(__name__)

# ============================================================================
# 内部工具
# ============================================================================


def _safe_float(value: Any, default: float = math.nan) -> float:
    """numpy scalar / None / 字符串 → float，失败返回 NaN."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _resolve_dataset_path(spec: Optional[str]) -> Path:
    """解析数据集路径（与 TrainService._resolve_dataset_yaml 同构）."""
    if not spec:
        raise ValueError("缺少 data 参数，请指定数据集 yaml 路径或数据集名")

    candidate = Path(spec)
    if candidate.is_absolute():
        return candidate

    if candidate.suffix in {".yaml", ".yml"}:
        in_configs = DATASET_CONFIGS_DIR / candidate
        if in_configs.exists():
            return in_configs.resolve()
        return candidate.resolve()

    return dataset_yaml_path(spec).resolve()


# ============================================================================
# 指标数据结构
# ============================================================================


@dataclass(frozen=True)
class PerClassAP:
    """单类别平均精度."""

    ap50: float
    ap50_95: float


@dataclass(frozen=True)
class ValSpeed:
    """验证速度（ms/image）."""

    preprocess: float
    inference: float
    postprocess: float
    total: float


@dataclass(frozen=True)
class ValMetrics:
    """评估指标结构化快照（frozen，可安全传给 audit / JSON）.

    字段设计：
      - 整体指标：mAP50 / mAP50-95 / Precision / Recall / F1 / Fitness
      - 每类指标：per_class[class_name] → PerClassAP
      - 速度：ValSpeed
    """

    task: str
    model_path: Path
    dataset: str
    split: str
    timestamp: str
    mAP50: float
    mAP50_95: float
    precision: float
    recall: float
    f1_score: float
    fitness: float
    per_class: dict[str, PerClassAP] = field(default_factory=dict)
    speed: ValSpeed = field(
        default_factory=lambda: ValSpeed(
            preprocess=math.nan,
            inference=math.nan,
            postprocess=math.nan,
            total=math.nan,
        )
    )

    @classmethod
    def from_yolo_results(
        cls,
        results: Any,
        *,
        model_path: Path,
        dataset: str,
        split: str = "val",
        task: str | None = None,
    ) -> "ValMetrics":
        """从 ultralytics model.val() 返回的 Results 对象构造 ValMetrics.

        Args:
            results:     ultralytics model.val() 返回值
            model_path:  权重文件路径
            dataset:     数据集名
            split:       数据集划分（val / test）
            task:        任务类型（detect / segment），不传时自动从 results 推断
        """
        # 任务类型：显式传入 > results.task > 从模型路径推断
        if task is None:
            task = getattr(results, "task", None)
            if not task or task == "unknown":
                # model.val() 返回值可能没 task 属性，从 results 的其他字段推断
                task = getattr(results, "task_name", None)
            if not task:
                # 最后兜底：从 save_dir 路径推断
                save_dir = str(getattr(results, "save_dir", ""))
                if "segment" in save_dir:
                    task = "segment"
                else:
                    task = "detect"

        # ── 速度 ──
        speed_raw = getattr(results, "speed", {}) or {}
        preprocess = _safe_float(speed_raw.get("preprocess"))
        inference = _safe_float(speed_raw.get("inference"))
        postprocess = _safe_float(speed_raw.get("postprocess"))
        valid_speeds = [v for v in [preprocess, inference, postprocess] if not math.isnan(v)]
        total = sum(valid_speeds) if valid_speeds else math.nan

        # ── results_dict 中的整体指标 ──
        results_dict = getattr(results, "results_dict", {}) or {}
        mAP50 = _safe_float(results_dict.get("metrics/mAP50(B)"))
        mAP50_95 = _safe_float(results_dict.get("metrics/mAP50-95(B)"))
        precision = _safe_float(results_dict.get("metrics/precision(B)"))
        recall = _safe_float(results_dict.get("metrics/recall(B)"))

        # F1 由 P/R 计算
        if not math.isnan(precision) and not math.isnan(recall) and (precision + recall) > 0:
            f1_score = 2 * precision * recall / (precision + recall)
        else:
            f1_score = math.nan

        # Fitness（训练时有，验证时可能没有）
        fitness = _safe_float(getattr(results, "fitness", None))

        # ── 每类 AP ──
        per_class: dict[str, PerClassAP] = {}
        names = getattr(results, "names", {}) or {}
        maps = getattr(results, "maps", None)
        if names and maps is not None and hasattr(maps, "size") and maps.size > 0:
            import numpy as np

            # maps 形状: (num_classes,) — mAP@0.5:0.95
            for idx, class_name in names.items():
                if idx < maps.size:
                    per_class[class_name] = PerClassAP(
                        ap50=math.nan,  # ultralytics val 不直接返回每类 AP50
                        ap50_95=_safe_float(maps[idx]),
                    )

        # ── 尝试从 box.maps 获取每类 AP50 ──
        box = getattr(results, "box", None)
        if box is not None:
            maps50 = getattr(box, "maps", None)  # mAP@0.5 per class
            if maps50 is not None and hasattr(maps50, "size") and maps50.size > 0:
                for idx, class_name in names.items():
                    if idx < maps50.size:
                        if class_name in per_class:
                            per_class[class_name] = PerClassAP(
                                ap50=_safe_float(maps50[idx]),
                                ap50_95=per_class[class_name].ap50_95,
                            )
                        else:
                            per_class[class_name] = PerClassAP(
                                ap50=_safe_float(maps50[idx]),
                                ap50_95=math.nan,
                            )

        return cls(
            task=task,
            model_path=model_path,
            dataset=dataset,
            split=split,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            mAP50=mAP50,
            mAP50_95=mAP50_95,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            fitness=fitness,
            per_class=per_class,
            speed=ValSpeed(
                preprocess=preprocess,
                inference=inference,
                postprocess=postprocess,
                total=total,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """转字典，NaN → None，Path → str，可直接 json.dumps."""

        def _clean(v: float) -> float | None:
            return None if isinstance(v, float) and math.isnan(v) else v

        return {
            "task": self.task,
            "model_path": str(self.model_path),
            "dataset": self.dataset,
            "split": self.split,
            "timestamp": self.timestamp,
            "mAP50": _clean(self.mAP50),
            "mAP50_95": _clean(self.mAP50_95),
            "precision": _clean(self.precision),
            "recall": _clean(self.recall),
            "f1_score": _clean(self.f1_score),
            "fitness": _clean(self.fitness),
            "per_class": {
                name: {
                    "ap50": _clean(pc.ap50),
                    "ap50_95": _clean(pc.ap50_95),
                }
                for name, pc in self.per_class.items()
            },
            "speed": {
                "preprocess": _clean(self.speed.preprocess),
                "inference": _clean(self.speed.inference),
                "postprocess": _clean(self.speed.postprocess),
                "total": _clean(self.speed.total),
            },
        }


# ============================================================================
# 评估结果
# ============================================================================


@dataclass(frozen=True)
class ValResult:
    """评估服务返回值（与 TrainResult 同构）."""

    success: bool
    exit_code: int  # 0 成功 / 1 用户错误 / 2 系统错误
    error: Optional[str] = None
    metrics: Optional[ValMetrics] = None
    run_dir: Optional[Path] = None
    val_time: Optional[float] = None  # 秒


# ============================================================================
# 控制台输出
# ============================================================================


def _log_val_metrics(
    metrics: ValMetrics,
    *,
    section_width: int = 60,
    key_width: int = 22,
) -> None:
    """将 ValMetrics 以 CJK 感知表格打印到 logger.

    输出 5 个区块：基本信息 / 整体指标 / 推理速度 / 每类 AP 排行 / 汇总.
    """
    line = "=" * section_width
    thin = "-" * section_width

    logger.info(line)
    logger.info("评估结果".center(section_width - 6))  # 减去中文宽度差异
    logger.info(line)

    # ── 1. 基本信息 ──
    logger.info("基本信息")
    logger.info(thin)
    logger.info("  %s: %s", pad_to_width("任务类型", key_width), metrics.task)
    logger.info("  %s: %s", pad_to_width("模型权重", key_width), metrics.model_path.name)
    logger.info("  %s: %s", pad_to_width("数据集", key_width), metrics.dataset)
    logger.info("  %s: %s", pad_to_width("划分", key_width), metrics.split)
    logger.info("  %s: %s", pad_to_width("时间戳", key_width), metrics.timestamp)

    # ── 2. 整体指标 ──
    logger.info("")
    logger.info("整体指标")
    logger.info(thin)

    def _fmt(v: float) -> str:
        return f"{v:.4f}" if not math.isnan(v) else "N/A"

    logger.info("  %s: %s", pad_to_width("mAP@0.5", key_width), _fmt(metrics.mAP50))
    logger.info("  %s: %s", pad_to_width("mAP@0.5:0.95", key_width), _fmt(metrics.mAP50_95))
    logger.info("  %s: %s", pad_to_width("Precision(B)", key_width), _fmt(metrics.precision))
    logger.info("  %s: %s", pad_to_width("Recall(B)", key_width), _fmt(metrics.recall))
    logger.info("  %s: %s", pad_to_width("F1-Score", key_width), _fmt(metrics.f1_score))
    if not math.isnan(metrics.fitness):
        logger.info("  %s: %s", pad_to_width("Fitness", key_width), _fmt(metrics.fitness))

    # ── 3. 推理速度 ──
    logger.info("")
    logger.info("推理速度 (ms/image)")
    logger.info(thin)
    for label, key in [
        ("预处理", "preprocess"),
        ("推理", "inference"),
        ("后处理", "postprocess"),
        ("总计", "total"),
    ]:
        val = getattr(metrics.speed, key, math.nan)
        logger.info("  %s: %s ms", pad_to_width(label, key_width), _fmt(val))

    # ── 4. 每类 AP ──
    if metrics.per_class:
        logger.info("")
        logger.info("每类 AP@0.5:0.95 (Box)")
        logger.info(thin)

        # 按 ap50_95 降序排列
        sorted_classes = sorted(
            metrics.per_class.items(),
            key=lambda kv: kv[1].ap50_95 if not math.isnan(kv[1].ap50_95) else -1,
            reverse=True,
        )

        # 表头
        col_widths = [26, 14, 14, 5]
        col_aligns = ["left", "right", "right", "right"]
        logger.info(
            "  "
            + format_table_row(
                ["类别", "AP@0.5", "AP@0.5:0.95", "排名"],
                col_widths,
                col_aligns,
            )
        )
        logger.info("  " + format_table_separator(col_widths, "-"))

        for rank, (name, pc) in enumerate(sorted_classes, 1):
            logger.info(
                "  "
                + format_table_row(
                    [name, _fmt(pc.ap50), _fmt(pc.ap50_95), str(rank)],
                    col_widths,
                    col_aligns,
                )
            )

    # ── 5. 汇总 ──
    logger.info("")
    logger.info(line)
    class_count = len(metrics.per_class)
    logger.info(
        "共 %d 个类别 | mAP@0.5=%s | mAP@0.5:0.95=%s",
        class_count,
        _fmt(metrics.mAP50),
        _fmt(metrics.mAP50_95),
    )
    logger.info(line)


# ============================================================================
# ValService 编排器
# ============================================================================


class ValService:
    """评估编排器：配置 → 权重解析 → （可选）数据校验 → 验证 → 指标收集.

    与训练 TrainService 高度同构，关键差异：
      - 权重解析优先 CHECKPOINTS_DIR
      - 不设 archive
      - 使用 build_val_config 而非 build_train_config
    """

    def evaluate(
        self,
        *,
        weights: Union[str, Path],
        yaml_path: Optional[Union[str, Path]] = "val.yaml",
        cli_args: Optional[Mapping[str, Any]] = None,
        no_pre_validate: bool = False,
        env_prefix: Optional[str] = "ODP_",
        track_sources: bool = True,
        merge_strategy: str = "shallow",
        none_policy: str = "skip",
    ) -> ValResult:
        """执行模型评估.

        Args:
            weights:         权重文件路径或归档文件名
                             - 绝对路径 → 直接使用
                             - 文件名 → 优先在 CHECKPOINTS_DIR 查找
            yaml_path:       val 配置文件路径
            cli_args:        CLI 参数字典（与 yaml 合并）
            no_pre_validate: 跳过评估前的数据校验
            env_prefix:      环境变量前缀
            track_sources:   是否追踪配置来源
            merge_strategy:  合并策略
            none_policy:     None 值策略

        Returns:
            ValResult: success + metrics | error
        """
        merger: Optional[ConfigMerger] = None
        config: Optional[YOLOValConfig] = None
        validation_report: Optional[ValidationReport] = None
        start = datetime.now()

        try:
            # ── 阶段 1：解析权重 ──
            model_path = resolve_model_path(
                str(weights),
                search_dirs=[CHECKPOINTS_DIR, PRETRAINED_MODELS_DIR],
            )
            logger.info("权重文件: %s", model_path)

            # ── 阶段 2：加载配置 ──
            config, merger = build_val_config(
                yaml_path=yaml_path,
                cli_args=dict(cli_args or {}),
                env_prefix=env_prefix,
                track_sources=track_sources,
                merge_strategy=merge_strategy,
                none_policy=none_policy,
            )
            if config is None:
                raise ValueError("评估配置加载失败：未生成有效的 YOLOValConfig 实例")

            data_path = config.data or cli_args.get("data") if cli_args else None  # type: ignore[union-attr]
            if not data_path:
                raise ValueError("缺少 data 参数，请通过 yaml 或 CLI 指定数据集")

            resolved_data = str(_resolve_dataset_path(data_path))

            # ── 阶段 3：初始化日志 ──
            self._init_logger(config)

            logger.info("=" * 60)
            logger.info("开始模型评估".center(56))
            logger.info("=" * 60)
            logger.info("权重:     %s", model_path)
            logger.info("数据集:   %s", resolved_data)
            logger.info("划分:     %s", config.split)
            logger.info("任务:     %s", config.task)
            if config.name:
                logger.info("实验名:   %s", config.name)

            # ── 阶段 4：数据预校验（可选）──
            if not no_pre_validate:
                logger.info("=" * 60)
                logger.info("数据集预校验".center(56))
                logger.info("=" * 60)
                validation_report = validate_dataset(
                    Path(resolved_data),
                    task=config.task,
                )
                if not validation_report.passed:
                    error = (
                        "评估前数据校验未通过，已中止。"
                        f" overall_severity={validation_report.overall_severity.name}"
                    )
                    logger.error(error)
                    return ValResult(
                        success=False,
                        exit_code=2,
                        error=error,
                        val_time=(datetime.now() - start).total_seconds(),
                    )

            # ── 阶段 5：加载模型并执行验证 ──
            logger.info("=" * 60)
            logger.info("执行验证".center(56))
            logger.info("=" * 60)
            results = self._run_validation(model_path, config, resolved_data)

            # ── 阶段 6：提取指标 ──
            run_dir = Path(getattr(results, "save_dir", RUNS_DIR / config.task))
            metrics = ValMetrics.from_yolo_results(
                results,
                model_path=model_path,
                dataset=Path(resolved_data).stem,
                split=config.split,
                task=config.task,
            )

            # ── 阶段 7：控制台输出 ──
            _log_val_metrics(metrics)

            # ── 阶段 8：返回 ──
            val_time = (datetime.now() - start).total_seconds()
            logger.info("评估总耗时: %.2f 秒", val_time)

            return ValResult(
                success=True,
                exit_code=0,
                metrics=metrics,
                run_dir=run_dir,
                val_time=val_time,
            )

        except (FileNotFoundError, ValueError) as exc:
            logger.error("评估失败: %s", exc)
            return ValResult(
                success=False,
                exit_code=1,
                error=str(exc),
                val_time=(datetime.now() - start).total_seconds(),
            )
        except Exception as exc:  # pragma: no cover - 运行期兜底
            logger.exception("未预期评估错误: %s", exc)
            return ValResult(
                success=False,
                exit_code=2,
                error=str(exc),
                val_time=(datetime.now() - start).total_seconds(),
            )

    def _init_logger(self, config: YOLOValConfig) -> None:
        """初始化评估日志（与训练同构）."""
        model_name = config.experiment_name or config.name or "eval"
        get_logger(
            base_path=LOGGING_DIR,
            log_type="eval",
            model_name=model_name,
            temp_log=False,
        )

    def _run_validation(
        self,
        model_path: Path,
        config: YOLOValConfig,
        resolved_data: str,
    ) -> Any:
        """加载 YOLO 模型并执行验证."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "未安装 ultralytics，无法执行评估。"
                "请先安装训练依赖后再运行。"
            ) from exc

        model = YOLO(str(model_path))
        kwargs = config.to_ultralytics_kwargs()
        # 注入解析后的 data 路径
        kwargs["data"] = resolved_data
        logger.info(
            "开始验证，参数: task=%s, split=%s, imgsz=%s, batch=%s",
            config.task,
            config.split,
            config.imgsz,
            config.batch,
        )
        results = model.val(**kwargs)

        # ── 用 BeautifyVisualizer 重绘 batch 图片（有色框 + 侧边栏图例）──
        try:
            save_dir = Path(getattr(results, "save_dir", ""))
            raw_batch = config.batch
            bs = raw_batch if isinstance(raw_batch, int) and raw_batch > 0 else 16
            _regenerate_val_batch_plots(
                save_dir=save_dir,
                data_yaml_path=resolved_data,
                model_path=model_path,
                class_names=list(model.names.values()),
                batch_size=bs,
            )
        except Exception:
            logger.warning("BeautifyVisualizer 重绘验证 batch 图时出错（不影响评估结果）", exc_info=True)

        return results


# ============================================================================
# 验证 batch 图重绘 — 用 BeautifyVisualizer 替换 ultralytics 原生绘图
# ============================================================================


def _read_val_image_list(data_yaml_path: str) -> list[Path]:
    """从数据集 YAML 解析验证集图像路径列表（排序后返回）。"""
    import yaml as _yaml

    with open(data_yaml_path, encoding="utf-8") as f:
        data_config = _yaml.safe_load(f)

    base_path = Path(data_config.get("path", ""))
    val_spec = data_config.get("val", "val/images")

    # val 可能是目录路径（含图像）或 .txt 文件（每行一个图像路径）
    val_path = Path(val_spec)
    if not val_path.is_absolute():
        val_path = base_path / val_path

    img_paths: list[Path] = []
    if val_path.is_file() and val_path.suffix == ".txt":
        # 文本文件：每行一个图像路径
        with open(val_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                p = Path(line)
                if not p.is_absolute():
                    p = base_path / p
                img_paths.append(p)
    elif val_path.is_dir():
        # 目录：扫描图像文件
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            img_paths.extend(val_path.glob(ext))
    else:
        # 可能是相对于 base_path 的目录
        alt = base_path / val_spec
        if alt.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                img_paths.extend(alt.glob(ext))

    # 去重排序
    seen = set()
    unique: list[Path] = []
    for p in sorted(img_paths, key=lambda x: x.stem):
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _read_yolo_labels(
    label_path: Path,
    class_names: list[str],
    img_w: int,
    img_h: int,
) -> "list":
    """读取 YOLO 格式标签文件，返回 Detection 列表（xyxy 像素坐标）。"""
    from odp_platform.visualization import Detection

    dets: list[Detection] = []
    if not label_path.exists():
        return dets

    for line in label_path.read_text(encoding="utf-8").strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        x_center = float(parts[1]) * img_w
        y_center = float(parts[2]) * img_h
        bw = float(parts[3]) * img_w
        bh = float(parts[4]) * img_h
        x1 = x_center - bw / 2
        y1 = y_center - bh / 2
        x2 = x_center + bw / 2
        y2 = y_center + bh / 2

        class_name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        dets.append(Detection(
            x1=x1, y1=y1, x2=x2, y2=y2,
            class_name=class_name,
            confidence=1.0,  # 真实标签置信度视为 1.0
            class_id=cls_id,
        ))
    return dets


def _make_image_grid(images: list, cols: int = 4) -> "np.ndarray":
    """将多张图像拼成网格；不满足整行时用黑底填充。"""
    import cv2
    import numpy as np

    if not images:
        return np.zeros((200, 200, 3), dtype=np.uint8)

    n = len(images)
    rows = (n + cols - 1) // cols

    # 统一尺寸：取所有图中最小的宽高
    h = min(img.shape[0] for img in images)
    w = min(img.shape[1] for img in images)
    h = max(h, 1)
    w = max(w, 1)

    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        resized = cv2.resize(img, (w, h))
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = resized

    return grid


def _regenerate_val_batch_plots(
    save_dir: Path,
    data_yaml_path: str,
    model_path: Path,
    class_names: list[str],
    batch_size: int = 16,
    num_batches: int = 3,
    viz_mode: str = "legend",
) -> None:
    """用 BeautifyVisualizer 重新生成验证集 batch 预览图。

    在 model.val() 之后调用，读取 val 图像 + 真实标签 + 模型预测，
    以 legend 模式（不同颜色框 + 侧边栏图例）重绘并覆盖 ultralytics 原生图。

    注意：model.val() 会 fuse 模型导致后续单张推理出现
    "Inference tensors do not track version counter" 错误，
    因此这里重新创建模型实例来做逐张预测。
    """
    import cv2
    import torch

    from odp_platform.visualization import BeautifyVisualizer, DrawStyle, translate

    if not save_dir.exists():
        logger.warning("验证输出目录不存在，跳过 batch 图重绘")
        return

    # 重新创建模型实例以避免 val() 后 fused 模型导致的 version counter 错误
    try:
        from ultralytics import YOLO
        model = YOLO(str(model_path))
    except ImportError:
        logger.warning("无法导入 ultralytics，跳过 batch 图重绘")
        return
    except Exception:
        logger.warning("模型重新加载失败，跳过 batch 图重绘", exc_info=True)
        return

    # 获取验证图像列表
    img_paths = _read_val_image_list(data_yaml_path)
    if not img_paths:
        logger.warning("验证集图像列表为空，跳过 batch 图重绘")
        return

    max_imgs = num_batches * batch_size
    img_paths = img_paths[:max_imgs]
    logger.info(
        "BeautifyVisualizer: 准备重绘 %d 张验证图 (%d 批 × %d)",
        len(img_paths), num_batches, batch_size,
    )

    # 构建中英文映射
    label_mapping = {name: translate(name) for name in class_names}

    # 创建美化器
    viz = BeautifyVisualizer(
        labels=class_names,
        label_mapping=label_mapping,
    )

    # 逐批处理
    pred_annotated: list = []
    label_annotated: list = []

    for idx, img_path in enumerate(img_paths):
        img = cv2.imread(str(img_path))
        if img is None:
            logger.debug("无法读取图像 %s，跳过", img_path)
            continue

        h, w = img.shape[:2]
        style = DrawStyle.from_image_size(h, w)

        # ── 真实标签 ──
        label_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        gt_dets = _read_yolo_labels(label_path, class_names, w, h)
        label_img = viz.draw(img.copy(), gt_dets, style=style,
                             use_label_mapping=True, mode=viz_mode)
        label_annotated.append(label_img)

        # ── 模型预测 ──
        # 用文件路径而非 numpy 数组，兼容 ultralytics 各种版本
        # 使用 torch.inference_mode() 避免 fused 模型的 version counter 错误
        try:
            with torch.inference_mode():
                pred_results = model(str(img_path), verbose=False)
            boxes = pred_results[0].boxes if pred_results else None
            if boxes is not None and len(boxes) > 0:
                cls_list = [int(c) for c in boxes.cls.cpu().tolist()]
                pred_dets = BeautifyVisualizer.from_yolo_results(
                    boxes=boxes.xyxy.cpu().numpy(),
                    confidences=boxes.conf.cpu().numpy(),
                    labels=[class_names[c] if c < len(class_names) else f"class_{c}" for c in cls_list],
                    class_ids=cls_list,
                )
            else:
                pred_dets = []
        except Exception:
            logger.exception("预测 %s 失败，使用空结果", img_path.stem)
            pred_dets = []

        pred_img = viz.draw(img.copy(), pred_dets, style=style,
                             use_label_mapping=True, mode=viz_mode)
        pred_annotated.append(pred_img)

    # 按 batch 拼接网格并保存
    cols = 4 if batch_size >= 4 else batch_size
    for batch_i in range(num_batches):
        start = batch_i * batch_size
        end = min(start + batch_size, len(pred_annotated))
        if start >= len(pred_annotated):
            break

        pred_grid = _make_image_grid(pred_annotated[start:end], cols=cols)
        label_grid = _make_image_grid(label_annotated[start:end], cols=cols)

        cv2.imwrite(str(save_dir / f"val_batch{batch_i}_pred.jpg"), pred_grid)
        cv2.imwrite(str(save_dir / f"val_batch{batch_i}_labels.jpg"), label_grid)
        logger.info(
            "  已重绘 batch%d: pred=%s, labels=%s",
            batch_i,
            save_dir / f"val_batch{batch_i}_pred.jpg",
            save_dir / f"val_batch{batch_i}_labels.jpg",
        )

    logger.info("BeautifyVisualizer 验证 batch 图重绘完成（模式=%s）", viz_mode)


# ============================================================================
# 便捷函数
# ============================================================================


def evaluate_yolo(
    *,
    weights: Union[str, Path],
    data: Optional[str] = None,
    yaml_path: Optional[Union[str, Path]] = "val.yaml",
    split: Optional[str] = None,
    no_pre_validate: bool = False,
) -> ValResult:
    """评估 YOLO 模型的便捷函数.

    Args:
        weights:         权重文件路径或归档文件名
        data:            数据集 yaml 路径或数据集名
        yaml_path:       val 配置文件路径
        split:           数据集划分（val / test），覆盖 yaml 配置
        no_pre_validate: 跳过数据校验

    Returns:
        ValResult

    使用示例::

        r = evaluate_yolo(weights="best.pt", data="PKLot")
        if r.success:
            print(f"mAP@0.5: {r.metrics.mAP50:.4f}")
    """
    cli_args: dict[str, Any] = {}
    if data is not None:
        cli_args["data"] = data
    if split is not None:
        cli_args["split"] = split

    return ValService().evaluate(
        weights=weights,
        yaml_path=yaml_path,
        cli_args=cli_args or None,
        no_pre_validate=no_pre_validate,
    )
