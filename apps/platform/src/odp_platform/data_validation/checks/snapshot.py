from __future__ import annotations

import logging
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from odp_platform.data_validation.checks.contracts import (
    DatasetSnapshot,
    DatasetSummary,
    LabelAnnotation,
    SampleRecord,
)
from odp_platform.common.constants import IMAGE_EXTENSIONS
from odp_platform.common.performance_utils import time_it

logger = logging.getLogger(__name__)

SPLITS: Tuple[str, ...] = ("train", "val", "test")


@time_it(logger_instance=logger, name="build_snapshot", iterations=1)
def build_snapshot(yaml_path: Path, cfg: Mapping[str, Any], *, task: str) -> DatasetSnapshot:
    data_root = _resolve_data_root(yaml_path, cfg)
    class_names = _normalize_class_names(cfg.get("names"))
    nc = cfg.get("nc") if isinstance(cfg.get("nc"), int) and cfg.get("nc") > 0 else len(class_names)
    dataset_name = yaml_path.stem

    split_image_counts = {split: 0 for split in SPLITS}
    split_label_counts = {split: 0 for split in SPLITS}
    class_instance_counts: Dict[int, int] = {}
    class_image_sets: Dict[int, set[str]] = {}
    split_class_instance_counts: Dict[str, Dict[int, int]] = {split: {} for split in SPLITS}
    split_class_image_sets: Dict[str, Dict[int, set[str]]] = {split: {} for split in SPLITS}
    samples: List[SampleRecord] = []
    total_objects = 0

    for split in SPLITS:
        split_dir = _resolve_split_dir(data_root, cfg.get(split))
        if split_dir is None or not split_dir.exists():
            continue

        for image_path in _iter_images(split_dir):
            split_image_counts[split] += 1
            label_path = _infer_label_path(image_path)
            label_exists = label_path.exists()
            sample_id = _build_sample_id(image_path, data_root)
            annotations: Tuple[LabelAnnotation, ...] = ()
            label_read_error: Optional[str] = None

            if label_exists:
                split_label_counts[split] += 1
                try:
                    annotations = _parse_label_file(label_path)
                except Exception as exc:
                    label_read_error = str(exc)
                    annotations = ()
                else:
                    total_objects += len(annotations)

                valid_cls_ids = {anno.cls_id for anno in annotations if anno.cls_id is not None}
                for cls_id in valid_cls_ids:
                    class_image_sets.setdefault(cls_id, set()).add(sample_id)
                    split_class_image_sets[split].setdefault(cls_id, set()).add(sample_id)
                for anno in annotations:
                    if anno.cls_id is not None:
                        class_instance_counts[anno.cls_id] = class_instance_counts.get(anno.cls_id, 0) + 1
                        split_class_instance_counts[split][anno.cls_id] = (
                            split_class_instance_counts[split].get(anno.cls_id, 0) + 1
                        )

            samples.append(
                SampleRecord(
                    split=split,
                    image_path=image_path,
                    label_path=label_path if label_exists else None,
                    sample_id=sample_id,
                    annotations=annotations,
                    label_read_error=label_read_error,
                )
            )

    summary = DatasetSummary(
        dataset_name=dataset_name,
        task=task,
        nc=nc,
        class_names=MappingProxyType(dict(class_names)),
        split_image_counts=MappingProxyType(dict(split_image_counts)),
        split_label_counts=MappingProxyType(dict(split_label_counts)),
        class_instance_counts=MappingProxyType(dict(sorted(class_instance_counts.items()))),
        class_image_counts=MappingProxyType(
            {key: len(value) for key, value in sorted(class_image_sets.items())}
        ),
        split_class_instance_counts=MappingProxyType(
            {
                split: MappingProxyType(dict(sorted(counts.items())))
                for split, counts in split_class_instance_counts.items()
            }
        ),
        split_class_image_counts=MappingProxyType(
            {
                split: MappingProxyType(
                    {cls_id: len(sample_ids) for cls_id, sample_ids in sorted(class_sets.items())}
                )
                for split, class_sets in split_class_image_sets.items()
            }
        ),
        total_images=sum(split_image_counts.values()),
        total_labels=sum(split_label_counts.values()),
        total_objects=total_objects,
    )
    return DatasetSnapshot(data_root=data_root, samples=tuple(samples), summary=summary)


def _resolve_data_root(yaml_path: Path, cfg: Mapping[str, Any]) -> Path:
    path_value = cfg.get("path")
    if isinstance(path_value, str) and path_value.strip():
        data_root = Path(path_value)
        if not data_root.is_absolute():
            data_root = (yaml_path.parent / data_root).resolve()
        return data_root
    return yaml_path.parent.resolve()


def _resolve_split_dir(data_root: Path, split_value: Any) -> Optional[Path]:
    if not isinstance(split_value, str) or not split_value.strip():
        return None
    split_dir = Path(split_value)
    if split_dir.is_absolute():
        return split_dir
    return (data_root / split_dir).resolve()


def _normalize_class_names(names: Any) -> Dict[int, str]:
    if isinstance(names, list):
        result: Dict[int, str] = {}
        for idx, value in enumerate(names):
            if isinstance(value, str) and value:
                result[idx] = value
        return result

    if isinstance(names, dict):
        result = {}
        for key, value in names.items():
            if not isinstance(value, str) or not value:
                continue
            if isinstance(key, int):
                result[key] = value
            elif isinstance(key, str) and key.isdigit():
                result[int(key)] = value
        return dict(sorted(result.items()))

    return {}


def _iter_images(split_dir: Path) -> Iterable[Path]:
    for ext in IMAGE_EXTENSIONS:
        for image_path in sorted(split_dir.glob(f"*{ext}")):
            yield image_path


def _infer_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            break
    return Path(*parts[:-1]) / f"{image_path.stem}.txt"


def _parse_label_file(label_path: Path) -> Tuple[LabelAnnotation, ...]:
    annotations: List[LabelAnnotation] = []
    with open(label_path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            parts = tuple(line.split())
            if len(parts) != 5:
                annotations.append(
                    LabelAnnotation(
                        line_no=line_no,
                        raw_line=line,
                        parts=parts,
                        parse_error="field_count",
                    )
                )
                continue
            try:
                cls_id = int(parts[0])
                coords = tuple(float(value) for value in parts[1:5])
            except ValueError:
                annotations.append(
                    LabelAnnotation(
                        line_no=line_no,
                        raw_line=line,
                        parts=parts,
                        parse_error="type_error",
                    )
                )
                continue
            annotations.append(
                LabelAnnotation(
                    line_no=line_no,
                    raw_line=line,
                    parts=parts,
                    cls_id=cls_id,
                    coords=coords,
                )
            )
    return tuple(annotations)


def _build_sample_id(image_path: Path, data_root: Path) -> str:
    try:
        relative = image_path.resolve().relative_to(data_root.resolve())
        parts = list(relative.parts)
    except ValueError:
        return image_path.resolve().as_posix()

    if len(parts) >= 3 and parts[0] == "images" and parts[1] in SPLITS:
        return Path(*parts[2:]).as_posix()
    return relative.as_posix()
