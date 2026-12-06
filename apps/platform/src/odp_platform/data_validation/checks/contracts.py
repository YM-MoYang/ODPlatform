from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


class CheckSeverity(IntEnum):
    INFO = 0
    WARNING = 1
    ERROR = 2


@dataclass(frozen=True)
class CheckResult:
    name: str
    severity: CheckSeverity
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.severity != CheckSeverity.ERROR


@dataclass(frozen=True)
class LabelAnnotation:
    line_no: int
    raw_line: str
    parts: Tuple[str, ...]
    cls_id: Optional[int] = None
    coords: Optional[Tuple[float, float, float, float]] = None
    parse_error: Optional[str] = None


@dataclass(frozen=True)
class SampleRecord:
    split: str
    image_path: Path
    label_path: Optional[Path]
    sample_id: str
    annotations: Tuple[LabelAnnotation, ...] = ()
    label_read_error: Optional[str] = None


@dataclass(frozen=True)
class DatasetSummary:
    dataset_name: str
    task: str
    nc: int
    class_names: Mapping[int, str]
    split_image_counts: Mapping[str, int]
    split_label_counts: Mapping[str, int]
    class_instance_counts: Mapping[int, int]
    class_image_counts: Mapping[int, int]
    split_class_instance_counts: Mapping[str, Mapping[int, int]]
    split_class_image_counts: Mapping[str, Mapping[int, int]]
    total_images: int
    total_labels: int
    total_objects: int


@dataclass(frozen=True)
class DatasetSnapshot:
    data_root: Path
    samples: Tuple[SampleRecord, ...]
    summary: DatasetSummary


@dataclass(frozen=True)
class CheckContext:
    yaml_path: Path
    task: str
    cfg: Mapping[str, Any]
    snapshot: DatasetSnapshot
    yaml_exists: bool
    yaml_load_error: Optional[str] = None
    yaml_top_level_type: Optional[str] = None


@dataclass(frozen=True)
class ValidationReport:
    summary: DatasetSummary
    results: Sequence[CheckResult]

    @property
    def overall_severity(self) -> CheckSeverity:
        if not self.results:
            return CheckSeverity.INFO
        return max(result.severity for result in self.results)

    @property
    def passed(self) -> bool:
        return self.overall_severity != CheckSeverity.ERROR

    @property
    def exit_code(self) -> int:
        return {
            CheckSeverity.INFO: 0,
            CheckSeverity.WARNING: 1,
            CheckSeverity.ERROR: 2,
        }[self.overall_severity]
