import json
from dataclasses import dataclass, asdict
from typing import Any

from PySide6.QtCore import QSettings


@dataclass
class HistoryItem:
    ts_ms: int
    task_type: str
    label: str
    engine: str
    elapsed_ms: int | None
    det_count: int


KEY = "history_json"


def load_history() -> list[HistoryItem]:
    s = QSettings()
    raw = str(s.value(KEY, "[]"))
    try:
        arr = json.loads(raw)
        if not isinstance(arr, list):
            return []
        out: list[HistoryItem] = []
        for x in arr:
            if not isinstance(x, dict):
                continue
            out.append(
                HistoryItem(
                    ts_ms=int(x.get("ts_ms", 0)),
                    task_type=str(x.get("task_type", "")),
                    label=str(x.get("label", "")),
                    engine=str(x.get("engine", "")),
                    elapsed_ms=x.get("elapsed_ms", None),
                    det_count=int(x.get("det_count", 0)),
                )
            )
        return out
    except Exception:
        return []


def push_history(item: HistoryItem, max_items: int = 50) -> list[HistoryItem]:
    hist = load_history()
    hist.insert(0, item)
    hist = hist[:max_items]
    s = QSettings()
    s.setValue(KEY, json.dumps([asdict(h) for h in hist], ensure_ascii=False))
    return hist


def clear_history() -> None:
    s = QSettings()
    s.setValue(KEY, "[]")

