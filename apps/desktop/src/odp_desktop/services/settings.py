import json
from dataclasses import dataclass

from PySide6.QtCore import QSettings


@dataclass
class AppSettings:
    base_url: str = ""
    use_mock: bool = True
    timeout_ms: int = 20000
    label_mapping_json: str = '{"person":"人员","car":"汽车","dog":"狗","cat":"猫"}'

    def label_mapping(self) -> dict[str, str]:
        try:
            obj = json.loads(self.label_mapping_json or "{}")
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}


def load_settings() -> AppSettings:
    s = QSettings()
    return AppSettings(
        base_url=str(s.value("base_url", "")),
        use_mock=bool(s.value("use_mock", True, type=bool)),
        timeout_ms=int(s.value("timeout_ms", 20000)),
        label_mapping_json=str(s.value("label_mapping_json", AppSettings().label_mapping_json)),
    )


def save_settings(cfg: AppSettings) -> None:
    s = QSettings()
    s.setValue("base_url", cfg.base_url)
    s.setValue("use_mock", cfg.use_mock)
    s.setValue("timeout_ms", int(cfg.timeout_ms))
    s.setValue("label_mapping_json", cfg.label_mapping_json)

