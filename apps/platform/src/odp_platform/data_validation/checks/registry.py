from __future__ import annotations

import importlib
import logging
import pkgutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Tuple

from odp_platform.data_validation.checks.contracts import CheckContext, CheckResult
from odp_platform.common.constants import Task

logger = logging.getLogger(__name__)

CheckFunc = Callable[[CheckContext], CheckResult]


@dataclass(frozen=True)
class CheckEntry:
    func: CheckFunc
    supported_tasks: Tuple[str, ...]
    order: int = 100

    def supports(self, task: str) -> bool:
        return task in self.supported_tasks


_REGISTRY: Dict[str, CheckEntry] = {}
_LAZY_INITIALIZED = False
_SUPPORT_MODULES = {
    "contracts",
    "exit_codes",
    "registry",
    "renderer",
    "service",
    "snapshot",
}


def register_check(
    name: str,
    *,
    supported_tasks: Tuple[str, ...] = (Task.DETECT,),
    order: int = 100,
) -> Callable[[CheckFunc], CheckFunc]:
    def decorator(func: CheckFunc) -> CheckFunc:
        if name in _REGISTRY:
            logger.warning(f"check {name} 被重复注册, 后者覆盖前者")
        _REGISTRY[name] = CheckEntry(
            func=func,
            supported_tasks=tuple(supported_tasks),
            order=order,
        )
        return func

    return decorator


def list_checks() -> Dict[str, CheckEntry]:
    _lazy_init()
    return dict(sorted(_REGISTRY.items(), key=lambda item: (item[1].order, item[0])))


def _lazy_init() -> None:
    global _LAZY_INITIALIZED
    if _LAZY_INITIALIZED:
        return

    package_dir = Path(__file__).resolve().parent
    for module_info in pkgutil.iter_modules([str(package_dir)]):
        if module_info.name.startswith("_") or module_info.name in _SUPPORT_MODULES:
            continue
        importlib.import_module(
            f"odp_platform.data_validation.checks.{module_info.name}"
        )

    _LAZY_INITIALIZED = True
