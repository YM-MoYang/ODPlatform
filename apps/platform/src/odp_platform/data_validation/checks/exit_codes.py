from __future__ import annotations

from odp_platform.data_validation.checks.contracts import CheckSeverity


def exit_code_from_severity(severity: CheckSeverity) -> int:
    return {
        CheckSeverity.INFO: 0,
        CheckSeverity.WARNING: 1,
        CheckSeverity.ERROR: 2,
    }[severity]
