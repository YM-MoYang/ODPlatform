import argparse
import getpass
import json
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence

if __name__ == "__main__" and __package__ is None:
    start_dir = Path(__file__).resolve().parent
    repo_root: Optional[Path] = None
    for parent in [start_dir, *start_dir.parents]:
        if (parent / ".odp-workspace").exists():
            repo_root = parent
            break
    if repo_root is not None:
        platform_src = repo_root / "apps" / "platform" / "src"
        platform_src_str = str(platform_src)
        if platform_src_str not in sys.path:
            sys.path.insert(0, platform_src_str)

from odp_platform.common.logging_utils import get_logger
from odp_platform.common.paths import (
    APP_DIR,
    APP_PYPROJECT_FILE,
    APP_README_FILE,
    CLI_DIR,
    CHECKPOINTS_DIR,
    COMMON_DIR,
    CONFIGS_DIR,
    DATA_DIR,
    DESKTOP_DIR,
    DOCS_DIR,
    E2E_DIR,
    GIT_DIR,
    GITHUB_DIR,
    LOGGING_DIR,
    MODELS_DIR,
    ODP_PACKAGE_DIR,
    PACKAGES_DIR,
    PRETRAINED_MODELS_DIR,
    RAW_DATA_DIR,
    RESET_DIR,
    ROOT_GITIGNORE_FILE,
    ROOT_PYPROJECT_FILE,
    ROOT_DIR,
    RUNS_DIR,
    SCRIPTS_DIR,
    SHARED_SCHEMAS_DIR,
    TEST_DIR,
    TOP_LEVEL_TESTS_DIR,
    TRAIN_DIR,
    UNIT_TEST_DIR,
    VAL_DIR,
    WEB_BACKEND_DIR,
    WEB_FRONTEND_DIR,
    WORKSPACE_MARKER_FILE,
)

logger_name = __name__ if __name__ != "__main__" else "odp_platform.common.restart"
logger = logging.getLogger(logger_name)
RESET_AUDIT_DIR: Path = RESET_DIR

CACHE_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
}
CACHE_FILE_NAMES = {
    ".coverage",
}
CACHE_SUFFIXES = {
    ".pyc",
    ".pyo",
}
CONFIRM_TOKEN = "RESET_ODPLATFORM"


@dataclass(frozen=True)
class ResetPlan:
    dry_run: bool
    confirm_reset: bool
    confirm_token: Optional[str]
    resume_from_manifest: Optional[Path]


@dataclass(frozen=True)
class WhiteListSpec:
    exact_paths: tuple[Path, ...]
    subtree_paths: tuple[Path, ...]


def _path_label(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def _sorted_unique_paths(paths: Iterable[Path]) -> List[Path]:
    unique = {p.resolve(): p for p in paths}
    return [unique[key] for key in sorted(unique, key=lambda x: str(x).lower())]


def _prune_nested_paths(paths: Iterable[Path]) -> List[Path]:
    pruned: List[Path] = []
    for path in _sorted_unique_paths(paths):
        if any(_is_same_or_within(path, existing) for existing in pruned):
            continue
        pruned.append(path)
    return pruned


def _whitelist_spec() -> WhiteListSpec:
    exact_paths = _sorted_unique_paths(
        [
            ROOT_GITIGNORE_FILE,
            WORKSPACE_MARKER_FILE,
            ROOT_PYPROJECT_FILE,
            APP_README_FILE,
            APP_PYPROJECT_FILE,
            ODP_PACKAGE_DIR / "__init__.py",
            ODP_PACKAGE_DIR / "_version.py",
        ]
    )
    subtree_paths = _sorted_unique_paths(
        [
            GIT_DIR,
            GITHUB_DIR,
            RESET_AUDIT_DIR,
            DOCS_DIR,
            SCRIPTS_DIR,
            WEB_BACKEND_DIR,
            WEB_FRONTEND_DIR,
            DESKTOP_DIR,
            SHARED_SCHEMAS_DIR,
            E2E_DIR,
            UNIT_TEST_DIR,
            CLI_DIR,
            COMMON_DIR,
            RAW_DATA_DIR,
            PRETRAINED_MODELS_DIR,
        ]
    )
    return WhiteListSpec(
        exact_paths=tuple(exact_paths),
        subtree_paths=tuple(subtree_paths),
    )


def _all_whitelist_paths(spec: WhiteListSpec) -> List[Path]:
    return _sorted_unique_paths([*spec.exact_paths, *spec.subtree_paths])


def _iter_tree_for_audit(path: Path) -> List[Path]:
    if not path.exists():
        return []
    if path.is_file():
        return [path]

    nodes = sorted(path.rglob("*"), key=lambda p: (len(p.parts), str(p).lower()), reverse=True)
    return nodes + [path]


def _record_path_list(title: str, paths: Iterable[Path]) -> None:
    logger.info("-" * 80)
    logger.info(title)
    for path in paths:
        logger.info(f"  - {_path_label(path)}")


def _is_same_or_within(path: Path, root: Path) -> bool:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    return resolved_path == resolved_root or resolved_path.is_relative_to(resolved_root)


def _is_ancestor_or_same(candidate: Path, target: Path) -> bool:
    resolved_candidate = candidate.resolve()
    resolved_target = target.resolve()
    return resolved_candidate == resolved_target or resolved_target.is_relative_to(resolved_candidate)


def _should_keep_entire_subtree(path: Path, spec: WhiteListSpec) -> bool:
    return any(_is_same_or_within(path, subtree) for subtree in spec.subtree_paths)


def _is_exact_keep(path: Path, spec: WhiteListSpec) -> bool:
    resolved = path.resolve()
    return any(resolved == exact.resolve() for exact in spec.exact_paths)


def _is_ancestor_of_kept_path(path: Path, spec: WhiteListSpec) -> bool:
    kept_paths: Sequence[Path] = (*spec.exact_paths, *spec.subtree_paths)
    return any(_is_ancestor_or_same(path, kept) for kept in kept_paths)


def _collect_delete_targets(path: Path, spec: WhiteListSpec, collector: List[Path]) -> None:
    if not path.exists():
        return

    if _should_keep_entire_subtree(path, spec) or _is_exact_keep(path, spec):
        return

    if path.is_file():
        collector.append(path)
        return

    if not _is_ancestor_of_kept_path(path, spec):
        collector.append(path)
        return

    for child in sorted(path.iterdir(), key=lambda p: str(p).lower()):
        _collect_delete_targets(child, spec, collector)


def _is_cache_path(path: Path) -> bool:
    return (
        path.name in CACHE_DIR_NAMES
        or path.name in CACHE_FILE_NAMES
        or path.suffix in CACHE_SUFFIXES
    )


def _collect_cache_targets(spec: WhiteListSpec) -> List[Path]:
    targets: List[Path] = []
    for subtree in spec.subtree_paths:
        if not subtree.exists() or not subtree.is_dir():
            continue
        for node in subtree.rglob("*"):
            if _is_cache_path(node):
                targets.append(node)
    for exact in spec.exact_paths:
        if exact.exists() and _is_cache_path(exact):
            targets.append(exact)
    return _sorted_unique_paths(targets)


def _run_command(cmd: list[str]) -> Optional[str]:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT_DIR,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _git_dirty_summary() -> Optional[str]:
    return _run_command(["git", "status", "--porcelain"])


def _log_git_workspace_warning(git_dirty: Optional[str]) -> None:
    if git_dirty:
        logger.warning("检测到 Git 工作区存在未提交改动，请确认删除范围后再执行真实重置。")


def _safe_get_user() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return "unknown"


def _count_path_entries(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return 1
    try:
        return sum(1 for _ in path.rglob("*"))
    except Exception:
        return -1


def _build_manifest(
    *,
    plan: ResetPlan,
    white_list: Sequence[Path],
    targets: Sequence[Path],
    git_dirty: Optional[str],
) -> dict[str, Any]:
    existing_targets = [path for path in targets if path.exists()]
    manifest_targets: list[dict[str, Any]] = []
    for path in targets:
        exists = path.exists()
        manifest_targets.append(
            {
                "path": _path_label(path),
                "exists": exists,
                "kind": "dir" if exists and path.is_dir() else "file" if exists else "missing",
                "entry_count_before_delete": _count_path_entries(path) if exists else 0,
            }
        )

    return {
        "status": "planned",
        "snapshot_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "executor": _safe_get_user(),
        "workspace_root": str(ROOT_DIR),
        "audit_dir": str(RESET_AUDIT_DIR),
        "dry_run": plan.dry_run,
        "confirm_reset": plan.confirm_reset,
        "confirm_token_ok": plan.confirm_token == CONFIRM_TOKEN,
        "resume_from_manifest": str(plan.resume_from_manifest) if plan.resume_from_manifest else None,
        "git_dirty": bool(git_dirty),
        "git_dirty_lines": git_dirty.splitlines() if git_dirty else [],
        "whitelist_count": len(white_list),
        "delete_target_count": len(targets),
        "existing_delete_target_count": len(existing_targets),
        "whitelist": [_path_label(path) for path in white_list],
        "delete_targets": manifest_targets,
    }


def _write_manifest_payload(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _write_manifest(
    *,
    plan: ResetPlan,
    white_list: Sequence[Path],
    targets: Sequence[Path],
    git_dirty: Optional[str],
) -> tuple[Path, dict[str, Any]]:
    RESET_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:21]
    manifest_path = RESET_AUDIT_DIR / f"Reset_manifest_{timestamp}.json"
    manifest = _build_manifest(
        plan=plan,
        white_list=white_list,
        targets=targets,
        git_dirty=git_dirty,
    )
    _write_manifest_payload(manifest_path, manifest)
    return manifest_path, manifest


def _load_manifest_json(manifest_path: Path) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("manifest 根节点不是 JSON object")
    return data


def _targets_from_manifest(manifest_path: Path) -> List[Path]:
    manifest = _load_manifest_json(manifest_path)
    workspace_root = str(ROOT_DIR.resolve())
    if str(Path(str(manifest.get("workspace_root", ROOT_DIR))).resolve()) != workspace_root:
        raise ValueError("manifest 的 workspace_root 与当前仓库不一致")

    raw_targets = manifest.get("delete_targets", [])
    if not isinstance(raw_targets, list):
        raise ValueError("manifest.delete_targets 格式非法")

    targets: List[Path] = []
    for item in raw_targets:
        if not isinstance(item, dict):
            continue
        raw_path = item.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        targets.append(ROOT_DIR / Path(raw_path))
    return _prune_nested_paths(targets)


def _finalize_manifest(
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
    status: str,
    deleted_entries: Sequence[Path],
    skipped_entries: Sequence[str],
    failed_entries: Sequence[str],
    interrupted_target: Optional[Path] = None,
) -> None:
    manifest["status"] = status
    manifest["finished_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    manifest["deleted_entry_count"] = len(deleted_entries)
    manifest["deleted_entries"] = [_path_label(path) for path in deleted_entries]
    manifest["skipped_entry_count"] = len(skipped_entries)
    manifest["skipped_entries"] = list(skipped_entries)
    manifest["failed_entry_count"] = len(failed_entries)
    manifest["failed_entries"] = list(failed_entries)
    manifest["interrupted_target"] = (
        _path_label(interrupted_target) if interrupted_target is not None else None
    )
    _write_manifest_payload(manifest_path, manifest)


def _delete_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _delete_target(
    path: Path,
    *,
    dry_run: bool,
    deleted_entries: List[Path],
    skipped_entries: List[str],
    failed_entries: List[str],
) -> None:
    if not path.exists():
        skipped_entries.append(f"{_path_label(path)} | 不存在，跳过")
        return

    planned_entries = _iter_tree_for_audit(path)
    if dry_run:
        for entry in planned_entries:
            logger.info(f"[dry-run] delete: {_path_label(entry)}")
        return

    try:
        _delete_path(path)
    except Exception as exc:
        failed_entries.append(f"{_path_label(path)} | 删除失败: {exc}")
        logger.error(f"删除失败: {_path_label(path)} | {exc}")
        return

    deleted_entries.extend(planned_entries)


def _planned_delete_targets(spec: WhiteListSpec) -> List[Path]:
    targets: List[Path] = []
    for child in sorted(ROOT_DIR.iterdir(), key=lambda p: str(p).lower()):
        if child.resolve() == RESET_AUDIT_DIR.resolve():
            continue
        _collect_delete_targets(child, spec, targets)
    targets.extend(_collect_cache_targets(spec))
    return _prune_nested_paths(targets)


def reset_workspace(plan: ResetPlan) -> None:
    spec = _whitelist_spec()
    white_list = _all_whitelist_paths(spec)
    if plan.resume_from_manifest is not None:
        targets = _targets_from_manifest(plan.resume_from_manifest)
    else:
        targets = _planned_delete_targets(spec)
    deleted_entries: List[Path] = []
    skipped_entries: List[str] = []
    failed_entries: List[str] = []
    git_dirty = _git_dirty_summary()
    manifest_path, manifest = _write_manifest(
        plan=plan,
        white_list=white_list,
        targets=targets,
        git_dirty=git_dirty,
    )
    current_target: Optional[Path] = None
    interrupted = False

    logger.info("=" * 80)
    logger.info("开始执行项目重置")
    logger.info(f"工作区根目录: {ROOT_DIR}")
    logger.info(f"审计日志目录: {RESET_AUDIT_DIR}")
    logger.info(f"删除前快照: {manifest_path}")
    logger.info(f"dry_run: {plan.dry_run}")
    logger.info(f"confirm_reset: {plan.confirm_reset}")
    logger.info(f"confirm_token_ok: {plan.confirm_token == CONFIRM_TOKEN}")
    logger.info(
        "resume_from_manifest: "
        f"{plan.resume_from_manifest if plan.resume_from_manifest is not None else '无'}"
    )
    logger.info("=" * 80)

    _log_git_workspace_warning(git_dirty)
    _record_path_list("白名单 (重置时保留):", white_list)
    _record_path_list("目标删除列表:", targets)

    if not plan.dry_run and (
        not plan.confirm_reset or plan.confirm_token != CONFIRM_TOKEN
    ):
        logger.error("未通过危险操作确认，已阻止实际删除。")
        _finalize_manifest(
            manifest_path=manifest_path,
            manifest=manifest,
            status="blocked",
            deleted_entries=deleted_entries,
            skipped_entries=skipped_entries,
            failed_entries=failed_entries,
        )
        raise SystemExit(1)

    try:
        for target in targets:
            current_target = target
            logger.info(f"处理目标: {_path_label(target)}")
            _delete_target(
                target,
                dry_run=plan.dry_run,
                deleted_entries=deleted_entries,
                skipped_entries=skipped_entries,
                failed_entries=failed_entries,
            )
    except KeyboardInterrupt:
        interrupted = True
        logger.error("检测到 Ctrl+C，中止后续删除。仓库当前可能处于部分重置状态。")

    logger.info("-" * 80)
    if interrupted:
        logger.info("本次执行被用户中断。")
    elif plan.dry_run:
        logger.info("本次为 dry-run，仅记录计划删除项，未实际删除。")
    else:
        logger.info("本次已实际执行删除。")

    if deleted_entries:
        _record_path_list("已删除文件及文件夹名单:", deleted_entries)
    else:
        logger.info("已删除文件及文件夹名单: 无")

    if skipped_entries:
        logger.info("-" * 80)
        logger.info("跳过名单:")
        for item in skipped_entries:
            logger.info(f"  - {item}")

    if failed_entries:
        logger.info("-" * 80)
        logger.info("失败名单:")
        for item in failed_entries:
            logger.info(f"  - {item}")

    logger.info("=" * 80)
    logger.info("项目重置完成")
    logger.info("=" * 80)

    if interrupted:
        _finalize_manifest(
            manifest_path=manifest_path,
            manifest=manifest,
            status="interrupted",
            deleted_entries=deleted_entries,
            skipped_entries=skipped_entries,
            failed_entries=failed_entries,
            interrupted_target=current_target,
        )
        raise SystemExit(130)

    _finalize_manifest(
        manifest_path=manifest_path,
        manifest=manifest,
        status="dry_run" if plan.dry_run else "completed_with_failures" if failed_entries else "completed",
        deleted_entries=deleted_entries,
        skipped_entries=skipped_entries,
        failed_entries=failed_entries,
    )

    if failed_entries and not plan.dry_run:
        raise SystemExit(2)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="odp-restart",
        description="Reset ODPlatform to a clean state while preserving only the defined whitelist.",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅预览删除结果，不执行实际删除。")
    parser.add_argument(
        "--confirm-reset",
        action="store_true",
        help="危险操作确认开关。不加该参数时，除 dry-run 外禁止执行真实删除。",
    )
    parser.add_argument(
        "--confirm-token",
        type=str,
        default=None,
        help=f"二次确认口令，真实删除时必须传入: {CONFIRM_TOKEN}",
    )
    parser.add_argument(
        "--resume-from-manifest",
        type=Path,
        default=None,
        help="从之前生成的 Reset manifest.json 继续执行删除。",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    get_logger(
        base_path=ROOT_DIR,
        log_type="Reset",
        temp_log=False,
        logger_name="odp_platform",
    )

    reset_workspace(
        ResetPlan(
            dry_run=bool(args.dry_run),
            confirm_reset=bool(args.confirm_reset),
            confirm_token=args.confirm_token,
            resume_from_manifest=args.resume_from_manifest,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
