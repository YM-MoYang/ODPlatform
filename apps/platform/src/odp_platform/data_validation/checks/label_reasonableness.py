from __future__ import annotations

from odp_platform.data_validation.checks.contracts import CheckResult, CheckSeverity
from odp_platform.data_validation.checks.registry import register_check
from odp_platform.common.constants import Task

RARE_CLASS_INSTANCE_THRESHOLD = 5
RARE_CLASS_IMAGE_THRESHOLD = 3


@register_check("label_reasonableness", supported_tasks=(Task.DETECT,), order=45)
def label_reasonableness(ctx) -> CheckResult:
    class_names = ctx.snapshot.summary.class_names
    if not class_names:
        return CheckResult(
            name="label_reasonableness",
            severity=CheckSeverity.ERROR,
            summary="没有可用的类别定义，无法评估标签合理性",
            details={},
        )

    missing_classes = []
    unseen_in_train = []
    rare_classes = []

    train_counts = ctx.snapshot.summary.split_class_instance_counts.get("train", {})
    val_counts = ctx.snapshot.summary.split_class_instance_counts.get("val", {})
    test_counts = ctx.snapshot.summary.split_class_instance_counts.get("test", {})

    for cls_id, cls_name in sorted(class_names.items()):
        total_instances = ctx.snapshot.summary.class_instance_counts.get(cls_id, 0)
        total_images = ctx.snapshot.summary.class_image_counts.get(cls_id, 0)
        train_instances = train_counts.get(cls_id, 0)
        val_instances = val_counts.get(cls_id, 0)
        test_instances = test_counts.get(cls_id, 0)

        item = {
            "cls_id": cls_id,
            "class_name": cls_name,
            "instances": total_instances,
            "images": total_images,
            "train_instances": train_instances,
            "val_instances": val_instances,
            "test_instances": test_instances,
            "example_image_paths": _find_example_image_paths(ctx, cls_id),
        }

        if total_instances == 0:
            missing_classes.append(item)
            continue

        if train_instances == 0 and (val_instances > 0 or test_instances > 0):
            unseen_in_train.append(item)

        if (
            total_instances <= RARE_CLASS_INSTANCE_THRESHOLD
            or total_images <= RARE_CLASS_IMAGE_THRESHOLD
        ):
            rare_classes.append(item)

    if missing_classes or unseen_in_train:
        severity = CheckSeverity.ERROR if unseen_in_train else CheckSeverity.WARNING
    elif rare_classes:
        severity = CheckSeverity.WARNING
    else:
        severity = CheckSeverity.INFO

    if severity == CheckSeverity.INFO:
        summary = "标签合理性通过：所有类别都有样本，且训练集覆盖正常"
    else:
        summary = (
            "标签合理性检查发现问题: "
            f"missing_classes={len(missing_classes)}, "
            f"unseen_in_train={len(unseen_in_train)}, "
            f"rare_classes={len(rare_classes)}"
        )

    return CheckResult(
        name="label_reasonableness",
        severity=severity,
        summary=summary,
        details={
            "rare_instance_threshold": RARE_CLASS_INSTANCE_THRESHOLD,
            "rare_image_threshold": RARE_CLASS_IMAGE_THRESHOLD,
            "missing_classes": missing_classes[:20],
            "unseen_in_train_classes": unseen_in_train[:20],
            "rare_classes": rare_classes[:20],
        },
    )


def _find_example_image_paths(ctx, cls_id: int, limit: int = 5) -> list[str]:
    paths: list[str] = []
    for sample in ctx.snapshot.samples:
        if any(anno.cls_id == cls_id for anno in sample.annotations if anno.cls_id is not None):
            paths.append(str(sample.image_path))
        if len(paths) >= limit:
            break
    return paths