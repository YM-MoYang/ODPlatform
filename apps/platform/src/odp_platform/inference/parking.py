#!/usr/bin/env python
# @FileName  : parking.py
# @Project   : ODPlatform
# @Function  : 车位状态追踪 — 检测框 → 车位匹配 → 状态追踪（支持固定/移动摄像头）
"""车位状态追踪器。

设计目标:
  1. 固定摄像头 (SlotTracker): 以事先配置的 slot ROI（或首帧自动发现）为基准，
     把检测框匹配到对应车位。
  2. 移动摄像头 (MovingSlotTracker): 每帧从检测框动态提取车位位置，
     通过帧间 IoU 匹配追踪同一车位，因摄像头移动而出现/消失的车位不计入变化。
  3. 状态用简单列表: ["occupied", "empty", "unknown", ...]，索引即 slot_i。
  4. 未匹配到检测框时保持上一次状态（避免模型漏检导致的 occupied↔unknown 乒乓抖动）。
  5. 不在逐帧打印日志；视频结束时输出一行状态变化汇总。
  6. 不做可视化绘制（车位状态已经体现在检测框颜色上）。

用法:
  # 固定摄像头
  tracker = SlotTracker(config)
  stats = tracker.update(detections, image_shape, frame_index)

  # 移动摄像头
  tracker = MovingSlotTracker(config)
  stats = tracker.update(detections, image_shape, frame_index)
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


# ============================================================================
# 配置模型
# ============================================================================
class ParkingSlotConfig(BaseModel):
    """一个车位 ROI。points 使用像素坐标 [[x,y], ...]，建议按顺/逆时针给出四边形。"""

    id: str
    points: list[tuple[float, float]]
    name: str | None = None

    @field_validator("points")
    @classmethod
    def _valid_points(cls, value: list[tuple[float, float]]):
        if len(value) < 3:
            raise ValueError("parking slot polygon needs at least 3 points")
        return value


class ParkingConfig(BaseModel):
    """车位状态判定配置。

    只关心:
    1. 哪些检测类别对应"占用" / "空闲"
    2. 检测框与哪个车位匹配
    3. 首帧自动发现（可选）
    4. 摄像头运动模式（fixed / moving）
    """

    enabled: bool = False
    slots: list[ParkingSlotConfig] = Field(default_factory=list)

    # ── 类别映射 ──
    occupied_classes: list[str] = Field(
        default_factory=lambda: ["space-occupied", "occupied"],
        description="检测类别中表示车位已被占用的名称",
    )
    empty_classes: list[str] = Field(
        default_factory=lambda: ["space-empty", "empty"],
        description="检测类别中表示车位空闲的名称",
    )

    # ── 匹配阈值 ──
    match_iou: float = Field(
        0.15, ge=0.0, le=1.0,
        description="检测框与车位ROI的IoU至少达到此值才算匹配",
    )
    match_center_inside: bool = Field(
        True,
        description="检测框中心落在车位多边形内即算匹配（不受IoU限制）",
    )

    # ── 自动发现车位 ──
    auto_discover_from: list[str] = Field(
        default_factory=list,
        description="slots 为空时，从这些检测类别的首帧框自动生成车位 ROI",
    )
    auto_discover_iou: float = Field(
        0.45, ge=0.0, le=1.0,
        description="自动发现时 IoU 去重阈值",
    )

    # ── 摄像头运动模式 ──
    camera_motion: str = Field(
        "fixed",
        description="摄像头运动模式: 'fixed' (固定, 默认) 或 'moving' (移动)",
    )
    disappear_threshold_frames: int = Field(
        5, ge=0,
        description="移动摄像头: 连续未匹配超过此帧数后从计数中排除 (0=永不移除)",
    )

    @field_validator("camera_motion")
    @classmethod
    def _validate_camera_motion(cls, value: str) -> str:
        if value not in ("fixed", "moving"):
            raise ValueError(f"camera_motion 必须是 'fixed' 或 'moving', 收到: {value!r}")
        return value


# ============================================================================
# 状态数据结构
# ============================================================================
@dataclass
class SlotStats:
    """单帧的车位状态快照。

    states 按 slot 列表顺序排列，索引 i 即 slot_i。
    元素值: "occupied" | "empty" | "unknown"
    """

    occupied: int = 0
    empty: int = 0
    states: list[str] = field(default_factory=list)

    @property
    def occupied_count(self) -> int:
        return self.occupied

    @property
    def empty_count(self) -> int:
        return self.empty


@dataclass
class SlotRecord:
    """移动摄像头模式下的单条车位追踪记录。

    与固定模式的 ParkingSlotConfig 不同，这里的 bbox 每帧动态更新，
    通过帧间 IoU 匹配来追踪同一物理车位。
    """

    slot_id: str                          # 唯一逻辑 ID（如 "slot_01"）
    status: str                           # "occupied" | "empty" | "unknown"
    bbox: tuple[float, float, float, float]  # 最新匹配到的检测框 (x1, y1, x2, y2)
    last_seen_frame: int = 0              # 最后一次匹配到的帧序号
    consecutive_matches: int = 0          # 连续匹配帧数
    total_state_changes: int = 0          # 生命周期内状态变化次数


# ============================================================================
# 共享辅助函数（SlotTracker 和 MovingSlotTracker 共用）
# ============================================================================
def _filter_slot_detections(
    detections: Iterable[Any],
    occupied_set: set[str],
    empty_set: set[str],
) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    """从所有检测中筛出车位相关类别，返回 (class_name, confidence, bbox)。"""
    allowed = occupied_set | empty_set
    out: list[tuple[str, float, tuple[float, float, float, float]]] = []
    for det in detections:
        cls = str(getattr(det, "class_name", getattr(det, "name", ""))).lower()
        if cls not in allowed:
            continue
        try:
            bbox = (float(det.x1), float(det.y1), float(det.x2), float(det.y2))
            conf = float(getattr(det, "confidence", getattr(det, "conf", 0.0)))
        except Exception:
            continue
        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            out.append((cls, conf, bbox))
    return out


def _class_to_status(
    class_name: str,
    occupied_set: set[str],
    empty_set: set[str],
) -> str | None:
    """将检测类别名映射为车位状态。"""
    cls = class_name.lower()
    if cls in occupied_set:
        return "occupied"
    if cls in empty_set:
        return "empty"
    return None


# ============================================================================
# 辅助几何函数
# ============================================================================
def _bbox_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """两个轴对齐矩形的 IoU。"""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


# ============================================================================
# 固定摄像头车位状态追踪器
# ============================================================================
class SlotTracker:
    """车位状态追踪器（固定摄像头）。

    每帧调用 update() → 返回 SlotStats。
    状态变化时自动打印日志。
    """

    def __init__(self, config: ParkingConfig):
        self.config = config
        self._states: list[str] = []           # 按 slots 顺序，"occupied"|"empty"|"unknown"
        self._slots: list[ParkingSlotConfig] = list(config.slots)
        self._change_count: int = 0            # 整个生命周期内的状态变化总次数

        # 用于快速判断类别归属（小写 → status）
        self._occupied_set = {c.lower() for c in config.occupied_classes}
        self._empty_set = {c.lower() for c in config.empty_classes}

        # 缓存车位多边形的 numpy 数组（用于点包含判断）
        self._slot_polygons: dict[str, np.ndarray] = {}
        self._slot_bboxes: dict[str, tuple[float, float, float, float]] = {}

        if config.slots:
            self._states = ["unknown"] * len(config.slots)
            self._init_slot_geometry()

        # 自动发现：slots 为空 + 配置了 auto_discover_from → 首帧自动提取车位
        self._discover_classes = {c.lower() for c in config.auto_discover_from}
        self._needs_discovery = not config.slots and bool(self._discover_classes)

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def update(
        self,
        detections: Iterable[Any],
        image_shape: tuple[int, int] | tuple[int, int, int],
        frame_index: int,
    ) -> SlotStats:
        """处理一帧检测结果，返回各车位状态。

        Args:
            detections: Detection 对象列表 (含 x1,y1,x2,y2,class_name,confidence)
            image_shape: (h, w) 或 (h, w, c)
            frame_index: 帧序号

        Returns:
            SlotStats
        """
        h, w = image_shape[:2]

        # ★ 首帧自动发现车位 ROI
        if self._needs_discovery:
            self._discover_slots(detections, w, h)

        if not self._slots:
            return SlotStats()

        # 1) 筛选车位相关检测
        slot_dets = _filter_slot_detections(
            detections, self._occupied_set, self._empty_set,
        )

        # 2) 每个 slot 找到最佳匹配检测框
        slot_matches = self._match_detections_to_slots(slot_dets)

        # 3) 更新状态，变化时计入计数器
        #    未匹配到时保持上一次状态不变，避免 unknown 造成的乒乓抖动
        for i, slot in enumerate(self._slots):
            best = slot_matches.get(slot.id)
            if best is not None:
                _cls_name, _conf, _bbox = best
                new_status = _class_to_status(
                    _cls_name, self._occupied_set, self._empty_set,
                )
                if new_status and new_status != self._states[i]:
                    self._states[i] = new_status
                    self._change_count += 1
            # else: 本帧未匹配到 → 保持原状态，不做任何更新

        return SlotStats(
            occupied=self._states.count("occupied"),
            empty=self._states.count("empty"),
            states=list(self._states),
        )

    @property
    def occupied_count(self) -> int:
        return self._states.count("occupied")

    @property
    def empty_count(self) -> int:
        return self._states.count("empty")

    @property
    def states(self) -> list[str]:
        return list(self._states)

    @property
    def total_changes(self) -> int:
        """整个视频处理期间车位状态变化的总次数。"""
        return self._change_count

    def log_summary(self) -> None:
        """视频处理结束时输出一行车位状态变化汇总。"""
        if self._slots:
            logger.info(
                "停车场检测完成: %d 个车位, 状态变化 %d 次, 当前占用 %d / 空闲 %d",
                len(self._slots), self._change_count,
                self.occupied_count, self.empty_count,
            )

    def reset(self) -> None:
        """重置所有车位状态（如切换视频源时调用）。"""
        self._states = ["unknown"] * len(self._slots)
        self._change_count = 0

    def get_slots(self) -> list[ParkingSlotConfig]:
        """返回当前生效的车位配置列表。"""
        return list(self._slots)

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------
    def _init_slot_geometry(self) -> None:
        """预计算每个车位多边形的 numpy 数组和外接矩形。"""
        self._slot_polygons.clear()
        self._slot_bboxes.clear()
        for slot in self._slots:
            pts = np.asarray(slot.points, dtype=np.float32).reshape((-1, 1, 2))
            self._slot_polygons[slot.id] = pts
            xs = [p[0] for p in slot.points]
            ys = [p[1] for p in slot.points]
            self._slot_bboxes[slot.id] = (min(xs), min(ys), max(xs), max(ys))

    def _discover_slots(
        self, detections: Iterable[Any], width: int, height: int,
    ) -> None:
        """首帧从检测框自动发现车位 ROI。

        从 detections 中筛选 auto_discover_from 指定的类别，把每个检测框
        (x1,y1,x2,y2) 转为矩形车位 ROI，按面积降序 + IoU 去重后注入。
        """
        self._needs_discovery = False

        # 1) 筛选目标类别的检测框
        candidates: list[tuple[float, float, float, float]] = []
        for det in detections:
            cls = str(getattr(det, "class_name", getattr(det, "name", ""))).lower()
            if cls not in self._discover_classes:
                continue
            try:
                box = (
                    float(max(0, det.x1)), float(max(0, det.y1)),
                    float(min(width, det.x2)), float(min(height, det.y2)),
                )
            except Exception:
                continue
            if (box[2] - box[0]) > 0 and (box[3] - box[1]) > 0:
                candidates.append(box)

        if not candidates:
            logger.warning(
                "parking 自动发现: 首帧未检测到 %s, 下帧继续尝试。",
                self.config.auto_discover_from,
            )
            self._needs_discovery = True
            return

        # 2) 按面积从大到小排序
        candidates.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

        # 3) IoU 去重
        keep: list[tuple[float, float, float, float]] = []
        for b in candidates:
            dup = any(_bbox_iou(b, kb) > self.config.auto_discover_iou for kb in keep)
            if dup:
                continue
            keep.append(b)

        # 4) 生成 ParkingSlotConfig
        new_slots: list[ParkingSlotConfig] = []
        for i, (x1, y1, x2, y2) in enumerate(keep, start=1):
            sid = f"slot_{i:02d}"
            new_slots.append(ParkingSlotConfig(
                id=sid, name=sid,
                points=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
            ))

        # 5) 注入并重建缓存
        self._slots = new_slots
        self._states = ["unknown"] * len(new_slots)
        self._init_slot_geometry()

        logger.info(
            "parking 自动发现完成: 从 %d 个检测框中提取 %d 个车位 (类别=%s)",
            len(candidates), len(new_slots),
            self.config.auto_discover_from,
        )

    def _match_detections_to_slots(
        self,
        detections: list[tuple[str, float, tuple[float, float, float, float]]],
    ) -> dict[str, tuple[str, float, tuple[float, float, float, float]] | None]:
        """贪心匹配：每个检测框分配给最佳 slot（中心包含优先，IoU 次之）。"""
        matches: dict[str, tuple[str, float, tuple[float, float, float, float]] | None] = {
            slot.id: None for slot in self._slots
        }

        if not detections:
            return matches

        import cv2

        # 计算所有 (det, slot) 的匹配分数
        candidates: list[tuple[float, int, str]] = []  # (score, det_idx, slot_id)
        for di, (_cls_name, _conf, bbox) in enumerate(detections):
            bx1, by1, bx2, by2 = bbox
            bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            for slot in self._slots:
                score = 0.0
                # 中心在车位内 → 基础分 1.0
                if self.config.match_center_inside:
                    poly = self._slot_polygons[slot.id]
                    inside = cv2.pointPolygonTest(poly, (bcx, bcy), False) >= 0
                    if inside:
                        score = 1.0
                # 加上 IoU 分（取两矩形 IoU）
                sx1, sy1, sx2, sy2 = self._slot_bboxes[slot.id]
                iou = _bbox_iou((bx1, by1, bx2, by2), (sx1, sy1, sx2, sy2))
                score = max(score, iou)

                if score >= self.config.match_iou:
                    candidates.append((score, di, slot.id))

        # 按分数降序分配（每个 det 只分配给一个 slot，每个 slot 只接受一个 det）
        candidates.sort(key=lambda x: x[0], reverse=True)
        used_dets: set[int] = set()
        for _score, di, slot_id in candidates:
            if di in used_dets:
                continue
            if matches[slot_id] is not None:
                continue
            cls_name, conf, bbox = detections[di]
            matches[slot_id] = (cls_name, conf, bbox)
            used_dets.add(di)

        return matches


# ============================================================================
# 移动摄像头车位状态追踪器
# ============================================================================
class MovingSlotTracker:
    """车位状态追踪器（移动摄像头）。

    与固定摄像头的 SlotTracker 核心差异：
    1. 不使用预定义的固定 ROI slots —— 每帧从检测框动态提取车位位置。
    2. 通过帧间 IoU 匹配追踪同一物理车位（贪心匹配）。
    3. 因摄像头移动而新出现/消失的车位不计入状态变化：
       - 新出现的车位（本帧有、上帧无匹配）：初始化状态，变化计数 +0
       - 消失的车位（上帧有、本帧无匹配）：保留记录但从 SlotStats 计数中排除
       - 匹配到的车位状态变化：正常计入变化计数
    4. 使用 EMA 平滑 bbox 坐标，防止检测框噪声导致追踪漂移。

    公共接口与 SlotTracker 完全一致：update() → SlotStats。
    """

    # EMA 平滑系数（0~1，越大越信任新检测值）
    _EMA_ALPHA: float = 0.7

    def __init__(self, config: ParkingConfig):
        self.config = config
        self._records: dict[str, SlotRecord] = {}  # slot_id → 追踪记录
        self._next_id: int = 0                     # 自增 ID 计数器
        self._change_count: int = 0                # 匹配到的状态变化总次数

        # 类别映射集合
        self._occupied_set = {c.lower() for c in config.occupied_classes}
        self._empty_set = {c.lower() for c in config.empty_classes}

        # 消失阈值
        self._disappear_threshold = config.disappear_threshold_frames

        # 统计：新出现/消失的车位数量（不计入变化，但需要记录）
        self._appeared_count: int = 0
        self._disappeared_count: int = 0

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def update(
        self,
        detections: Iterable[Any],
        image_shape: tuple[int, int] | tuple[int, int, int],
        frame_index: int,
    ) -> SlotStats:
        """处理一帧检测结果，返回各车位状态。

        Args:
            detections: Detection 对象列表
            image_shape: (h, w) 或 (h, w, c)
            frame_index: 帧序号

        Returns:
            SlotStats —— occupied/empty 仅统计"在画面中"的车位
        """
        # 1) 筛选车位相关检测
        slot_dets = _filter_slot_detections(
            detections, self._occupied_set, self._empty_set,
        )

        # 2) 首帧：所有检测直接创建记录，不做匹配
        if not self._records:
            self._init_records(slot_dets, frame_index)
            return self._build_stats(frame_index)

        # 3) 帧间 IoU 匹配：当前检测 ↔ 已有追踪记录
        matches, used_dets = self._match_detections_to_records(slot_dets)

        # 4) 更新匹配到的记录
        matched_ids: set[str] = set()
        for slot_id, (cls_name, _conf, det_bbox) in matches.items():
            self._update_record(slot_id, cls_name, det_bbox, frame_index)
            matched_ids.add(slot_id)

        # 5) 未匹配的检测 → 新出现的车位（进入画面），不计入变化
        for di, (cls_name, _conf, bbox) in enumerate(slot_dets):
            if di not in used_dets:
                self._add_new_record(cls_name, bbox, frame_index)

        # 6) 未匹配的记录 → 可能已移出画面，保持状态但不计入计数
        #    （由 _build_stats 根据 disappear_threshold 自动过滤）

        return self._build_stats(frame_index)

    @property
    def occupied_count(self) -> int:
        return sum(
            1 for r in self._records.values()
            if r.status == "occupied"
        )

    @property
    def empty_count(self) -> int:
        return sum(
            1 for r in self._records.values()
            if r.status == "empty"
        )

    @property
    def states(self) -> list[str]:
        return [r.status for r in self._records.values()]

    @property
    def total_changes(self) -> int:
        """整个视频处理期间匹配到的车位状态变化总次数。"""
        return self._change_count

    @property
    def visible_slot_count(self) -> int:
        """当前在画面中的车位数量（最近 disappear_threshold 帧内匹配到过）。"""
        return len(self._get_visible_records(max(self._records.values(),
                   key=lambda r: r.last_seen_frame).last_seen_frame
                   if self._records else 0))

    def log_summary(self) -> None:
        """视频处理结束时输出车位状态变化汇总。"""
        visible = self._get_visible_records(
            max((r.last_seen_frame for r in self._records.values()), default=0),
        )
        total = len(self._records)
        logger.info(
            "停车场检测完成 (移动摄像头): 累计追踪 %d 个车位, "
            "状态变化 %d 次 (匹配到的真实变化), "
            "新出现 %d 次, 消失 %d 次 (因摄像头移动忽略), "
            "当前可见 %d 个, 占用 %d / 空闲 %d",
            total, self._change_count,
            self._appeared_count, self._disappeared_count,
            len(visible),
            sum(1 for r in visible if r.status == "occupied"),
            sum(1 for r in visible if r.status == "empty"),
        )

    def reset(self) -> None:
        """重置所有追踪状态（如切换视频源时调用）。"""
        self._records.clear()
        self._next_id = 0
        self._change_count = 0
        self._appeared_count = 0
        self._disappeared_count = 0

    def get_slots(self) -> list[ParkingSlotConfig]:
        """将当前追踪记录转为 ParkingSlotConfig 列表（供外部展示用）。"""
        slots: list[ParkingSlotConfig] = []
        for record in self._records.values():
            x1, y1, x2, y2 = record.bbox
            slots.append(ParkingSlotConfig(
                id=record.slot_id,
                name=f"{record.slot_id} ({record.status})",
                points=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
            ))
        return slots

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------
    def _init_records(
        self,
        detections: list[tuple[str, float, tuple[float, float, float, float]]],
        frame_index: int,
    ) -> None:
        """首帧：每个检测直接创建一条追踪记录，不计入变化。"""
        for cls_name, _conf, bbox in detections:
            self._add_new_record(cls_name, bbox, frame_index)
        if self._records:
            logger.info(
                "移动摄像头车位追踪: 首帧发现 %d 个车位，开始帧间追踪。",
                len(self._records),
            )

    def _add_new_record(
        self,
        cls_name: str,
        bbox: tuple[float, float, float, float],
        frame_index: int,
    ) -> None:
        """创建新追踪记录（新出现车位，不计入变化计数）。"""
        self._next_id += 1
        slot_id = f"slot_{self._next_id:03d}"
        status = _class_to_status(cls_name, self._occupied_set, self._empty_set) or "unknown"
        self._records[slot_id] = SlotRecord(
            slot_id=slot_id,
            status=status,
            bbox=bbox,
            last_seen_frame=frame_index,
            consecutive_matches=1,
            total_state_changes=0,
        )
        self._appeared_count += 1

    def _update_record(
        self,
        slot_id: str,
        cls_name: str,
        det_bbox: tuple[float, float, float, float],
        frame_index: int,
    ) -> None:
        """更新已有追踪记录：EMA 平滑 bbox + 状态变化检测。"""
        record = self._records[slot_id]

        # EMA 平滑 bbox（减少检测框噪声漂移）
        smoothed = tuple(
            self._EMA_ALPHA * d + (1.0 - self._EMA_ALPHA) * r
            for d, r in zip(det_bbox, record.bbox, strict=True)
        )
        record.bbox = smoothed
        record.last_seen_frame = frame_index
        record.consecutive_matches += 1

        # 状态变化检测
        new_status = _class_to_status(cls_name, self._occupied_set, self._empty_set)
        if new_status and new_status != record.status:
            record.status = new_status
            record.total_state_changes += 1
            self._change_count += 1

    def _match_detections_to_records(
        self,
        detections: list[tuple[str, float, tuple[float, float, float, float]]],
    ) -> tuple[
        dict[str, tuple[str, float, tuple[float, float, float, float]]],
        set[int],
    ]:
        """贪心 IoU 匹配：当前帧检测 → 已有追踪记录。

        与 SlotTracker._match_detections_to_slots 思路相同，但匹配对象是
        上一帧的追踪记录（动态 bbox）而非固定 ROI。

        Returns:
            (matches: slot_id → (cls, conf, bbox), used_dets: 已匹配的检测索引集合)
        """
        matches: dict[str, tuple[str, float, tuple[float, float, float, float]]] = {}
        used_dets: set[int] = set()

        if not detections or not self._records:
            return matches, used_dets

        # 计算所有 (det, record) 的 IoU 分数
        candidates: list[tuple[float, int, str]] = []  # (iou, det_idx, slot_id)
        for di, (_cls_name, _conf, det_bbox) in enumerate(detections):
            for slot_id, record in self._records.items():
                iou = _bbox_iou(det_bbox, record.bbox)
                if iou >= self.config.match_iou:
                    candidates.append((iou, di, slot_id))

        # 按 IoU 降序贪心分配
        candidates.sort(key=lambda x: x[0], reverse=True)
        for _iou, di, slot_id in candidates:
            if di in used_dets:
                continue
            if slot_id in matches:
                continue
            cls_name, conf, bbox = detections[di]
            matches[slot_id] = (cls_name, conf, bbox)
            used_dets.add(di)

        return matches, used_dets

    def _get_visible_records(self, current_frame: int) -> list[SlotRecord]:
        """获取当前"在画面中"的记录（最近 disappear_threshold 帧内匹配到过）。

        如果 disappear_threshold=0，则所有记录永不被排除。
        """
        if self._disappear_threshold <= 0:
            return list(self._records.values())
        return [
            r for r in self._records.values()
            if (current_frame - r.last_seen_frame) <= self._disappear_threshold
        ]

    def _build_stats(self, frame_index: int) -> SlotStats:
        """根据当前追踪记录构建 SlotStats。"""
        visible = self._get_visible_records(frame_index)
        occupied = sum(1 for r in visible if r.status == "occupied")
        empty = sum(1 for r in visible if r.status == "empty")
        states = [r.status for r in visible]
        return SlotStats(occupied=occupied, empty=empty, states=states)
