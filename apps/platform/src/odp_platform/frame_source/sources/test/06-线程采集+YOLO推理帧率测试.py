#!/usr/bin/env python
# @FileName  :06-线程采集+YOLO推理帧率测试.py
# @Author    :雨霓同学
# @Project   :ODPlatform / frame_source
# @Function  :ThreadedSource 摄像头采集 + YOLO GPU 推理帧率基准测试 + 交互控制
"""
摄像头采集 + YOLO 推理帧率基准测试（GPU 版） + 焦距 / 窗口交互控制。

架构:
    ┌─────────────────┐      ┌──────────────────┐      ┌──────────────┐
    │ 后台采集线程     │ ──→  │  ThreadedSource   │ ──→  │  主线程      │
    │ CameraSource     │      │  (latest 缓冲)    │      │  YOLO 推理   │
    │ MSMF + MJPG 90fps│      │  queue.Queue(1)   │      │  OSD 渲染    │
    └─────────────────┘      └──────────────────┘      └──────────────┘

    采集 ↕ 推理彻底解耦 —— 慢推理不再回压摄像头采集速率。

交互控制:
    鼠标滚轮    — 变焦拉近 / 推远（1.0x ~ 5.0x）
    滑动条      — 焦距倍率滑块
    键盘 1      — 缩小显示窗口
    键盘 2      — 放大显示窗口
    键盘 q      — 退出

用法:
    python 06-线程采集+YOLO推理帧率测试.py

要求:
    - Windows + 支持 MJPG 的 USB 摄像头
    - CUDA GPU（YOLO 推理用）
    - ultralytics >= 8.0
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ── frame_source 导入（仓库内运行）────────────────────────────
from odp_platform.frame_source import (
    CameraConfig,
    create_threaded_source,
)

# ── visualization 导入（美绘引擎）────────────────────────────
from odp_platform.visualization import Visualizer

# ══════════════════════════════════════════════════════════════
#  配置区
# ══════════════════════════════════════════════════════════════

CAMERA_ID = 0                           # 摄像头设备编号
WIDTH = 1280                            # 目标分辨率宽
HEIGHT = 720                            # 目标分辨率高
TARGET_FPS = 90                         # 目标帧率（MJPG 高帧率模式）
BACKEND = "msmf"                        # Windows MSMF 后端
CODEC = "MJPG"                          # FOURCC 编码（高帧率必需）

WARMUP_FRAMES = 30                      # 摄像头预热帧数（MSMF 启动期 fps 不稳）
DURATION = 60                           # 测速总时长（秒）

# YOLO 模型路径（相对于项目根目录的多个候选路径）
_MODEL_CANDIDATES = [
    "apps/platform/tests/推理测试/train3-20250704-165500-yolo11n-best.pt",
    "yolov8n.pt",
]

# 显示限速（避免 imshow 本身拖慢管线）
DISPLAY_FPS = 30
DISPLAY_INTERVAL = 1.0 / DISPLAY_FPS

# ── 焦距控制（数字变焦）─────────────────────────────────────
ZOOM_STEP = 0.1                         # 每次滚轮缩放步长
ZOOM_MIN = 1.0                          # 最小焦距 = 原始画面
ZOOM_MAX = 5.0                          # 最大焦距 = 5 倍放大
ZOOM_TRACKBAR_MIN = int(ZOOM_MIN * 10)  # 滑动条最小值（1.0x → 10）
ZOOM_TRACKBAR_MAX = int(ZOOM_MAX * 10)  # 滑动条最大值（5.0x → 50）

# ── 显示窗口缩放 ────────────────────────────────────────────
DISPLAY_SCALE_STEP = 1.1                # 按键缩放比例
DISPLAY_WIDTH_MIN = 320                 # 窗口最小宽度
DISPLAY_WIDTH_MAX = 3840                # 窗口最大宽度
ASPECT_RATIO = WIDTH / HEIGHT           # 锁定摄像头横纵比

# OSD 样式
WINDOW_NAME = "ThreadedSource + YOLO (MSMF MJPG)"
OSD_COLOR_MAIN = (0, 255, 0)            # 绿色
OSD_COLOR_ACCENT = (0, 220, 255)        # 金色
OSD_COLOR_DIM = (160, 160, 160)         # 灰色
OSD_ALPHA = 0.50                        # 半透明背景
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.85
FONT_THICKNESS = 2


# ══════════════════════════════════════════════════════════════
#  全局交互状态
# ══════════════════════════════════════════════════════════════

zoom_factor = 1.0                       # 当前焦距倍率
display_width = WIDTH                   # 当前显示窗口宽度
display_height = HEIGHT                 # 当前显示窗口高度


# ══════════════════════════════════════════════════════════════
#  OpenCV 回调（必须在 namedWindow 之后注册）
# ══════════════════════════════════════════════════════════════

def _on_trackbar(val: int) -> None:
    """滑动条回调：拖动滑块改变画面焦距。"""
    global zoom_factor
    zoom_factor = val / 10.0            # 整数值 → 实际焦距倍率


def _on_mouse(event: int, x: int, y: int, flags: int, param) -> None:
    """鼠标滚轮回调：上下滚动改变画面焦距。"""
    global zoom_factor
    if event == cv2.EVENT_MOUSEWHEEL:
        if flags > 0:                   # 向上滚动 → 拉近焦距（放大）
            zoom_factor = min(ZOOM_MAX, zoom_factor + ZOOM_STEP)
        else:                           # 向下滚动 → 推远焦距（缩小）
            zoom_factor = max(ZOOM_MIN, zoom_factor - ZOOM_STEP)
        # 同步滑动条位置
        cv2.setTrackbarPos("Zoom", WINDOW_NAME, int(zoom_factor * 10))


# ══════════════════════════════════════════════════════════════
#  工具函数
# ══════════════════════════════════════════════════════════════

def _find_model() -> Path:
    """在当前工作目录及项目根目录搜索 YOLO 模型文件。"""
    cwd = Path.cwd()
    search_roots = [cwd]
    for p in [cwd] + list(cwd.parents):
        if (p / ".odp-workspace").exists():
            search_roots.insert(0, p)
            break

    for root in search_roots:
        for candidate in _MODEL_CANDIDATES:
            path = root / candidate
            if path.exists():
                return path.resolve()

    raise FileNotFoundError(
        "未找到 YOLO 模型文件，尝试了以下路径:\n"
        + "\n".join(f"  {r / c}" for r in search_roots for c in _MODEL_CANDIDATES)
    )


def _apply_zoom(frame_img: np.ndarray, zoom: float, target_w: int, target_h: int) -> np.ndarray:
    """数字变焦：裁切画面中心区域后缩放到目标尺寸。

    Args:
        frame_img: 原始画面
        zoom:      焦距倍率（1.0 = 原始，2.0 = 2x 放大）
        target_w:  输出宽度
        target_h:  输出高度

    Returns:
        变焦后的画面
    """
    if zoom <= 1.0:
        return cv2.resize(frame_img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    h, w = frame_img.shape[:2]
    crop_w = int(w / zoom)
    crop_h = int(h / zoom)
    x1 = (w - crop_w) // 2
    y1 = (h - crop_h) // 2
    cropped = frame_img[y1:y1 + crop_h, x1:x1 + crop_w]
    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _draw_osd(
    frame_img: np.ndarray,
    cap_fps: float,
    inf_fps: float,
    infer_ms: float,
    frame_count: int,
    elapsed: float,
    gpu_name: str,
) -> None:
    """在帧上绘制半透明 OSD 信息面板。

    6 行信息:
        采集 FPS  /  推理 FPS  /  推理耗时(ms)
        帧计数    /  已运行时间  /  变焦+窗口
        GPU 名称
    """
    h, w = frame_img.shape[:2]

    # 半透明背景板（左上角）
    overlay = frame_img.copy()
    panel_w = 720
    panel_h = 210
    cv2.rectangle(overlay, (10, 8), (10 + panel_w, 8 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, OSD_ALPHA, frame_img, 1.0 - OSD_ALPHA, 0, frame_img)

    def _put(text: str, row: int, color: tuple[int, int, int] = OSD_COLOR_MAIN) -> None:
        y = 40 + row * 34
        cv2.putText(frame_img, text, (20, y), FONT, FONT_SCALE, color, FONT_THICKNESS)

    remaining = max(0.0, DURATION - elapsed) if DURATION > 0 else 0.0

    _put(f"Capture  : {cap_fps:6.1f} fps  (target {TARGET_FPS})", 0, OSD_COLOR_MAIN)
    _put(f"Inference: {inf_fps:6.1f} fps  (GPU)", 1, OSD_COLOR_ACCENT)
    _put(f"Infer time: {infer_ms:6.1f} ms   (per frame, GPU)", 2, OSD_COLOR_DIM)
    _put(f"Frames   : {frame_count:6d}      Elapsed: {elapsed:5.1f}s", 3, OSD_COLOR_MAIN)
    _put(f"Zoom     : {zoom_factor:.1f}x           Display: {display_width}x{display_height}", 4, OSD_COLOR_ACCENT)
    _put(f"GPU      : {gpu_name}", 5, OSD_COLOR_ACCENT)

    # 底部进度条
    bar_x1 = 20
    bar_x2 = int(min(elapsed / DURATION, 1.0) * (w - 40)) if DURATION > 0 else w - 40
    bar_y = h - 24
    cv2.rectangle(frame_img, (bar_x1, bar_y), (w - 20, bar_y + 14), (50, 50, 50), -1)
    cv2.rectangle(frame_img, (bar_x1, bar_y), (20 + bar_x2, bar_y + 14), (0, 210, 80), -1)
    if DURATION > 0:
        cv2.putText(frame_img, f"{remaining:.0f}s", (w - 100, bar_y - 8),
                    FONT, 0.6, OSD_COLOR_DIM, 1)


def _draw_controls_panel(frame_img: np.ndarray) -> None:
    """在画面右上角绘制操作提示面板。"""
    h, w = frame_img.shape[:2]
    panel_w, panel_h = 290, 210
    px = w - panel_w - 10
    py = 10

    overlay = frame_img.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (40, 40, 40), -1)
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (100, 100, 100), 2)

    # 标题
    cv2.putText(overlay, "Controls", (px + 10, py + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.line(overlay, (px + 10, py + 35), (px + panel_w - 10, py + 35), (100, 100, 100), 1)

    controls = [
        ("Mouse Scroll", "Zoom in/out"),
        ("Trackbar", "Zoom slider"),
        ("Key [1]", "Shrink window"),
        ("Key [2]", "Enlarge window"),
        ("Key [Q]", "Quit"),
        ("Key [R]", "Reset zoom & window"),
    ]
    for i, (label, desc) in enumerate(controls):
        cy = py + 58 + i * 25
        cv2.putText(overlay, label, (px + 10, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        cv2.putText(overlay, desc, (px + 130, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    cv2.addWeighted(overlay, 0.75, frame_img, 0.25, 0, frame_img)


# ══════════════════════════════════════════════════════════════
#  主程序
# ══════════════════════════════════════════════════════════════

def main() -> None:
    global zoom_factor, display_width, display_height

    # ── 0. 环境准备 ──────────────────────────────────────────
    os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

    # ── 1. GPU 信息 ──────────────────────────────────────────
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        device_str = "cuda:0"
    else:
        gpu_name = "CPU (无 CUDA)"
        device_str = "cpu"
        print("[警告] 未检测到 CUDA，推理将在 CPU 上运行，帧率可能很低")

    model_path = _find_model()
    print(f"GPU: {gpu_name}")
    print(f"模型: {model_path}")

    # ── 2. 加载 YOLO 模型 ────────────────────────────────────
    model = YOLO(str(model_path))
    model.to(device_str)

    # 创建可视化器(替换 .plot(), 支持中文+碰撞检测+美绘)
    viz = Visualizer(class_names=model.names, font_size=22)

    print("预热推理中...")
    dummy = np.random.randint(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    _ = model(dummy, verbose=False)
    print("预热完成\n")

    # ── 3. 创建摄像头 + 线程化包装 ────────────────────────────
    camera_cfg = CameraConfig(
        camera_id=CAMERA_ID,
        width=WIDTH,
        height=HEIGHT,
        fps=TARGET_FPS,
        backend=BACKEND,
        codec=CODEC,
    )

    # ── 4. 创建窗口并注册交互回调 ──────────────────────────────
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("Zoom", WINDOW_NAME, ZOOM_TRACKBAR_MIN, ZOOM_TRACKBAR_MAX, _on_trackbar)
    cv2.setTrackbarPos("Zoom", WINDOW_NAME, int(zoom_factor * 10))
    cv2.setMouseCallback(WINDOW_NAME, _on_mouse)

    # ── 5. 统计变量 ──────────────────────────────────────────
    cap_frame_count = 0
    inf_frame_count = 0
    total_inf_time_ns = 0
    cap_timestamps: list[float] = []
    inf_timestamps: list[float] = []

    cap_min_fps = float("inf")
    cap_max_fps = 0.0
    inf_min_fps = float("inf")
    inf_max_fps = 0.0

    display_cap_fps = 0.0
    display_inf_fps = 0.0
    display_infer_ms = 0.0

    t_start: float | None = None

    # ── 6. 主循环 ────────────────────────────────────────────
    with create_threaded_source(
        str(CAMERA_ID),
        camera_config=camera_cfg,
        warmup_frames=WARMUP_FRAMES,
        buffer="latest",
        read_timeout=10.0,
    ) as src:
        print("=" * 62)
        print(f"  摄像头 #{CAMERA_ID}  后端: {BACKEND}  编码: {CODEC}")
        print(f"  目标: {WIDTH}x{HEIGHT} @ {TARGET_FPS}fps")
        print(f"  测速: {DURATION}s（按 q 提前结束）")
        print("  架构: ThreadedSource(latest) → YOLO GPU")
        print("  操作: 鼠标滚轮=变焦  1/2=窗口缩放  r=重置  q=退出")
        print("=" * 62)
        print()

        t_start = time.perf_counter()
        t_slide = t_start
        cap_slide_count = 0
        inf_slide_count = 0
        last_display = 0.0

        for frame in src:
            now = time.perf_counter()
            elapsed = now - t_start

            # ── 采集统计 ──────────────────────────────────────
            cap_frame_count += 1
            cap_slide_count += 1

            # ── YOLO 推理（GPU） ──────────────────────────────
            t_inf_start = time.perf_counter_ns()
            results = model(frame.image, verbose=False)
            t_inf_end = time.perf_counter_ns()

            inf_frame_count += 1
            inf_slide_count += 1
            total_inf_time_ns += (t_inf_end - t_inf_start)
            display_infer_ms = (t_inf_end - t_inf_start) / 1e6

            # ── 绘制检测结果(Visualizer 美绘引擎)─────────────────
            annotated = viz.draw_from_ultralytics(frame.image.copy(), results[0])

            # ── OSD 叠加 ───────────────────────────────────────
            _draw_osd(
                annotated,
                display_cap_fps,
                display_inf_fps,
                display_infer_ms,
                cap_frame_count,
                elapsed,
                gpu_name,
            )

            # ── 操作提示面板 ───────────────────────────────────
            _draw_controls_panel(annotated)

            # ── 焦距裁切 + 窗口缩放 ────────────────────────────
            display_frame = _apply_zoom(annotated, zoom_factor, display_width, display_height)

            # ── 每秒统计刷新 ──────────────────────────────────
            if now - t_slide >= 1.0:
                slide_dur = now - t_slide
                cap_inst = cap_slide_count / slide_dur
                inf_inst = inf_slide_count / slide_dur

                cap_timestamps.append(cap_inst)
                inf_timestamps.append(inf_inst)
                cap_min_fps = min(cap_min_fps, cap_inst)
                cap_max_fps = max(cap_max_fps, cap_inst)
                inf_min_fps = min(inf_min_fps, inf_inst)
                inf_max_fps = max(inf_max_fps, inf_inst)

                avg_cap = cap_frame_count / elapsed if elapsed > 0 else 0.0
                avg_inf = inf_frame_count / elapsed if elapsed > 0 else 0.0
                remaining = max(0.0, DURATION - elapsed)

                print(
                    f"  [{elapsed:5.1f}s]"
                    f"  采集={cap_inst:5.1f} fps (avg {avg_cap:.1f})"
                    f"  推理={inf_inst:5.1f} fps (avg {avg_inf:.1f})"
                    f"  推理耗时={display_infer_ms:.1f}ms"
                    f"  变焦={zoom_factor:.1f}x"
                    f"  剩余={remaining:.0f}s"
                )

                display_cap_fps = cap_inst
                display_inf_fps = inf_inst
                t_slide, cap_slide_count, inf_slide_count = now, 0, 0

            # ── 显示（限速 30fps） ─────────────────────────────
            if now - last_display >= DISPLAY_INTERVAL:
                cv2.imshow(WINDOW_NAME, display_frame)
                last_display = now

            # ── 按键处理 ───────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("\n[q] 用户提前终止")
                break
            elif key == ord("1"):       # 缩小窗口
                display_width = max(DISPLAY_WIDTH_MIN, int(display_width / DISPLAY_SCALE_STEP))
                display_height = int(display_width / ASPECT_RATIO)
                cv2.resizeWindow(WINDOW_NAME, display_width, display_height)
            elif key == ord("2"):       # 放大窗口
                display_width = min(DISPLAY_WIDTH_MAX, int(display_width * DISPLAY_SCALE_STEP))
                display_height = int(display_width / ASPECT_RATIO)
                cv2.resizeWindow(WINDOW_NAME, display_width, display_height)
            elif key == ord("r"):       # 重置变焦和窗口
                zoom_factor = 1.0
                display_width = WIDTH
                display_height = HEIGHT
                cv2.setTrackbarPos("Zoom", WINDOW_NAME, ZOOM_TRACKBAR_MIN)
                cv2.resizeWindow(WINDOW_NAME, display_width, display_height)

            # 到达测速时长
            if DURATION > 0 and elapsed >= DURATION:
                print(f"\n[定时] 已达到测速时长 {DURATION}s")
                break

    # ── 7. 收尾与报告 ────────────────────────────────────────
    cv2.destroyAllWindows()

    if t_start is None:
        return

    elapsed_total = time.perf_counter() - t_start
    avg_cap_final = cap_frame_count / elapsed_total if elapsed_total > 0 else 0.0
    avg_inf_final = inf_frame_count / elapsed_total if elapsed_total > 0 else 0.0
    avg_inf_ms = (total_inf_time_ns / inf_frame_count / 1e6) if inf_frame_count > 0 else 0.0

    print()
    print("=" * 62)
    print("                       基准测试报告")
    print("=" * 62)
    print(f"  GPU          : {gpu_name}")
    print(f"  模型          : {model_path.name}")
    print(f"  摄像头        : #{CAMERA_ID}  {BACKEND.upper()} + {CODEC}")
    print(f"  分辨率        : {WIDTH}x{HEIGHT}  (target {TARGET_FPS} fps)")
    print("  架构          : ThreadedSource(latest) → YOLO GPU")
    print("-" * 62)
    print(f"  总帧数        : {cap_frame_count}  (采集)  /  {inf_frame_count}  (推理)")
    print(f"  总耗时        : {elapsed_total:.2f} s")
    print()

    print("  ── 采集 FPS ──")
    print(f"    平均值       : {avg_cap_final:6.1f}")
    print(f"    峰值         : {cap_max_fps:6.1f}")
    print(f"    低谷         : {cap_min_fps:6.1f}")
    print()

    print("  ── 推理 FPS ──")
    print(f"    平均值       : {avg_inf_final:6.1f}")
    print(f"    峰值         : {inf_max_fps:6.1f}")
    print(f"    低谷         : {inf_min_fps:6.1f}")
    print(f"    平均推理耗时   : {avg_inf_ms:6.1f} ms / frame")
    print()

    cap_stability = (cap_min_fps / cap_max_fps * 100) if cap_max_fps > 0 else 0
    inf_stability = (inf_min_fps / inf_max_fps * 100) if inf_max_fps > 0 else 0
    print("  ── 稳定性 ──")
    print(f"    采集稳定性   : {cap_stability:.1f}%  (低谷/峰值)")
    print(f"    推理稳定性   : {inf_stability:.1f}%  (低谷/峰值)")
    print()

    if avg_cap_final > 0 and avg_inf_final > 0:
        if avg_inf_final < avg_cap_final * 0.8:
            bottleneck = "GPU 推理（推理 FPS 显著低于采集 FPS）"
        elif avg_cap_final < TARGET_FPS * 0.5:
            bottleneck = "摄像头采集（采集 FPS 远低于目标）"
        else:
            bottleneck = "无明显瓶颈（采集与推理接近）"
        print("  ── 瓶颈分析 ──")
        print(f"    {bottleneck}")
        print()

    print("=" * 62)


if __name__ == "__main__":
    main()
