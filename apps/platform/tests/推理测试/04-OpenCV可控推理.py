#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :04-opencv-输入输出控制.py
# @Time      :2026/6/13 09:45:21
# @Author    :雨霓同学
# @Project   :ODPlatform-stu
# @Function  :
import  cv2, time

from ultralytics import YOLO


# 输入控制: 请求摄像头按这个参数采集画面
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# 输出控制: 显示画面的参数
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

# 焦距控制: 鼠标滚轮 + 滑动条缩放画面（模拟变焦效果）
zoom_factor = 1.0
ZOOM_STEP = 0.1   # 每次滚轮缩放步长
ZOOM_MIN = 1.0    # 最小焦距（原始画面）
ZOOM_MAX = 5.0    # 最大焦距（5 倍放大）

# 滑动条参数（OpenCV trackbar 只支持整数，1 单位 = 0.1x 焦距）
ZOOM_TRACKBAR_MIN = int(ZOOM_MIN * 10)  # 10 → 1.0x
ZOOM_TRACKBAR_MAX = int(ZOOM_MAX * 10)  # 50 → 5.0x

# 显示窗口缩放参数（1/2 键实时调节软件窗口大小）
DISPLAY_SCALE_STEP = 1.1  # 每次按键缩放 10%
DISPLAY_MIN = 320
DISPLAY_MAX = 3840
ASPECT_RATIO = CAMERA_WIDTH / CAMERA_HEIGHT  # 锁定摄像头横纵比，防止缩放漂移

def on_trackbar(val):
    """滑动条回调：拖动滑块改变画面焦距。"""
    global zoom_factor
    zoom_factor = val / 10.0  # 整数值 → 实际焦距倍率


def on_mouse(event, x, y, flags, param):
    """鼠标滚轮回调：上下滚动改变画面焦距（zoom）。"""
    global zoom_factor
    if event == cv2.EVENT_MOUSEWHEEL:
        if flags > 0:  # 向上滚动 → 拉近焦距（放大）
            zoom_factor = min(ZOOM_MAX, zoom_factor + ZOOM_STEP)
        else:          # 向下滚动 → 推远焦距（缩小）
            zoom_factor = max(ZOOM_MIN, zoom_factor - ZOOM_STEP)
        # 同步滑动条位置
        cv2.setTrackbarPos("Zoom", "YOLOv8 Inference", int(zoom_factor * 10))


model = YOLO("apps/platform/tests/推理测试/train3-20250704-165500-yolo11n-best.pt")  # 加载训练好的模型权重
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
actual_fps = cap.get(cv2.CAP_PROP_FPS)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if total_frames > 0:
    print(f"摄像头参数: {actual_width} * {actual_height} @ {actual_fps}, 总帧数: {total_frames}")
else:
    print(f"摄像头参数: {actual_width} * {actual_height} @ {actual_fps} 没有总帧数")

frame_index = 0
fps = 0
last_time = time.time()

# 创建窗口并注册滑动条 + 鼠标滚轮回调（必须在 imshow 之前）
cv2.namedWindow("YOLOv8 Inference", cv2.WINDOW_AUTOSIZE)  # 窗口自动跟随画面尺寸
cv2.createTrackbar("Zoom", "YOLOv8 Inference", ZOOM_TRACKBAR_MIN, ZOOM_TRACKBAR_MAX, on_trackbar)
cv2.setTrackbarPos("Zoom", "YOLOv8 Inference", int(zoom_factor * 10))  # 初始值 1.0x
cv2.setMouseCallback("YOLOv8 Inference", on_mouse)

while True:
    ret, frame = cap.read()  # 读取一帧
    if not ret:
        break
    t_start = time.time()
    results = model(frame, verbose=False)  # 跑单帧推理
    t_end = time.time()
    infer_ms= (t_end - t_start) * 1000

    now = time.time()
    fps = 1 / (now - last_time)
    last_time = now
    h,w = frame.shape[:2]  # 当前画面的尺寸

    annotated_frame = results[0].plot()  # 拿到结果做渲染
    cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Infer: {infer_ms:.2f} ms", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Frame: {frame_index}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Camera: {actual_width}x{actual_height}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Display: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT}", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(annotated_frame, f"Zoom: {zoom_factor:.1f}x", (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # 输出控制: 先应用焦距裁剪，再缩放到显示窗口尺寸
    if zoom_factor > 1.0:
        # 模拟变焦：裁切画面中心区域后放大到显示尺寸
        h, w = annotated_frame.shape[:2]
        crop_w = int(w / zoom_factor)
        crop_h = int(h / zoom_factor)
        x1 = (w - crop_w) // 2
        y1 = (h - crop_h) // 2
        cropped = annotated_frame[y1:y1 + crop_h, x1:x1 + crop_w]
        display_frame = cv2.resize(cropped, (DISPLAY_WIDTH, DISPLAY_HEIGHT), interpolation=cv2.INTER_LINEAR)
    elif DISPLAY_WIDTH is not None and DISPLAY_HEIGHT is not None:
        display_frame = cv2.resize(annotated_frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT), interpolation=cv2.INTER_LINEAR)
    else:
        display_frame = annotated_frame

    # --- 绘制操作提示面板（右上角半透明覆盖层）---
    panel_w, panel_h = 280, 175
    px = display_frame.shape[1] - panel_w - 10
    py = 10

    overlay = display_frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (40, 40, 40), -1)
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (100, 100, 100), 2)

    # 标题
    cv2.putText(overlay, "Controls", (px + 10, py + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.line(overlay, (px + 10, py + 32), (px + panel_w - 10, py + 32), (100, 100, 100), 1)

    # 操作项
    controls = [
        ("Mouse Scroll", "Zoom in/out"),
        ("Trackbar", "Zoom slider"),
        ("Key [1]", "Shrink window"),
        ("Key [2]", "Enlarge window"),
        ("Key [Q]", "Quit"),
    ]
    for i, (label, desc) in enumerate(controls):
        cy = py + 55 + i * 24
        cv2.putText(overlay, label, (px + 10, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        cv2.putText(overlay, desc, (px + 130, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    display_frame = cv2.addWeighted(overlay, 0.75, display_frame, 0.25, 0)

    cv2.imshow("YOLOv8 Inference", display_frame)  # 显示绘制的结果
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):  # 退出机制
        break
    elif key == ord("2"):  # 2 键放大显示窗口
        DISPLAY_WIDTH = min(DISPLAY_MAX, int(DISPLAY_WIDTH * DISPLAY_SCALE_STEP))
        DISPLAY_HEIGHT = int(DISPLAY_WIDTH / ASPECT_RATIO)
    elif key == ord("1"):  # 1 键缩小显示窗口
        DISPLAY_WIDTH = max(DISPLAY_MIN, int(DISPLAY_WIDTH / DISPLAY_SCALE_STEP))
        DISPLAY_HEIGHT = int(DISPLAY_WIDTH / ASPECT_RATIO)
    frame_index += 1
cap.release()
cv2.destroyAllWindows()