#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :02-Opencv接管输入源.py
# @Time      :2026/6/13 09:23:49
# @Author    :雨霓同学
# @Project   :ODPlatform-stu
# @Function  :使用 OpenCV 接管摄像头输入，手动逐帧送入 YOLO 推理并实时渲染检测结果

import cv2
from ultralytics import YOLO
import time
model = YOLO("apps/platform/tests/推理测试/train3-20250704-165500-yolo11n-best.pt")
cap = cv2.VideoCapture(0)  # 自己开摄像头

frame_index = 0
fps = 0
last_time = time.time()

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
    cv2.putText(annotated_frame, f"Size: {w}x{h}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("YOLOv8 Inference", annotated_frame)  # 显示绘制的结果
    if cv2.waitKey(1) & 0xFF == ord("q"):  # 退出机制
        break
    frame_index += 1
cap.release()
cv2.destroyAllWindows()