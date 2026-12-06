#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :02-Opencv接管输入源.py
# @Time      :2026/6/13 09:23:49
# @Author    :雨霓同学
# @Project   :ODPlatform-stu
# @Function  :使用 OpenCV 接管摄像头输入，手动逐帧送入 YOLO 推理并实时渲染检测结果

import cv2
from ultralytics import YOLO

model = YOLO("apps/platform/tests/推理测试/train3-20250704-165500-yolo11n-best.pt")  # 加载训练好的模型权重
cap = cv2.VideoCapture(0)  # 自己开摄像头

while True:
    ret, frame = cap.read()  # 读取一帧
    if not ret:
        break
    results = model(frame, verbose=False)  # 跑单帧推理
    annotated_frame = results[0].plot()  # 拿到结果做渲染
    cv2.imshow("YOLOv8 Inference", annotated_frame)  # 显示绘制的结果
    if cv2.waitKey(1) & 0xFF == ord("q"):  # 退出机制
        break
cap.release()
cv2.destroyAllWindows()