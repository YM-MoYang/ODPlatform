import cv2
from ultralytics import YOLO

from odp_platform.frame_source import create_frame_source

model = YOLO("apps/platform/tests/推理测试/train3-20250704-165500-yolo11n-best.pt")

with create_frame_source("0") as src:
    for frame in src:
        results = model(frame.image, verbose=False)
        annotated = results[0].plot()
        cv2.imshow("YOLO", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cv2.destroyAllWindows()
