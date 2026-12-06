from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("D:/ODPlatform/apps/platform/tests/推理测试/train3-20250704-165500-yolo11n-best.pt")
    model.predict(source=0,show=True)
