import torch
from ultralytics import YOLO

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO("models/yolo11n.pt")

model.predict(
    source=0,
    device=device,
    imgsz=640,
    conf=0.50,
    show=True
)