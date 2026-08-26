from ultralytics import YOLO
import tensorflow as tf


model = YOLO("yolo11n.pt")

model.export(
    format="tflite",
    imgsz=224,
    int8=True,
    data="coco128.yaml",
    nms=False,
    batch=1,
    end2end=False
)