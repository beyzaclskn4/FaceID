
from ultralytics import YOLO

# 1. Hazır bir YOLOv8 modeli seç (küçük, hızlı ve eğitime uygun)
model = YOLO("yolov8n.pt")  # 'n' nano model, hızlıdır

# 2. Eğitimi başlat
model.train(
    data="datasettingB/data.yaml",  # kendi yolunu yaz
    epochs=10,                          # istersen azaltabilirsin
    imgsz=640,                          # resim boyutu
    batch=2,                           # sistemin destekliyorsa 16 iyidir
    name="face_detection_model"        # eğitim çıktısının adı
)

