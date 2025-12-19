
from ultralytics import YOLO
import cv2
import os

model = YOLO("runs/detect/face_detection_model2/weights/best.pt")

image_path = r"C:\Users\beyza\OneDrive\Masaüstü\beyzaface\test7.jpg"

if not os.path.exists(image_path):
    print("❌ HATA: Dosya bulunamadı:", image_path)
    exit()

img = cv2.imread(image_path)
results = model(img)

# Tahmin sonuçlarını çiz
annotated = results[0].plot()

# 👇 Görüntüyü yeniden boyutlandır (örnek: %50 oranında küçült)
scale_percent = 20 # 50% daha küçük
width = int(annotated.shape[1] * scale_percent / 100)
height = int(annotated.shape[0] * scale_percent / 100)
resized = cv2.resize(annotated, (width, height))

# Göster
cv2.imshow("Yüz Tespiti (Küçültülmüş)", resized)
cv2.waitKey(0)
cv2.destroyAllWindows()
