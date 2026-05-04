import cv2
from ultralytics import YOLO

# Загружаем модель
model = YOLO("yolov8n.pt").to("cpu")

cap = cv2.VideoCapture(0)

i = 0
last_results = None  # сохраняем последние результаты

while True:
    ret, frame = cap.read()
    if not ret:
        break

    i += 1

    if i % 3 == 0:  # обновляем предсказание только на каждом 3-м кадре
        results = model.predict(frame)
        last_results = results  # сохраняем новые результаты

    if last_results is not None:
        annotated_frame = last_results[0].plot()
    else:
        annotated_frame = frame

    cv2.imshow("YOLOv8 Face Detection", annotated_frame)

    # Esc для выхода
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
