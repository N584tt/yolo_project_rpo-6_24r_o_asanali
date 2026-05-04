import cv2
from ultralytics import YOLO

# Загружаем обученную модель (best.pt из папки runs/detect/train-5/weights)
model = YOLO("best.pt").to("cpu")

cap = cv2.VideoCapture(0)

i = 0
last_results = None  # сохраняем последние результаты

while True:
    ret, frame = cap.read()
    if not ret:
        break

    i += 1

    # Обновляем предсказание только на каждом 3-м кадре
    if i % 3 == 0:
        results = model.predict(frame)
        last_results = results

    # Если есть результаты — рисуем боксы
    if last_results is not None:
        annotated_frame = last_results[0].plot()
    else:
        annotated_frame = frame

    cv2.imshow("YOLOv8 Custom Detection", annotated_frame)

    # Esc для выхода
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
