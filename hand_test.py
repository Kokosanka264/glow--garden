"""Hand tracking test: draws the 21 hand landmarks on the webcam image. Press q to quit."""
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# Connections between the 21 hand landmarks (thumb, fingers, wrist)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # little finger
    (0, 17),
]

# Hand landmark model
landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
)

# Camera 1 = MacBook, camera 0 = iPhone (Continuity Camera) when it is connected
cap = None
for index in (1, 0, 2):
    c = cv2.VideoCapture(index)
    if c.isOpened() and c.read()[0]:
        cap = c
        print(f"Using camera {index}")
        break
    c.release()
if cap is None:
    raise SystemExit("No working camera found - check camera permissions.")

start = time.monotonic()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int((time.monotonic() - start) * 1000)
    result = landmarker.detect_for_video(image, timestamp_ms)

    for hand in result.hand_landmarks:
        points = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], (255, 255, 255), 2)
        for x, y in points:
            cv2.circle(frame, (x, y), 5, (180, 105, 255), -1)

    cv2.imshow("hands", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
landmarker.close()
