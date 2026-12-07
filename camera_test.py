"""Camera test: shows the mirrored webcam image. Press q to quit."""
import cv2

cap = None
# Camera 1 = MacBook built-in camera, camera 0 = iPhone (Continuity Camera)
for index in (1, 0, 2):
    c = cv2.VideoCapture(index)
    if c.isOpened() and c.read()[0]:
        cap = c
        print(f"Using camera {index}")
        break
    c.release()
if cap is None:
    raise SystemExit("No working camera found - check camera permissions.")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    cv2.imshow("camera", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
