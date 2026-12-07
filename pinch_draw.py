"""Pinch drawing: pinch in the zone at the bottom of the screen, drag, and release
to draw a straight glowing line. Keys: c - clear, q - quit."""
import math
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

ZONE_HEIGHT = 0.18     # start zone: bottom 18% of the screen
PINCH_ON = 0.35        # fingers pinched when distance < 0.35 * hand size
PINCH_OFF = 0.50       # fingers released when distance > 0.50 * hand size
SMOOTHING = 0.5        # motion smoothing (0 = none, closer to 1 = stronger)
LINE_COLOR = (180, 105, 255)  # pink (BGR)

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


def draw_glow_line(img, a, b):
    """Glowing line: wide transparent halo + bright core."""
    glow = img.copy()
    cv2.line(glow, a, b, LINE_COLOR, 18, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35, img, 0.65, 0, img)
    cv2.line(img, a, b, LINE_COLOR, 6, cv2.LINE_AA)
    cv2.line(img, a, b, (255, 255, 255), 2, cv2.LINE_AA)


lines = []   # finished lines: (start, end)
hands = {}   # state of each hand: "Left"/"Right" -> {pinching, start, pos}

start_time = time.monotonic()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    zone_top = int(h * (1 - ZONE_HEIGHT))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(
        image, int((time.monotonic() - start_time) * 1000)
    )

    # Start zone at the bottom of the screen
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, zone_top), (w, h), LINE_COLOR, -1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.line(frame, (0, zone_top), (w, zone_top), LINE_COLOR, 2)

    seen = set()
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        key = handedness[0].category_name
        seen.add(key)
        pts = [(p.x * w, p.y * h) for p in landmarks]

        # Pinch = thumb tip (4) close to index tip (8),
        # relative to hand size (wrist 0 -> base of middle finger 9)
        hand_size = math.dist(pts[0], pts[9]) or 1
        pinch_dist = math.dist(pts[4], pts[8]) / hand_size
        raw = ((pts[4][0] + pts[8][0]) / 2, (pts[4][1] + pts[8][1]) / 2)

        state = hands.setdefault(key, {"pinching": False, "start": None, "pos": raw})
        px, py = state["pos"]
        state["pos"] = (px * SMOOTHING + raw[0] * (1 - SMOOTHING),
                        py * SMOOTHING + raw[1] * (1 - SMOOTHING))
        pos = (int(state["pos"][0]), int(state["pos"][1]))

        if not state["pinching"] and pinch_dist < PINCH_ON:
            state["pinching"] = True
            # a line only starts when you pinch inside the bottom zone
            state["start"] = pos if pos[1] >= zone_top else None
        elif state["pinching"] and pinch_dist > PINCH_OFF:
            state["pinching"] = False
            if state["start"]:
                lines.append((state["start"], pos))
            state["start"] = None

        if state["start"]:
            draw_glow_line(frame, state["start"], pos)

        # cursor: filled = pinched, hollow = open fingers
        cv2.circle(frame, pos, 10, (255, 255, 255), -1 if state["pinching"] else 2)

    # the hand left the frame while drawing -> keep the line
    for key in list(hands):
        if key not in seen:
            s = hands.pop(key)
            if s["start"]:
                lines.append((s["start"], (int(s["pos"][0]), int(s["pos"][1]))))

    for a, b in lines:
        draw_glow_line(frame, a, b)

    cv2.putText(frame, "q - quit   c - clear", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow("glow garden", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        lines.clear()

cap.release()
cv2.destroyAllWindows()
landmarker.close()
