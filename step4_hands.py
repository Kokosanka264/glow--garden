"""STEP 4: planting flowers with your hand.

Pinch in the grass (thumb + index finger), drag upwards, release -> a flower grows.
Keys: k - show/hide the camera image, c - clear, q - quit.
"""
import math
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from step1_petal import render, scale
from step3_garden import GRASS_H, H, STEM, W, Grass
from step5_lotus3d import Lotus3D as Lotus

PINCH_ON = 0.35      # fingers pinched when distance < 0.35 * hand size
PINCH_OFF = 0.50     # released when > 0.50 (two thresholds = no flickering at the boundary)
SMOOTHING = 0.5      # cursor motion smoothing
MIN_DRAG = 80        # how many pixels you must drag upwards to plant a flower
ZONE_TOP = H - GRASS_H - 20   # you must pinch below this line (in the grass)
HAND_COLOR = (0.9, 0.85, 0.7)  # cool white (BGR)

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


def track_hands(frame, timestamp_ms):
    """Returns a list of hands: (hand name, 21 points in garden screen pixels)."""
    small = cv2.resize(frame, (640, 360))       # smaller image = faster detection
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
    hands = []
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        pts = [(p.x * W, p.y * H) for p in landmarks]   # x, y are 0..1 -> scale to the garden
        hands.append((handedness[0].category_name, pts))
    return hands


def draw_guide(canvas, start, pos):
    """Preview while dragging: a dashed glowing line from the grass to your fingers."""
    n = max(int(math.dist(start, pos) / 14), 1)
    for i in range(0, n, 2):
        a = np.array(start) + (np.array(pos) - start) * (i / n)
        b = np.array(start) + (np.array(pos) - start) * ((i + 1) / n)
        cv2.line(canvas, tuple(a.astype(int)), tuple(b.astype(int)),
                 tuple(float(v) * 0.6 for v in STEM), 2, cv2.LINE_AA)


rng = np.random.default_rng()
grass = Grass(rng)
flowers = []
state = {}           # state of each hand: "Left"/"Right" -> {pinching, start, pos}
show_camera = False
start_time = time.monotonic()
last = start_time

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)                  # mirror - hand motion matches the screen
    now = time.monotonic()

    canvas = np.zeros((H, W, 3), np.float32)
    if show_camera:                             # dimmed camera image underneath
        canvas += cv2.resize(frame, (W, H)).astype(np.float32) / 255 * 0.12
    grass.draw(canvas, now)
    for f in flowers:
        f.draw(canvas, now)

    seen = set()
    for name, pts in track_hands(frame, int((now - start_time) * 1000)):
        seen.add(name)
        hand_size = math.dist(pts[0], pts[9]) or 1
        pinch = math.dist(pts[4], pts[8]) / hand_size
        raw = ((pts[4][0] + pts[8][0]) / 2, (pts[4][1] + pts[8][1]) / 2)

        s = state.setdefault(name, {"pinching": False, "start": None, "pos": raw})
        s["pos"] = (s["pos"][0] * SMOOTHING + raw[0] * (1 - SMOOTHING),
                    s["pos"][1] * SMOOTHING + raw[1] * (1 - SMOOTHING))
        pos = (int(s["pos"][0]), int(s["pos"][1]))

        if not s["pinching"] and pinch < PINCH_ON:
            s["pinching"] = True
            s["start"] = pos if pos[1] >= ZONE_TOP else None   # only in the grass
        elif s["pinching"] and pinch > PINCH_OFF:
            s["pinching"] = False
            if s["start"] and s["start"][1] - pos[1] >= MIN_DRAG:
                top = int(np.clip(pos[1], 200, H - GRASS_H - 80))
                flowers.append(Lotus(s["start"][0], top, now, rng))
            s["start"] = None

        if s["start"]:
            draw_guide(canvas, s["start"], pos)

        # softly glowing fingertips + cursor (filled = pinched)
        for i in (4, 8, 12, 16, 20):
            cv2.circle(canvas, (int(pts[i][0]), int(pts[i][1])), 3,
                       tuple(v * 0.5 for v in HAND_COLOR), -1, cv2.LINE_AA)
        cv2.circle(canvas, pos, 10, HAND_COLOR, -1 if s["pinching"] else 1, cv2.LINE_AA)

    for name in list(state):                    # the hand left the frame -> forget it
        if name not in seen:
            del state[name]

    out = render(canvas)
    # line showing where the pinch zone starts
    cv2.line(out, (0, ZONE_TOP), (W, ZONE_TOP), (40, 60, 40), 1, cv2.LINE_AA)
    fps = 1 / max(now - last, 1e-6)
    last = now
    cv2.putText(out, f"pinch in the grass and drag up   k - camera   c - clear   q - quit"
                     f"   {fps:.0f} fps", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (160, 160, 160), 1, cv2.LINE_AA)
    cv2.imshow("glow garden", out)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        flowers.clear()
    if key == ord("k"):
        show_camera = not show_camera

cap.release()
cv2.destroyAllWindows()
landmarker.close()
