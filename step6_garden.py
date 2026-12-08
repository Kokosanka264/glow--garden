"""STEP 6: the garden - a pond, water lilies, lotuses, lilies and lilies of the valley, ASCII style.

Hand:  pinch at the bottom (thumb + index finger), drag upwards, release -> a plant grows
       (a random lotus or lily with 1-3 flowers per stem, or a lily of the valley).
       A short pinch IN THE POND (without dragging) -> a water lily floats up.
Mouse: a click on the grass -> a plant of random height grows right there;
       or press, drag upwards and release to choose the height yourself.
Keys:  a - style (ASCII + glow / ASCII only / glow), s - character size, k - camera,
       c - clear, q - quit.
"""
import math
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from step1_petal import render
from step3_garden import H, STEM, W
from step6_flowers import Plant
from step6_pond import CELL_SIZES, GRASS_TOP_OFFSET, Pond, SoftGrass, ascii_filter, in_pond, tone
from step7_valley import LilyOfTheValley

PINCH_ON, PINCH_OFF = 0.35, 0.50
SMOOTHING = 0.5
MIN_DRAG = 80                   # how many px you must drag upwards to plant something
ZONE_TOP = H - GRASS_TOP_OFFSET  # you must pinch below this line (in the grass)
HAND_COLOR = (0.9, 0.85, 0.7)
STYLES = ["ascii + glow", "ascii", "glow"]
KINDS = ["lotus", "lily", "valley"]   # flower species (one counter per species)
COLORS = 3                            # color versions of each species - picked at random
MAX_PER_KIND = 2                      # each species may appear at most 2 times per round


def open_camera():
    # Camera 1 = MacBook, camera 0 = iPhone (Continuity Camera) when it is connected
    for index in (1, 0, 2):
        c = cv2.VideoCapture(index)
        if c.isOpened() and c.read()[0]:
            print(f"Using camera {index}")
            return c
        c.release()
    print("No camera found - only the mouse works.")
    return None


class Garden:
    def __init__(self):
        self.rng = np.random.default_rng()
        now = time.monotonic()
        self.pond = Pond(self.rng, now)
        self.grass = SoftGrass(self.rng)
        self.plants = []
        # counting table: counts[i] = how many times species KINDS[i] has appeared this round
        self.counts = np.zeros(len(KINDS), int)

    def next_variant(self):
        """Draws a random species. If it has already appeared 2 times, it draws again.
        When every species has appeared 2 times, the table is reset.
        The color is always fully random."""
        if (self.counts >= MAX_PER_KIND).all():
            self.counts[:] = 0
            print("Every flower appeared 2 times - the table starts from zero.")
        while True:
            k = int(self.rng.integers(len(KINDS)))
            if self.counts[k] < MAX_PER_KIND:
                break
        self.counts[k] += 1
        c = int(self.rng.integers(COLORS))
        table = ", ".join(f"{name}: {n}" for name, n in zip(KINDS, self.counts))
        print(f"{KINDS[k]} (color {c + 1}) | table: {table}")
        return KINDS[k], c

    def release(self, start, pos, now, click=False):
        """End of a gesture: start = where you pinched, pos = where you released.
        click=True (mouse): a simple click on the grass also plants - with a random height."""
        dragged = start[1] - pos[1] >= MIN_DRAG
        if dragged or (click and not in_pond(*start, margin=0.85)):
            base_y = min(start[1], H - 4)
            top = pos[1] if dragged else base_y - self.rng.uniform(230, 400)
            top_y = int(np.clip(top, 140, base_y - 110))
            kind, shade = self.next_variant()
            if kind == "valley":
                plant = LilyOfTheValley(start[0], base_y, top_y, now, self.rng, shade=shade)
            else:
                plant = Plant(kind, start[0], base_y, top_y, now, self.rng, shade=shade)
            self.plants.append(plant)
            if in_pond(*start):
                self.pond.ripple(start[0], start[1], now)
        elif in_pond(*start, margin=0.85):
            self.pond.add_lily(start[0], start[1], now)

    def draw(self, canvas, now):
        self.grass.draw(canvas, now)
        self.pond.draw(canvas, now)
        for p in self.plants:
            p.draw(canvas, now)


def draw_guide(canvas, start, pos):
    """Preview while dragging: a dashed glowing line."""
    n = max(int(math.dist(start, pos) / 14), 1)
    s, e = np.array(start, float), np.array(pos, float)
    for i in range(0, n, 2):
        a, b = s + (e - s) * (i / n), s + (e - s) * ((i + 1) / n)
        cv2.line(canvas, tuple(a.astype(int)), tuple(b.astype(int)),
                 tuple(v * 0.6 for v in STEM), 2, cv2.LINE_AA)


if __name__ == "__main__":
    cap = open_camera()
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))

    garden = Garden()
    hands = {}                      # hand state: name -> {pinching, start, pos}
    mouse = {"start": None, "pos": (0, 0)}
    style, show_camera = 0, False
    cell = 0                        # index into CELL_SIZES
    start_time = last = time.monotonic()

    def on_mouse(event, x, y, flags, param):
        mouse["pos"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and y >= ZONE_TOP:
            mouse["start"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and mouse["start"]:
            garden.release(mouse["start"], (x, y), time.monotonic(), click=True)
            mouse["start"] = None

    cv2.namedWindow("glow garden")
    cv2.setMouseCallback("glow garden", on_mouse)

    while True:
        now = time.monotonic()
        frame = None
        if cap is not None:
            ok, frame = cap.read()
            frame = cv2.flip(frame, 1) if ok else None

        canvas = np.zeros((H, W, 3), np.float32)
        if show_camera and frame is not None:
            canvas += cv2.resize(frame, (W, H)).astype(np.float32) / 255 * 0.12
        garden.draw(canvas, now)

        # --- hands ---
        seen = set()
        if frame is not None:
            small = cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=small),
                int((now - start_time) * 1000))
            for lms, handed in zip(result.hand_landmarks, result.handedness):
                name = handed[0].category_name
                seen.add(name)
                pts = [(p.x * W, p.y * H) for p in lms]
                pinch = math.dist(pts[4], pts[8]) / (math.dist(pts[0], pts[9]) or 1)
                raw = ((pts[4][0] + pts[8][0]) / 2, (pts[4][1] + pts[8][1]) / 2)
                s = hands.setdefault(name, {"pinching": False, "start": None, "pos": raw})
                s["pos"] = (s["pos"][0] * SMOOTHING + raw[0] * (1 - SMOOTHING),
                            s["pos"][1] * SMOOTHING + raw[1] * (1 - SMOOTHING))
                pos = (int(s["pos"][0]), int(s["pos"][1]))
                if not s["pinching"] and pinch < PINCH_ON:
                    s["pinching"] = True
                    s["start"] = pos if pos[1] >= ZONE_TOP else None
                elif s["pinching"] and pinch > PINCH_OFF:
                    s["pinching"] = False
                    if s["start"]:
                        garden.release(s["start"], pos, now)
                    s["start"] = None
                if s["start"]:
                    draw_guide(canvas, s["start"], pos)
                for i in (4, 8, 12, 16, 20):
                    cv2.circle(canvas, (int(pts[i][0]), int(pts[i][1])), 3,
                               tuple(v * 0.5 for v in HAND_COLOR), -1)
                cv2.circle(canvas, pos, 10, HAND_COLOR, -1 if s["pinching"] else 1)
        for name in list(hands):
            if name not in seen:
                del hands[name]
        if mouse["start"]:
            draw_guide(canvas, mouse["start"], mouse["pos"])

        # --- final image in the chosen style ---
        if STYLES[style] == "glow":
            out = render(canvas)
        elif STYLES[style] == "ascii":
            out = ascii_filter(tone(canvas), cell=CELL_SIZES[cell])
        else:
            out = ascii_filter(tone(canvas), render(canvas), glow=0.35, cell=CELL_SIZES[cell])

        fps = 1 / max(now - last, 1e-6)
        last = now
        cv2.putText(out, f"pinch in the grass and drag up, or click the grass | in the pond: water lily | "
                         f"a - style: {STYLES[style]} | s - chars: {CELL_SIZES[cell][0]}x{CELL_SIZES[cell][1]} | k - camera | c - clear | q - quit"
                         f" | {fps:.0f} fps", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (140, 140, 140), 1, cv2.LINE_AA)
        cv2.imshow("glow garden", out)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            garden = Garden()
        if key == ord("a"):
            style = (style + 1) % len(STYLES)
        if key == ord("s"):
            cell = (cell + 1) % len(CELL_SIZES)
        if key == ord("k"):
            show_camera = not show_camera

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
