"""STEP 3: a living lotus - it grows, sways and blooms; leaves, smoky wisps, glowing grass.

No camera yet: CLICK with the mouse to plant a flower (later a finger gesture replaces this).
Keys: c - clear, q - quit.
"""
import time

import cv2
import numpy as np

from step1_petal import PINK, add_patch, draw_petal, render, scale, to_screen
from step2_lotus import GOLD, PETAL_LAYERS, STEM

W, H = 1280, 720
GRASS_H = 110                 # height of the grass strip at the bottom
LEAF = (0.6, 0.9, 0.55)       # transparent leaf green (BGR)
WISP = (0.55, 0.65, 0.95)     # peach-colored smoke (BGR)
FLOWER_SIZE = (0.26, 0.38)    # smallest and largest flower size (picked at random)


# ---------- animation: easing curves ----------

def progress(age, start, duration):
    """0 before `start`, then grows linearly to 1 over `duration` seconds."""
    return float(np.clip((age - start) / duration, 0, 1))


def ease_out_cubic(x):
    """Fast start, gentle slow-down - like something that grows and settles."""
    return 1 - (1 - x) ** 3


def ease_out_back(x, overshoot=1.7):
    """Like above, but slightly OVERSHOOTS the target and comes back - springy, lively motion."""
    return 1 + (overshoot + 1) * (x - 1) ** 3 + overshoot * (x - 1) ** 2


def patch_box(points, pad):
    """Box around the points (with a margin) -> (x0, y0, width, height)."""
    x0, y0 = np.floor(points.min(axis=0)).astype(int) - pad
    x1, y1 = np.ceil(points.max(axis=0)).astype(int) + pad
    return x0, y0, x1 - x0, y1 - y0


# ---------- flower ----------

class Lotus:
    def __init__(self, x, top_y, now, rng):
        self.born = now
        self.x0 = x                                   # where the stem comes out of the ground
        self.height = H - top_y                       # full stem height
        self.size = rng.uniform(*FLOWER_SIZE)
        self.curve = rng.uniform(-50, 50)             # fixed stem curve
        self.phase = rng.uniform(0, 2 * np.pi)        # so flowers don't sway in sync
        self.color = np.clip(np.array(PINK) + rng.normal(0, 0.06, 3), 0, 1)
        self.seed = int(rng.integers(1_000_000))
        side = rng.choice([-1, 1])
        # leaves: (height on the stem 0..1, side, length)
        self.leaves = [(rng.uniform(0.12, 0.2), side, rng.uniform(190, 240)),
                       (rng.uniform(0.25, 0.35), -side, rng.uniform(150, 200))]
        rw = np.random.default_rng(self.seed)
        self.wisps = [(rw.uniform(0, 2 * np.pi), rw.uniform(0.8, 1.3)) for _ in range(6)]

    def stem(self, age, now):
        """Stem points right now. The stem grows and "searches for light" - it sways."""
        grow = ease_out_cubic(progress(age, 0, 2.4))
        length = self.height * grow
        s = np.linspace(0, 1, 40)                     # 0 = ground, 1 = tip

        # sway: a wave running up the stem; strong while growing, then only a light breeze
        wobble = 6 + 28 * (1 - grow)
        wave = np.sin(now * 2.2 + self.phase - s * 3.0) * wobble * s ** 1.5
        x = self.x0 + self.curve * np.sin(np.pi * s) * grow + wave
        y = H - s * length
        return np.stack([x, y], axis=-1), grow, length

    def draw(self, canvas, now):
        age = now - self.born
        points, grow, length = self.stem(age, now)
        if length < 2:
            return

        # --- stem ---
        x0, y0, w, h = patch_box(points, 6)
        layer = np.zeros((h, w, 3), np.uint8)
        local = (points - [x0, y0]).round().astype(np.int32)
        cv2.polylines(layer, [local], False, scale(STEM, 0.5), 3, cv2.LINE_AA)
        cv2.polylines(layer, [local], False, scale((1, 1, 1), 0.35), 1, cv2.LINE_AA)
        add_patch(canvas, layer, x0, y0)

        # stem direction at a given point -> angle in degrees (0 = straight up)
        def angle_at(i):
            d = points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]
            return np.degrees(np.arctan2(d[0], -d[1]))

        # --- leaves: they appear once the stem has grown to their height ---
        for k, (at, side, leaf_len) in enumerate(self.leaves):
            h_abs = at * self.height
            if length < h_abs:
                continue
            i = int(h_abs / length * (len(points) - 1))
            g = ease_out_back(progress(age, 0.5 + at * 2, 1.4))
            flutter = 3 * np.sin(now * 1.7 + self.phase + k)
            angle = angle_at(i) + side * (62 + flutter)
            draw_petal(canvas, points[i], angle, leaf_len * self.size * 1.2 * g,
                       leaf_len * self.size * 0.7 * g, LEAF, bend=side * 0.18, alpha=0.75)

        # --- flower on the tip: bud first, then it blooms ---
        bud = ease_out_back(progress(age, 1.8, 0.9))
        bloom_open = ease_out_back(progress(age, 2.6, 2.0), overshoot=1.2)
        if bud > 0:
            self.draw_head(canvas, points[-1], angle_at(len(points) - 1),
                           self.size * bud, bloom_open, now)
        # --- smoky wisps slowly appear after blooming ---
        smoke = progress(age, 3.5, 3.0)
        if smoke > 0:
            self.draw_wisps(canvas, points[-1], now, smoke)

    def draw_head(self, canvas, base, tilt, size, open_, now):
        for angles, length, width, bend in PETAL_LAYERS:
            for angle in angles:
                # petals start folded into a bud (angle * 0.12) and open up
                flutter = 1.5 * np.sin(now * 1.9 + angle * 0.1 + self.phase)
                a = angle * (0.12 + 0.88 * open_) + tilt + flutter
                spread = 22 * size * open_
                ar = np.radians(a)
                petal_base = (base[0] + spread * np.sin(ar), base[1] - spread * 0.45 * np.cos(ar))
                petal_len = length * size * (0.65 + 0.35 * open_)
                b = -np.sign(angle) * bend * open_
                # folded petals overlap 10 times -> we dim them so the bud stays pink
                draw_petal(canvas, petal_base, a, petal_len,
                           width * size * (0.55 + 0.45 * open_), self.color, b,
                           alpha=0.3 + 0.7 * min(open_, 1))
                # twinkling sparkle on the petal tip
                if open_ > 0.3:
                    tip = to_screen(petal_base, a, petal_len, b * petal_len)
                    twinkle = 0.5 + 0.5 * np.sin(now * 4 + angle)
                    cv2.circle(canvas, (int(tip[0]), int(tip[1])), 1,
                               (twinkle,) * 3, -1)
        if open_ > 0.2:
            self.draw_stamens(canvas, base, tilt, size, min(open_, 1))

    def draw_stamens(self, canvas, base, tilt, size, alpha):
        rng = np.random.default_rng(self.seed)        # same stamen layout every frame
        r_box = int(110 * size) + 6
        layer = np.zeros((2 * r_box, 2 * r_box, 3), np.uint8)
        up = np.radians(tilt)
        c = np.array([r_box + 70 * size * np.sin(up), r_box - 70 * size * np.cos(up)])
        for _ in range(40):
            a = up + np.radians(rng.uniform(-70, 70))
            r = rng.uniform(40, 85) * size
            tip = (c + r * np.array([np.sin(a), -np.cos(a)])).astype(int)
            cv2.line(layer, tuple(c.astype(int)), tuple(tip), scale(GOLD, 0.8), 1, cv2.LINE_AA)
            cv2.circle(layer, tuple(tip), 2, scale(GOLD, 1.0), -1, cv2.LINE_AA)
        add_patch(canvas, layer, int(base[0]) - r_box, int(base[1]) - r_box, alpha)

    def draw_wisps(self, canvas, base, now, alpha):
        """Thin, drifting wisps of "smoke" around the flower."""
        R = 230 * self.size
        center = np.array([base[0], base[1] - 90 * self.size])
        box = int(R * 1.8)
        layer = np.zeros((2 * box, 2 * box, 3), np.uint8)
        k = np.linspace(0, 1, 30)
        for i, (start, speed) in enumerate(self.wisps):
            ang = start + k * 1.4 + 0.35 * np.sin(now * 0.4 * speed + k * 4 + i)
            r = R * (0.75 + 0.45 * k + 0.08 * np.sin(now * 0.7 + k * 6 + i))
            pts = np.stack([box + r * np.cos(ang), box + r * np.sin(ang) * 0.8], axis=-1)
            cv2.polylines(layer, [pts.round().astype(np.int32)], False,
                          scale(WISP, 0.22), 1, cv2.LINE_AA)
        add_patch(canvas, layer, int(center[0]) - box, int(center[1]) - box, alpha)


# ---------- grass ----------

class Grass:
    def __init__(self, rng, count=260):
        self.x = rng.uniform(0, W, count)
        self.h = rng.uniform(25, GRASS_H, count)
        self.lean = rng.uniform(-0.35, 0.35, count)
        self.phase = rng.uniform(0, 2 * np.pi, count)
        mix = rng.uniform(0, 1, (count, 1))           # every blade has a slightly different hue
        self.colors = (1 - mix) * np.array([0.6, 0.9, 0.35]) + mix * np.array([0.45, 0.95, 0.7])
        self.bright = rng.uniform(0.18, 0.5, count)
        # fireflies
        self.fx = rng.uniform(0, W, 30)
        self.fspeed = rng.uniform(0.03, 0.08, 30)
        self.foff = rng.uniform(0, 1, 30)

    def draw(self, canvas, now):
        top = H - GRASS_H - 60
        layer = np.zeros((H - top, W, 3), np.uint8)
        s = np.linspace(0, 1, 6)[None, :]             # 6 points per blade
        # wind: a wave passing over the meadow (depends on x) + a small flutter per blade
        wind = 0.25 * np.sin(now * 1.2 - self.x * 0.01) + 0.06 * np.sin(now * 3 + self.phase)
        xs = self.x[:, None] + ((self.lean + wind) * self.h)[:, None] * s ** 2
        ys = (H - top) - self.h[:, None] * s
        for i in range(len(self.x)):
            pts = np.stack([xs[i], ys[i]], axis=-1).round().astype(np.int32)
            cv2.polylines(layer, [pts], False, scale(self.colors[i], self.bright[i]),
                          1, cv2.LINE_AA)
        # fireflies slowly float upwards and twinkle
        fy = (H - top) - ((now * self.fspeed + self.foff) % 1) * (GRASS_H + 60)
        fx = self.fx + 12 * np.sin(now * 0.8 + self.foff * 10)
        for x, y, off in zip(fx, fy, self.foff):
            v = max(0, np.sin(now * 3 + off * 20))
            cv2.circle(layer, (int(x), int(y)), 2, scale((0.6, 1.0, 0.9), v), -1, cv2.LINE_AA)
        add_patch(canvas, layer, 0, top)


# ---------- program ----------

if __name__ == "__main__":
    rng = np.random.default_rng()
    grass = Grass(rng)
    flowers = [Lotus(W // 2, 300, time.monotonic(), rng)]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            top = int(np.clip(y, 220, H - GRASS_H - 80))
            flowers.append(Lotus(x, top, time.monotonic(), rng))

    cv2.namedWindow("glow garden")
    cv2.setMouseCallback("glow garden", on_mouse)
    last = time.monotonic()
    while True:
        now = time.monotonic()
        canvas = np.zeros((H, W, 3), np.float32)
        grass.draw(canvas, now)
        for f in flowers:
            f.draw(canvas, now)
        frame = render(canvas)

        fps = 1 / max(now - last, 1e-6)
        last = now
        cv2.putText(frame, f"click - plant a flower   c - clear   q - quit   {fps:.0f} fps",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.imshow("glow garden", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            flowers.clear()
    cv2.destroyAllWindows()
