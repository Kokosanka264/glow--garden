"""STEP 2: a whole lotus flower - stem, layers of petals, golden stamens."""
import cv2
import numpy as np

from step1_petal import H, PINK, W, draw_petal, render, scale

GOLD = (0.35, 0.8, 1.0)    # BGR
STEM = (0.55, 0.95, 0.7)   # light, yellowish green (BGR)

# Petal layers: (angles, length, width, bend).
# Outer petals lie more to the sides, inner ones stand more upright.
PETAL_LAYERS = [
    ((-78, -52, 52, 78), 250, 115, 0.18),   # outer
    ((-35, -14, 14, 35), 270, 125, 0.10),   # middle
    ((-6, 6), 230, 105, 0.04),              # inner
]


def add_layer(canvas, layer):
    """Adds a drawn layer to the canvas (additive blending)."""
    canvas += layer.astype(np.float32) / 255


def draw_stem(canvas, top, bottom_x, sway=60):
    """Curved stem from the bottom of the screen to the flower base (Bézier curve)."""
    layer = np.zeros(canvas.shape, np.uint8)
    p0 = np.array([bottom_x, H], float)          # start: bottom of the screen
    p2 = np.array(top, float)                    # end: flower base
    p1 = (p0 + p2) / 2 + [sway, 0]               # the control point pulls the curve sideways
    t = np.linspace(0, 1, 50)[:, None]
    points = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
    points = points.round().astype(np.int32)
    cv2.polylines(layer, [points], False, scale(STEM, 0.5), 4, cv2.LINE_AA)
    cv2.polylines(layer, [points], False, scale((1, 1, 1), 0.4), 1, cv2.LINE_AA)
    add_layer(canvas, layer)


def draw_stamens(canvas, base, count=40, seed=1):
    """Golden stamens: thin lines with a dot at the end + a seed pod in the middle."""
    rng = np.random.default_rng(seed)            # fixed seed = always the same layout
    layer = np.zeros(canvas.shape, np.uint8)
    cx, cy = base[0], base[1] - 55               # flower center, a bit above the base
    for _ in range(count):
        a = np.radians(rng.uniform(-70, 70))     # stamen angle
        r = rng.uniform(35, 75)                  # stamen length
        tip = (int(cx + r * np.sin(a)), int(cy - r * np.cos(a)))
        cv2.line(layer, (cx, cy), tip, scale(GOLD, 0.8), 1, cv2.LINE_AA)
        cv2.circle(layer, tip, 2, scale(GOLD, 1.0), -1, cv2.LINE_AA)
    # seed pod (yellow "cup" in the middle)
    cv2.ellipse(layer, (cx, cy - 8), (26, 12), 0, 0, 360, scale(GOLD, 0.35), -1, cv2.LINE_AA)
    cv2.ellipse(layer, (cx, cy - 8), (26, 12), 0, 0, 360, scale(GOLD, 0.9), 1, cv2.LINE_AA)
    add_layer(canvas, layer)


def draw_lotus(canvas, base, size=1.0):
    """The whole flower. base = flower base, size = scale (1.0 = normal)."""
    for angles, length, width, bend in PETAL_LAYERS:
        for angle in angles:
            # petals on the left bend the opposite way to those on the right,
            # so that all tips curl upwards (a bowl shape)
            b = -np.sign(angle) * bend
            # each petal starts a little away from the center (towards its own side),
            # otherwise all the bases would pile up into one blown-out white spot
            a = np.radians(angle)
            petal_base = (base[0] + 22 * size * np.sin(a), base[1] - 10 * size * np.cos(a))
            draw_petal(canvas, petal_base, angle, length * size, width * size, PINK, b)
    draw_stamens(canvas, base)


if __name__ == "__main__":
    canvas = np.zeros((H, W, 3), np.float32)
    flower_base = (400, 470)
    draw_stem(canvas, top=flower_base, bottom_x=360)
    draw_lotus(canvas, flower_base)

    cv2.imshow("step 2 - lotus", render(canvas))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
