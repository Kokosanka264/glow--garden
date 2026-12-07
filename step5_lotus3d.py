"""STEP 5: a 3D lotus + three shades of pink.

Every petal is a surface in 3D space (x to the right, y up, z towards the viewer).
Petals stand in rings around the center, curved into a bowl. We rotate the whole flower
(yaw), look at it slightly from above (pitch) and PROJECT it onto the screen with perspective.
Because petals are transparent and add up, we don't need to work out which one hides which.
"""
import time

import cv2
import numpy as np

from step1_petal import add_patch, render, scale
from step2_lotus import GOLD
from step3_garden import Lotus

# Three shades of pink (BGR, 0..1) - every flower picks one at random
SHADES = [
    (0.75, 0.50, 1.00),   # original pink
    (0.62, 0.28, 0.92),   # darker raspberry
    (0.86, 0.70, 1.00),   # light, powdery
]

# Petal rings: (petal count, opening in degrees from vertical, tip curl,
#               length, width, bowl curvature, rotation offset)
RINGS = [
    (8, 72, 16, 1.00, 0.66, 0.40, 0.0),   # outer - the most open
    (7, 44, 14, 1.00, 0.62, 0.50, 0.5),   # middle
    (5, 18, 8, 0.85, 0.58, 0.60, 0.25),   # inner - almost upright, hugging the center
]
PITCH = np.radians(28)        # we look at the flower slightly from above
VEINS = (-0.55, -0.25, 0.0, 0.25, 0.55)


class View:
    """Turns 3D flower points into screen points (rotation, perspective, stem tilt)."""

    def __init__(self, base, yaw_deg, tilt_deg, focal=900):
        self.base = np.array(base, float)
        self.yaw = np.radians(yaw_deg)
        self.tilt = np.radians(tilt_deg)
        self.focal = focal

    def __call__(self, P):
        X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
        # 1) rotation around the vertical axis (the flower "turns around")
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        X, Z = X * cy + Z * sy, -X * sy + Z * cy
        # 2) tilt the view - we look from above
        cp, sp = np.cos(PITCH), np.sin(PITCH)
        Y, Z = Y * cp - Z * sp, Y * sp + Z * cp
        # 3) perspective: closer (z > 0) = bigger
        f = self.focal / (self.focal - Z)
        x, y = X * f, -Y * f                      # on screen y grows downwards
        # 4) tilt the whole flower together with the stem tip
        ct, st = np.cos(self.tilt), np.sin(self.tilt)
        x, y = x * ct - y * st, x * st + y * ct
        return np.stack([x + self.base[0], y + self.base[1]], axis=-1), Z


N_PTS = 20                                        # points along a petal
T = np.linspace(0, 1, N_PTS)
# petal shape (computed once): narrow base, widest past the middle, sharp tip
SHAPE = np.sin(np.pi * T ** 1.3) ** 0.8 * (1 - T ** 8) ** 0.5
KS = np.array((-1, 1) + VEINS, float)[:, None, None]   # 2 edges + veins in one array


def petal_surface(L, ring, phi, open_):
    """3D petal points: array (len(KS), N_PTS, 3) - one line for each k (-1..1 across)."""
    _, theta, curl, length, width, cup, _ = ring
    length *= L * (0.7 + 0.3 * open_)
    width *= L * (0.55 + 0.45 * open_)

    # petal center line: the angle from vertical grows towards the tip (the tip curls outwards)
    th = np.radians(4 + (theta - 4) * open_ + curl * open_ * T)
    sp, cp = np.sin(phi), np.cos(phi)
    st, ct = np.sin(th), np.cos(th)
    d = np.stack([st * cp, ct, st * sp], axis=-1)
    r0 = 0.13 * L * open_                         # petal bases sit on a small circle
    center = np.array([r0 * cp, 0, r0 * sp]) + np.cumsum(d, axis=0) * (length / N_PTS)

    side = np.array([-sp, 0, cp])                 # across the petal
    inward = np.stack([-ct * cp, st, -ct * sp], axis=-1)   # towards the flower center (= -d × side)
    half = (width / 2 * SHAPE)[:, None]
    return center + KS * half * side + cup * half * KS ** 2 * inward


def draw_petal3d(canvas, view, L, ring, phi, open_, color, alpha, now, seed):
    pts, z = view(petal_surface(L, ring, phi, open_))
    left, right, vein_pts = pts[0], pts[1], pts[2:]

    # petals at the back are darker, at the front brighter - this strengthens depth
    depth = np.clip(z[:, -1].mean() / L, -1, 1)
    alpha *= 0.6 + 0.4 * (depth + 1) / 2

    outline = np.vstack([left, right[::-1]])
    x0, y0 = np.floor(outline.min(axis=0)).astype(int) - 4
    x1, y1 = np.ceil(outline.max(axis=0)).astype(int) + 5
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    off = np.array([x0, y0])
    poly = (outline - off).round().astype(np.int32)

    cv2.fillPoly(layer, [poly], scale(color, 0.07), cv2.LINE_AA)
    for v, k in zip(vein_pts, VEINS):
        cv2.polylines(layer, [(v - off).round().astype(np.int32)], False,
                      scale(color, 0.22 if k == 0 else 0.12), 1, cv2.LINE_AA)
    cv2.polylines(layer, [poly], True, scale(color, 0.95), 1, cv2.LINE_AA)
    cv2.polylines(layer, [poly], True, scale((1, 1, 1), 0.45), 1, cv2.LINE_AA)

    # sparkles on the edge: each one briefly flashes every now and then
    rng = np.random.default_rng(seed)
    for i in rng.integers(0, len(poly), 4):
        glint = max(0.0, np.sin(now * 2.5 + rng.uniform(0, 6.3))) ** 6
        if glint > 0.05:
            cv2.circle(layer, tuple(poly[i]), 1, scale((1, 1, 1), glint), -1, cv2.LINE_AA)

    add_patch(canvas, layer, x0, y0, alpha)


def draw_stamens3d(canvas, view, L, open_, seed, alpha):
    rng = np.random.default_rng(seed)
    n = 44
    a = rng.uniform(0, 2 * np.pi, n)
    r = rng.uniform(0.05, 0.2, n) * L
    h = rng.uniform(0.18, 0.32, n) * L * open_
    bottom = np.stack([r * 0.5 * np.cos(a), np.zeros(n), r * 0.5 * np.sin(a)], axis=-1)
    top = np.stack([r * 1.3 * np.cos(a), h, r * 1.3 * np.sin(a)], axis=-1)
    b2, _ = view(bottom)
    t2, _ = view(top)
    ring = np.linspace(0, 2 * np.pi, 24)
    pod = np.stack([0.13 * L * np.cos(ring), np.full(24, 0.22 * L * open_),
                    0.13 * L * np.sin(ring)], axis=-1)
    pod2, _ = view(pod)

    allp = np.vstack([b2, t2, pod2])
    x0, y0 = np.floor(allp.min(axis=0)).astype(int) - 4
    x1, y1 = np.ceil(allp.max(axis=0)).astype(int) + 5
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    off = np.array([x0, y0])
    for p, q in zip((b2 - off).astype(int), (t2 - off).astype(int)):
        cv2.line(layer, tuple(p), tuple(q), scale(GOLD, 0.9), 1, cv2.LINE_AA)
        cv2.circle(layer, tuple(q), 2, scale(GOLD, 1.0), -1, cv2.LINE_AA)
    pod_poly = (pod2 - off).round().astype(np.int32)
    cv2.fillPoly(layer, [pod_poly], scale(GOLD, 0.45), cv2.LINE_AA)
    cv2.polylines(layer, [pod_poly], True, scale(GOLD, 0.9), 1, cv2.LINE_AA)
    add_patch(canvas, layer, x0, y0, alpha)


def draw_lotus3d(canvas, base, tilt, size, open_, now, color, yaw, seed, alpha=1.0):
    """The whole 3D flower. open_: 0 = bud, 1 = in full bloom (may briefly overshoot > 1)."""
    L = 260 * size
    # The flower is drawn on its OWN small canvas (R = half of its side)...
    R = int(1.4 * L) + 8
    flower = np.zeros((2 * R, 2 * R, 3), np.float32)
    view = View((R, R), yaw, tilt)
    for ri, ring in enumerate(RINGS):
        count, offset = ring[0], ring[6]
        for j in range(count):
            phi = 2 * np.pi * (j + offset) / count
            # every petal gently "breathes" in its own rhythm
            o = open_ * (1 + 0.03 * np.sin(now * 1.6 + j * 1.3 + ri))
            draw_petal3d(flower, view, L, ring, phi, o, color,
                         alpha * (0.35 + 0.65 * min(open_, 1)), now, seed + ri * 50 + j)

    # ...so that we can darken its center with a soft mask: the bases of all petals meet
    # there, and without this there would be a blown-out white spot hiding the stamens
    yy, xx = np.mgrid[-R:R, -R:R].astype(np.float32)
    dist2 = (xx ** 2 + (yy + 0.12 * L) ** 2) / (0.3 * L) ** 2
    flower *= (1 - 0.6 * min(open_, 1) * np.exp(-dist2))[..., None]

    if open_ > 0.2:
        draw_stamens3d(flower, view, L, min(open_, 1), seed, alpha * min(open_, 1))

    # add the finished flower to the main canvas (cropping it if it sticks out of the screen)
    x0, y0 = int(base[0]) - R, int(base[1]) - R
    h, w = canvas.shape[:2]
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + 2 * R, w), min(y0 + 2 * R, h)
    if cx1 > cx0 and cy1 > cy0:
        canvas[cy0:cy1, cx0:cx1] += flower[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]


class Lotus3D(Lotus):
    """The same growing, swaying lotus as in step 3 - but with a 3D flower head."""

    def __init__(self, x, top_y, now, rng):
        super().__init__(x, top_y, now, rng)
        self.color = SHADES[rng.integers(len(SHADES))]
        self.yaw = rng.uniform(0, 360)

    def draw_head(self, canvas, base, tilt, size, open_, now):
        yaw = self.yaw + 10 * np.sin(now * 0.35 + self.phase)   # slow turning
        draw_lotus3d(canvas, base, tilt, size, open_, now, self.color, yaw, self.seed)


if __name__ == "__main__":
    # Preview: three flowers (three shades) slowly turning. q - quit.
    W, H = 1100, 520
    start = time.monotonic()
    while True:
        now = time.monotonic() - start
        canvas = np.zeros((H, W, 3), np.float32)
        open_ = min(1.0, now / 3)                 # they bloom over 3 seconds
        for i, color in enumerate(SHADES):
            draw_lotus3d(canvas, (200 + i * 350, 340), 0, 0.75, open_, now,
                         color, yaw=now * 20 + i * 40, seed=i * 1000)
        cv2.imshow("step 5 - 3D lotus", render(canvas))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
