"""STEP 7: lily of the valley - 3D bells hanging from an arching stem.

New ideas in this step:
- a surface of revolution: the bell is a profile r(t) spun around its axis,
  with 6 pointed lobes at the rim that flare outwards,
- the stem is built from its ANGLE along the length (straight at the bottom,
  bending more and more at the top) - integrating the angle gives a natural arch,
- the stem bends further while the bells grow, as if they were getting heavy,
- bells open one after another, from the lowest to the tip; the last ones stay buds,
- each bell swings on its own little stalk like a pendulum, with dew drops on the rim.

Run on its own to see a few plants growing (mouse click = a new one).
"""
import cv2
import numpy as np

from step1_petal import add_patch, scale
from step3_garden import FLOWER_SIZE, STEM, ease_out_back, ease_out_cubic, progress
from step6_flowers import Sprite, View, draw_strokes, render_leaf

# (bell fill, rim/edge) in BGR - pink like the photo, white-pink, and violet like the drawing
VALLEY_SHADES = [
    ((0.80, 0.52, 1.00), (0.95, 0.82, 1.00)),   # pink
    ((0.92, 0.76, 1.00), (1.00, 0.96, 1.00)),   # white-pink
    ((1.00, 0.40, 0.70), (1.00, 0.72, 0.90)),   # violet
]
CENTER = (0.45, 0.95, 0.75)        # green-gold inside of the bell
DEW = (1.0, 1.0, 1.0)

LOBES = 6
PER_LOBE = 4
N_T = 11
TS = np.linspace(0, 1, N_T)[:, None]                             # top -> rim
PHIS = np.linspace(0, 2 * np.pi, LOBES * PER_LOBE + 1)[None, :]  # around the bell
# bell profile (radius / bell length) for an open bell and for a closed bud
PROFILE_T = [0, 0.04, 0.12, 0.25, 0.45, 0.65, 0.82, 1.0]
PROFILE_OPEN = [0, 0.20, 0.36, 0.47, 0.52, 0.49, 0.43, 0.44]
PROFILE_BUD = [0, 0.20, 0.34, 0.42, 0.43, 0.38, 0.28, 0.12]


def bell_surface(B, open_, spin):
    """3D points of a hanging bell: (N_T, len(PHIS), 3). Hangs DOWN from (0, 0, 0)."""
    o = np.clip(open_, 0, 1.2)
    r_open = np.interp(TS, PROFILE_T, PROFILE_OPEN)
    r_bud = np.interp(TS, PROFILE_T, PROFILE_BUD)
    r = B * (r_bud + (r_open - r_bud) * min(o, 1.0))
    lobe = (0.5 + 0.5 * np.cos(LOBES * (PHIS - spin))) ** 3      # 1 at a lobe tip, 0 between
    w = np.clip((TS - 0.84) / 0.16, 0, 1) ** 2                    # only near the rim
    r = r + B * o * w * 0.16 * lobe                               # pointed tips flare out
    y = -B * TS * 0.95 + B * o * w * (0.07 * lobe + 0.08 * (1 - lobe))  # notches between
    return np.stack([r * np.cos(PHIS), y + 0 * PHIS, r * np.sin(PHIS)], axis=-1)


def draw_bell(canvas, base, B, open_, swing, nod, spin, style, now, seed, alpha=1.0):
    """One glass bell hanging from the point `base` (screen)."""
    fill, edge = style
    view = View(base, 0, swing, nod)
    pts, z = view(bell_surface(B, open_, spin))

    x0, y0 = np.floor(pts.reshape(-1, 2).min(axis=0)).astype(int) - 5
    x1, y1 = np.ceil(pts.reshape(-1, 2).max(axis=0)).astype(int) + 6
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    p = (pts - [x0, y0]).round().astype(np.int32)
    fade = 0.45 + 0.55 * min(open_, 1)                # a bud is a smaller, dimmer blob

    # each lobe is one "fused petal": a strip of the surface from the top to the rim
    for k in range(LOBES):
        j0, j1 = k * PER_LOBE, (k + 1) * PER_LOBE
        poly = np.vstack([p[:, j0], p[-1, j0:j1 + 1], p[::-1, j1]])
        depth = np.clip(z[:, j0:j1 + 1].mean() / max(B, 1), -1, 1)
        kd = 0.55 + 0.45 * (depth + 1) / 2            # front brighter, back darker
        cv2.fillPoly(layer, [poly], scale(fill, 0.17 * kd * fade), cv2.LINE_AA)
        cv2.polylines(layer, [np.ascontiguousarray(p[:, j0 + PER_LOBE // 2])], False, scale(fill, 0.16 * kd), 1,
                      cv2.LINE_AA)                     # a faint vein down the middle

    hull = cv2.convexHull(np.ascontiguousarray(p[: N_T - 2].reshape(-1, 2)))
    cv2.polylines(layer, [hull], True, scale(edge, 0.45 * fade), 1, cv2.LINE_AA)
    rim = np.ascontiguousarray(p[-1])
    cv2.polylines(layer, [rim], True, scale(edge, 0.95), 1, cv2.LINE_AA)       # rim
    cv2.polylines(layer, [rim], True, scale((1, 1, 1), 0.15), 1, cv2.LINE_AA)

    if open_ > 0.4:                                    # green-gold stamens inside the mouth
        a = np.linspace(0, 2 * np.pi, 6, endpoint=False) + spin
        inside = np.stack([0.12 * B * np.cos(a), np.full(6, -0.8 * B),
                           0.12 * B * np.sin(a)], -1)
        for q in view(inside)[0]:
            cv2.circle(layer, tuple((q - [x0, y0]).round().astype(int)), 1,
                       scale(CENTER, 0.9 * min(open_, 1)), -1, cv2.LINE_AA)

    rng = np.random.default_rng(seed)                  # dew drops on the lobe tips
    for k in rng.choice(LOBES, 2, replace=False):
        q = tuple(p[-1, k * PER_LOBE])
        glint = 0.35 + 0.65 * max(0.0, np.sin(now * 1.8 + rng.uniform(0, 6.3))) ** 4
        cv2.circle(layer, q, 2, scale(DEW, 0.35 * glint), -1, cv2.LINE_AA)
        cv2.circle(layer, q, 1, scale(DEW, glint), -1, cv2.LINE_AA)

    add_patch(canvas, layer, x0, y0, alpha)


def bezier(p0, p1, p2, n=8):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


class LilyOfTheValley:
    """1-2 arching stems with 9-12 hanging bells each, plus 2-3 broad leaves at the base."""

    def __init__(self, x, base_y, top_y, now, rng, stems=None, shade=None):
        self.born = now
        self.x0, self.base_y = x, base_y
        self.main_h = max(base_y - top_y, 120)
        self.size = rng.uniform(*FLOWER_SIZE)
        self.style = VALLEY_SHADES[rng.integers(3) if shade is None else shade]

        n = stems or int(rng.choice([1, 1, 2]))
        first_dir = rng.choice([-1, 1])
        self.stems = []
        for i in range(n):
            bells = int(rng.integers(9, 13))
            self.stems.append(dict(
                dx=0 if i == 0 else rng.uniform(-10, 10),
                length=self.main_h * (1.12 if i == 0 else rng.uniform(0.85, 1.0)),
                dir=first_dir if i == 0 else -first_dir,
                lean=np.radians(rng.uniform(2, 8)),
                arch=np.radians(rng.uniform(75, 105)),
                delay=0.5 * i,
                phase=rng.uniform(0, 2 * np.pi),
                bells=[dict(s=s,
                            B=70 * self.size * rng.uniform(0.92, 1.05) * (1 - 0.2 * k / (bells - 1)),
                            open=1.0 if k < bells - 2 else rng.uniform(0.1, 0.35),   # tip = buds
                            stalk=rng.uniform(0.7, 1.0),
                            side=(-1) ** k * rng.uniform(0.3, 0.7),
                            nod=rng.uniform(-42, -25),
                            spin=rng.uniform(0, 2 * np.pi),
                            phase=rng.uniform(0, 2 * np.pi),
                            seed=int(rng.integers(1_000_000)))
                       for k, s in enumerate(np.linspace(0.55, 0.98, bells))]))

        # broad leaves standing up from the base, slightly wrapped around the stems
        L = min(self.main_h * rng.uniform(0.7, 0.9), 220)
        self.leaves = []
        for j, phi in enumerate([np.pi + rng.uniform(-0.5, 0.2), rng.uniform(-0.2, 0.5),
                                 rng.uniform(1.2, 1.9)][: int(rng.integers(2, 4))]):
            self.leaves.append(dict(
                phi=phi, L=L * (1 if j < 2 else 0.8),
                ring=(1, rng.uniform(6, 14), rng.uniform(10, 22), 1.0,
                      rng.uniform(0.40, 0.48), 0.6, 0),
                start=0.2 * j, seed=int(rng.integers(1_000_000)), sprite=Sprite(4)))

    def stem_path(self, st, now, g, g_arch, n=40):
        """Stem points from the base to the current tip + the angle and position along it."""
        ss = np.linspace(0, 1, n) * g                  # fraction of the full length
        u = np.clip((ss - 0.45) / 0.55, 0, 1)        # straight at the bottom, hooked at the top
        sway = np.radians(3 + 12 * (1 - g)) * np.sin(now * 1.7 + st["phase"] - ss * 3) * ss
        theta = st["dir"] * (st["lean"] + st["arch"] * g_arch * u ** 1.6) + sway
        step = st["length"] * g / (n - 1)
        d = np.stack([np.sin(theta), -np.cos(theta)], -1) * step
        pts = np.vstack([[0, 0], np.cumsum(d[:-1], axis=0)]) + \
            [self.x0 + st["dx"], self.base_y]
        return pts, theta, ss

    def draw(self, canvas, now):
        age = now - self.born

        for lf in self.leaves:
            o = ease_out_back(progress(age, 0.3 + lf["start"], 1.8))
            if o <= 0:
                continue
            phi = lf["phi"] + 0.05 * np.sin(now * 1.1 + lf["seed"])
            lf["sprite"].draw(
                canvas, (self.x0, self.base_y),
                lambda: render_leaf(lf["L"], lf["ring"], phi, o, 0, now, lf["seed"]),
                fresh=age < lf["start"] + 2.5)

        for st in self.stems:
            t = age - st["delay"]
            g = ease_out_cubic(progress(t, 0, 2.4))
            if g <= 0.01:
                continue
            g_arch = ease_out_cubic(progress(t, 0.8, 3.0))   # bends under the bells' weight
            pts, theta, ss = self.stem_path(st, now, g, g_arch)
            draw_strokes(canvas, [(pts, STEM, 0.5, 2), (pts, (1, 1, 1), 0.3, 1)])

            for k, b in enumerate(st["bells"]):
                if b["s"] > g:
                    continue
                bud = ease_out_back(progress(t, 1.2 + 0.12 * k, 0.8))
                if bud <= 0:
                    continue
                op = ease_out_back(progress(t, 1.9 + 0.12 * k, 1.6)) * b["open"]
                th = np.interp(b["s"], ss, theta)
                p0 = np.array([np.interp(b["s"], ss, pts[:, 0]),
                               np.interp(b["s"], ss, pts[:, 1])])
                tangent = np.array([np.sin(th), -np.cos(th)])
                under = st["dir"] * np.array([np.cos(th), np.sin(th)])   # side facing down
                B = b["B"] * (0.3 + 0.7 * bud)
                stalk = b["stalk"] * B * min(bud, 1)
                swing = (6 + 10 * (1 - g_arch)) * np.sin(now * 2.1 + b["phase"])
                p1 = p0 + under * stalk * 0.7 + tangent * stalk * b["side"]
                p2 = p1 + [np.sin(np.radians(swing)) * stalk * 0.3, stalk * 0.55]
                draw_strokes(canvas, [(bezier(p0, p1, p2), STEM, 0.45, 1)])
                draw_bell(canvas, p2, B, op, swing, b["nod"], b["spin"] + 0.2 * np.sin(now),
                          self.style, now, b["seed"])


if __name__ == "__main__":
    import time

    from step1_petal import render
    from step3_garden import H, W

    rng = np.random.default_rng()
    plants = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            plants.append(LilyOfTheValley(x, H - 20, max(y, 140), time.monotonic(), rng))

    for i, x in enumerate((320, 640, 960)):
        plants.append(LilyOfTheValley(x, H - 20, 260, time.monotonic(), rng))
    cv2.namedWindow("step 7 - lily of the valley")
    cv2.setMouseCallback("step 7 - lily of the valley", on_mouse)
    while True:
        canvas = np.zeros((H, W, 3), np.float32)
        now = time.monotonic()
        for p in plants:
            p.draw(canvas, now)
        cv2.imshow("step 7 - lily of the valley", render(canvas))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            plants.clear()
    cv2.destroyAllWindows()
