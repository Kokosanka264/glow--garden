"""STEP 6a: 3D flowers - lotus, lily, water lily; branching stems and 3D leaves.

New ideas in this step:
- one 3D petal "engine" for many species - a species is just a different set of numbers,
- Plant: a single stem that branches higher up into 1-3 flowers,
- 3D leaves wrapped around the stem that unfurl sideways,
- Sprite: a cached finished image, so the 3D isn't recomputed every frame.
"""
import cv2
import numpy as np

from step1_petal import add_patch, scale
from step3_garden import FLOWER_SIZE, STEM, WISP, ease_out_back, ease_out_cubic, progress
from step5_lotus3d import KS, N_PTS, RINGS as LOTUS_RINGS, T, \
    SHAPE, VEINS, draw_stamens3d

# ---------- colors and species ----------

# Lotus: three SATURATED shades of pink (BGR) - strong colors stay readable in ASCII too
LOTUS_SHADES = [
    (0.68, 0.32, 1.00),   # pink
    (0.50, 0.12, 0.88),   # dark raspberry
    (0.82, 0.58, 1.00),   # light, powdery
]

LEAF = (0.55, 0.85, 0.5)           # transparent green (BGR)
LEAF_EDGE = (0.45, 0.92, 0.85)     # golden-green edge
LEAF_STYLE = dict(fill=LEAF, fill_k=0.08, edge=LEAF_EDGE, vein=LEAF_EDGE)

# Lily: (petal/edge color, color of the stripe and center) - 3 clearly different versions
LILY_SHADES = [
    ((1.00, 0.95, 1.00), (0.72, 0.48, 1.00)),   # white with a pink stripe
    ((0.88, 0.62, 1.00), (0.50, 0.15, 0.92)),   # pink with a raspberry stripe
    ((0.72, 0.95, 1.00), (0.25, 0.58, 1.00)),   # cream-yellow with an orange stripe
]
ANTHER = (0.15, 0.42, 0.95)        # orange-brown lily anthers
PISTIL = (0.7, 0.95, 0.8)          # light green pistil

# Petal rings (as in step 5): (count, opening°, curl°, length, width,
#                             bowl curvature, rotation offset)
LILY_RINGS = [
    (3, 48, 80, 1.00, 0.40, 0.25, 0.0),    # 3 outer - strongly curled backwards
    (3, 44, 74, 0.95, 0.34, 0.30, 0.5),    # 3 inner, in between them
]
WATERLILY_RINGS = [
    (9, 80, 4, 1.00, 0.36, 0.30, 0.0),
    (8, 60, 4, 0.90, 0.34, 0.35, 0.5),
    (6, 36, 4, 0.75, 0.32, 0.40, 0.25),
]
PITCH = np.radians(28)


# ---------- 3D -> screen projection ----------

class View:
    """3D flower points -> screen points. nod = head tilt (e.g. a lily looking sideways)."""

    def __init__(self, base, yaw_deg, tilt_deg, nod_deg=0.0, focal=900):
        self.base = np.array(base, float)
        self.yaw, self.tilt, self.nod = np.radians([yaw_deg, tilt_deg, nod_deg])
        self.focal = focal

    def __call__(self, P):
        X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
        cn, sn = np.cos(self.nod), np.sin(self.nod)       # 0) head tilt
        Y, Z = Y * cn - Z * sn, Y * sn + Z * cn
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)       # 1) rotation around vertical
        X, Z = X * cy + Z * sy, -X * sy + Z * cy
        cp, sp = np.cos(PITCH), np.sin(PITCH)             # 2) we look slightly from above
        Y, Z = Y * cp - Z * sp, Y * sp + Z * cp
        f = self.focal / (self.focal - Z)                 # 3) perspective
        x, y = X * f, -Y * f
        ct, st = np.cos(self.tilt), np.sin(self.tilt)     # 4) tilt together with the stem
        x, y = x * ct - y * st, x * st + y * ct
        return np.stack([x + self.base[0], y + self.base[1]], axis=-1), Z


def petal_surface(L, ring, phi, open_, r0):
    """3D points of a petal (or leaf): (len(KS), N_PTS, 3)."""
    _, theta, curl, length, width, cup, _ = ring
    length *= L * (0.7 + 0.3 * open_)
    width *= L * (0.55 + 0.45 * open_)
    th = np.radians(4 + (theta - 4) * open_ + curl * open_ * T)
    sp, cp = np.sin(phi), np.cos(phi)
    st, ct = np.sin(th), np.cos(th)
    d = np.stack([st * cp, ct, st * sp], axis=-1)
    r = r0 * L * open_
    center = np.array([r * cp, 0, r * sp]) + np.cumsum(d, axis=0) * (length / N_PTS)
    side = np.array([-sp, 0, cp])
    inward = np.stack([-ct * cp, st, -ct * sp], axis=-1)
    half = (width / 2 * SHAPE)[:, None]
    return center + KS * half * side + cup * half * KS ** 2 * inward


def draw_petal3d(buf, view, L, ring, phi, open_, style, alpha, now, seed, r0):
    """One petal/leaf. style: fill, edge, vein (+ optional fill_k, stripe, spots, core)."""
    pts, z = view(petal_surface(L, ring, phi, open_, r0))
    left, right, veins = pts[0], pts[1], pts[2:]
    depth = np.clip(z[:, -1].mean() / max(L, 1), -1, 1)
    alpha *= 0.6 + 0.4 * (depth + 1) / 2            # darker at the back, brighter at the front

    outline = np.vstack([left, right[::-1]])
    x0, y0 = np.floor(outline.min(axis=0)).astype(int) - 4
    x1, y1 = np.ceil(outline.max(axis=0)).astype(int) + 5
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    off = np.array([x0, y0])
    poly = (outline - off).round().astype(np.int32)

    cv2.fillPoly(layer, [poly], scale(style["fill"], style.get("fill_k", 0.11)), cv2.LINE_AA)
    for v, k in zip(veins, VEINS):
        cv2.polylines(layer, [(v - off).round().astype(np.int32)], False,
                      scale(style["vein"], 0.22 if k == 0 else 0.12), 1, cv2.LINE_AA)
    if style.get("stripe"):                          # pink stripe through the middle (lily)
        mid = veins[len(VEINS) // 2][: int(N_PTS * 0.8)]
        cv2.polylines(layer, [(mid - off).round().astype(np.int32)], False,
                      scale(style["stripe"], 0.4), 3, cv2.LINE_AA)
    cv2.polylines(layer, [poly], True, scale(style["edge"], 0.95), 1, cv2.LINE_AA)
    # thin white "core" of the edge - faint, so it doesn't wash out the petal color
    cv2.polylines(layer, [poly], True, scale((1, 1, 1), style.get("core", 0.12)), 1,
                  cv2.LINE_AA)

    rng = np.random.default_rng(seed)
    for _ in range(style.get("spots", 0)):           # dots near the petal base (lily)
        p = veins[rng.integers(1, len(VEINS) - 1)][rng.integers(3, 9)] - off
        cv2.circle(layer, tuple(p.round().astype(int)), 1, scale(style["stripe"], 0.9), -1,
                   cv2.LINE_AA)
    for i in rng.integers(0, len(poly), 4):          # sparkles on the edge
        glint = max(0.0, np.sin(now * 2.5 + rng.uniform(0, 6.3))) ** 6
        if glint > 0.05:
            cv2.circle(layer, tuple(poly[i]), 1, scale((1, 1, 1), glint), -1, cv2.LINE_AA)

    add_patch(buf, layer, x0, y0, alpha)


# ---------- helpers ----------

def add_float(canvas, buf, x0, y0, alpha=1.0):
    """Adds a float image to the canvas at (x0, y0), cropping it to the screen."""
    h, w = canvas.shape[:2]
    bh, bw = buf.shape[:2]
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + bw, w), min(y0 + bh, h)
    if cx1 > cx0 and cy1 > cy0:
        piece = buf[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        canvas[cy0:cy1, cx0:cx1] += piece if alpha == 1.0 else piece * alpha


def draw_strokes(buf, strokes, alpha=1.0):
    """Draws several lines on one small layer. strokes: (points, color, brightness, thickness).
    A single point = a dot with radius `thickness`."""
    allp = np.vstack([s[0] for s in strokes])
    x0, y0 = np.floor(allp.min(axis=0)).astype(int) - 6
    x1, y1 = np.ceil(allp.max(axis=0)).astype(int) + 7
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    for pts, color, k, th in strokes:
        p = (np.asarray(pts) - [x0, y0]).round().astype(np.int32)
        if len(p) == 1:
            cv2.circle(layer, tuple(p[0]), th, scale(color, k), -1, cv2.LINE_AA)
        else:
            cv2.polylines(layer, [p], False, scale(color, k), th, cv2.LINE_AA)
    add_patch(buf, layer, x0, y0, alpha)


class Sprite:
    """Remembers a finished image (e.g. a flower) and recomputes it only every `every` frames.
    While something is still animating (fresh=True), it recomputes every frame."""

    def __init__(self, every=3):
        self.every = every
        self.n = np.random.randint(every)       # different flowers refresh on different frames
        self.buf = None

    def draw(self, canvas, pos, make, fresh=False, reflect=0.0):
        if self.buf is None or fresh or self.n % self.every == 0:
            self.buf, self.anchor = make()
        self.n += 1
        ox, oy = self.anchor
        x, y = int(pos[0]), int(pos[1])
        add_float(canvas, self.buf, x - ox, y - oy)
        if reflect:                              # reflection in the water: image upside down
            add_float(canvas, self.buf[::-1], x - ox, y - (len(self.buf) - 1 - oy), reflect)


# ---------- stamens ----------

def lily_stamens(buf, view, L, open_, seed, alpha):
    """6 long stamens with anthers + a pistil - curved outwards."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, 8)[:, None]
    strokes = []
    for i in range(6):
        a = 2 * np.pi * i / 6 + rng.uniform(-0.25, 0.25)
        reach = rng.uniform(0.28, 0.38) * L * open_
        h = rng.uniform(0.4, 0.52) * L
        P = np.hstack([reach * s * np.cos(a), h * (s - 0.3 * s ** 2), reach * s * np.sin(a)])
        line, _ = view(P)
        tip = P[-1]
        across = 0.05 * L * np.array([-np.sin(a), 0, np.cos(a)])
        anther, _ = view(np.array([tip - across, tip + across]))
        strokes += [(line, PISTIL, 0.5, 1), (anther, ANTHER, 1.0, 3)]
    P = np.hstack([0.04 * L * s, 0.55 * L * s, 0.02 * L * s])
    pistil, _ = view(P)
    strokes += [(pistil, PISTIL, 0.6, 1), (pistil[-1:], PISTIL, 0.9, 2)]
    draw_strokes(buf, strokes, alpha)


SPECIES = {
    "lotus": dict(rings=LOTUS_RINGS, r0=0.13, mask=0.8, stamens=draw_stamens3d),
    "lily": dict(rings=LILY_RINGS, r0=0.03, mask=0.25, stamens=lily_stamens),
    "waterlily": dict(rings=WATERLILY_RINGS, r0=0.08, mask=0.45, stamens=draw_stamens3d),
}


def render_head(kind, L, open_, now, style, yaw, tilt, nod, seed, alpha=1.0):
    """Draws a flower head on its own image. Returns (image, anchor point)."""
    sp = SPECIES[kind]
    R = int(1.5 * L) + 8
    buf = np.zeros((2 * R, 2 * R, 3), np.float32)
    view = View((R, R), yaw, tilt, nod)
    fade = alpha * (0.35 + 0.65 * min(open_, 1))     # darker bud - its petals overlap
    for ri, ring in enumerate(sp["rings"]):
        count, offset = ring[0], ring[6]
        for j in range(count):
            phi = 2 * np.pi * (j + offset) / count
            o = open_ * (1 + 0.03 * np.sin(now * 1.6 + j * 1.3 + ri))   # "breathing"
            draw_petal3d(buf, view, L, ring, phi, o, style, fade, now, seed + ri * 50 + j,
                         sp["r0"])
    if sp["mask"]:                                   # darkened center (as in step 5)
        yy, xx = np.mgrid[-R:R, -R:R].astype(np.float32)
        d2 = (xx ** 2 + (yy + 0.12 * L) ** 2) / (0.3 * L) ** 2
        buf *= (1 - sp["mask"] * min(open_, 1) * np.exp(-d2))[..., None]
    if open_ > 0.2:
        sp["stamens"](buf, view, L, min(open_, 1), seed, 1.6 * alpha * min(open_, 1))  # strong center
    return buf, (R, R)


def render_leaf(L, ring, phi, open_, tilt, now, seed):
    R = int(1.3 * L) + 8
    buf = np.zeros((2 * R, 2 * R, 3), np.float32)
    draw_petal3d(buf, View((R, R), 0, tilt), L, ring, phi, open_, LEAF_STYLE, 0.8, now, seed,
                 r0=0.03)
    return buf, (R, R)


# ---------- plant: a branching stem, leaves, flowers ----------

class Plant:
    def __init__(self, kind, x, base_y, top_y, now, rng, heads=None, shade=None):
        self.kind = kind                              # "lotus" or "lily"
        # shade = which of the 3 color versions (0, 1, 2); None = random
        self.born = now
        self.x0, self.base_y = x, base_y
        self.main_h = max(base_y - top_y, 120)
        self.size = rng.uniform(*FLOWER_SIZE)
        self.curve = rng.uniform(-35, 35)
        self.phase = rng.uniform(0, 2 * np.pi)

        if kind == "lotus":
            c = LOTUS_SHADES[rng.integers(3) if shade is None else shade]
            self.style = dict(fill=c, edge=c, vein=c)
        else:
            body, pink = LILY_SHADES[rng.integers(3) if shade is None else shade]
            self.style = dict(fill=pink, fill_k=0.12, edge=body, vein=pink, stripe=pink, spots=6,
                              core=0.25)

        # how many flowers on one stem: 1, 2 or 3
        n = heads or int(rng.choice([1, 2, 3]))
        self.split = self.main_h * rng.uniform(0.5, 0.65)   # where the stem branches
        sides = {1: [0], 2: [-1, 1], 3: [0, -1, 1]}[n]
        self.branches = []
        for i, side in enumerate(sides):
            self.branches.append(dict(
                height=self.main_h if i == 0 else self.main_h * rng.uniform(0.75, 0.92),
                spread=side * (rng.uniform(70, 105) if kind == "lotus" else rng.uniform(40, 75)),
                delay=0.6 * i,                                # each next flower a bit later
                phase=rng.uniform(0, 2 * np.pi),
                size=self.size * (1 if i == 0 else rng.uniform(0.75, 0.9)),
                yaw=rng.uniform(0, 360),
                nod=rng.uniform(0, 15) if kind == "lotus" else rng.uniform(30, 55),
                seed=int(rng.integers(1_000_000)),
                sprite=Sprite(3)))

        # leaves: lotus - wide, low, wrapped around the stem; lily - narrow, along the stem
        L = 260 * self.size
        self.leaves = []
        count = int(rng.integers(3, 5)) if kind == "lotus" else int(rng.integers(5, 8))
        for j in range(count):
            if kind == "lotus":
                h = rng.uniform(0.04, 0.3)
                ring = (1, rng.uniform(32, 52), rng.uniform(25, 45), 1.0,
                        rng.uniform(0.6, 0.75), 0.7, 0)
                length = L * rng.uniform(1.2, 1.7)
            else:
                h = rng.uniform(0.08, 0.55)
                ring = (1, rng.uniform(40, 60), rng.uniform(20, 40), 1.0, 0.28, 0.3, 0)
                length = L * rng.uniform(0.8, 1.1)
            self.leaves.append(dict(h=h * self.main_h, ring=ring, L=length,
                                    phi=2 * np.pi * j / count + rng.uniform(-0.4, 0.4),
                                    seed=int(rng.integers(1_000_000)), sprite=Sprite(4)))
        rw = np.random.default_rng(self.branches[0]["seed"])
        self.wisps = [(rw.uniform(0, 2 * np.pi), rw.uniform(0.8, 1.3)) for _ in range(5)]

    def stem_x(self, h, br, now, g_main, g_br):
        """x position of the stem at height h. Below the branching point all branches have
        an IDENTICAL shape (it's one stem); above it each one heads off its own way."""
        s = h / self.main_h
        common = self.curve * np.sin(np.pi * np.clip(s, 0, 1))
        wobble = (6 + 28 * (1 - g_main)) * np.sin(now * 2.2 + self.phase - s * 3) * s ** 1.5
        u = np.clip((h - self.split) / max(br["height"] - self.split, 1), 0, 1)
        w = u * u * (3 - 2 * u)                          # smooth transition 0 -> 1
        own = br["spread"] + (4 + 18 * (1 - g_br)) * np.sin(now * 2.6 + br["phase"] - s * 4)
        return self.x0 + common + wobble + own * w

    def draw(self, canvas, now):
        age = now - self.born
        main = self.branches[0]
        g_main = ease_out_cubic(progress(age, 0, 2.4))

        # --- leaves (drawn first - they are near the bottom) ---
        main_len = main["height"] * g_main
        for lf in self.leaves:
            if main_len < lf["h"]:
                continue
            xs = self.stem_x(np.array([lf["h"], lf["h"] + 6]), main, now, g_main, g_main)
            tilt = np.degrees(np.arctan2(xs[1] - xs[0], 6))
            start = 0.3 + lf["h"] / self.main_h * 1.6
            o = ease_out_back(progress(age, start, 1.6))
            phi = lf["phi"] + 0.06 * np.sin(now * 1.3 + lf["seed"])
            lf["sprite"].draw(
                canvas, (xs[0], self.base_y - lf["h"]),
                lambda: render_leaf(lf["L"], lf["ring"], phi, o, tilt, now, lf["seed"]),
                fresh=age < start + 2)

        # --- stems and flowers ---
        for bi, br in enumerate(self.branches):
            g = ease_out_cubic(progress(age, br["delay"], 2.4))
            length = br["height"] * g
            h0 = 0 if bi == 0 else self.split
            if length <= h0 + 2:
                continue
            hs = np.linspace(h0, length, 30)
            pts = np.stack([self.stem_x(hs, br, now, g_main, g), self.base_y - hs], axis=-1)
            draw_strokes(canvas, [(pts, STEM, 0.5, 3 if bi == 0 else 2),
                                  (pts, (1, 1, 1), 0.35, 1)])

            d = pts[-1] - pts[-3]
            tilt = np.degrees(np.arctan2(d[0], -d[1]))
            bud = ease_out_back(progress(age, br["delay"] + 1.8, 0.9))
            op = ease_out_back(progress(age, br["delay"] + 2.6, 2.0), overshoot=1.2)
            if bud <= 0:
                continue
            yaw = br["yaw"] + 10 * np.sin(now * 0.35 + br["phase"])
            L = 260 * br["size"] * bud
            br["sprite"].draw(
                canvas, pts[-1],
                lambda: render_head(self.kind, L, op, now, self.style, yaw, tilt, br["nod"],
                                    br["seed"]),
                fresh=age < br["delay"] + 5)
            if bi == 0 and self.kind == "lotus":
                smoke = progress(age, 3.5, 3.0)
                if smoke > 0:
                    self.draw_wisps(canvas, pts[-1], now, smoke)

    def draw_wisps(self, canvas, base, now, alpha):
        """Thin, drifting wisps of "smoke" around the flower."""
        R = 230 * self.size
        cx, cy = base[0], base[1] - 60 * self.size
        k = np.linspace(0, 1, 24)
        strokes = []
        for i, (start, speed) in enumerate(self.wisps):
            ang = start + k * 1.4 + 0.35 * np.sin(now * 0.4 * speed + k * 4 + i)
            r = R * (0.75 + 0.45 * k + 0.08 * np.sin(now * 0.7 + k * 6 + i))
            strokes.append((np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang) * 0.8], -1),
                            WISP, 0.22, 1))
        draw_strokes(canvas, strokes, alpha)
