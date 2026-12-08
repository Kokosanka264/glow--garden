"""STEP 6b: a pond with lily pads and water lilies, soft grass, cattails, ASCII filter."""
import cv2
import numpy as np

from step1_petal import add_patch, scale
from step3_garden import H, W, ease_out_back, progress
from step6_flowers import LEAF, LEAF_EDGE, Sprite, add_float, draw_strokes, render_head

POND_C = (W * 0.5, H)              # oval center ON the bottom edge -> the top half is visible
POND_R = (W * 0.40, 78)            # width to each side of the center, height of the half
GRASS_TOP_OFFSET = 150            # how high (from the bottom) the grass reaches (= planting zone)
WATER = (0.55, 0.35, 0.12)         # dark teal water (BGR)
SHINE = (0.95, 0.9, 0.8)           # cool glints on the water
WATERLILY_STYLES = [
    dict(fill=(0.72, 0.5, 1.0), fill_k=0.05, edge=(0.97, 0.92, 1.0), vein=(0.9, 0.8, 1.0),
         stripe=(0.72, 0.5, 1.0)),
    dict(fill=(0.62, 0.36, 0.95), fill_k=0.05, edge=(0.95, 0.88, 1.0), vein=(0.9, 0.8, 1.0),
         stripe=(0.62, 0.36, 0.95)),
    dict(fill=(0.70, 0.92, 1.0), fill_k=0.05, edge=(0.95, 1.0, 1.0), vein=(0.85, 0.95, 1.0),
         stripe=(0.45, 0.80, 1.0)),                 # white with a golden center
]


def in_pond(x, y, margin=1.0):
    return ((x - POND_C[0]) / POND_R[0]) ** 2 + ((y - POND_C[1]) / POND_R[1]) ** 2 <= margin


def pad_strokes(cx, cy, r, rot, notch=0.4):
    """Lily pad: a flattened circle with a notch (seen slightly from the side)."""
    a = np.linspace(rot + notch / 2, rot + 2 * np.pi - notch / 2, 36)
    rim = np.stack([cx + r * np.cos(a), cy + r * 0.32 * np.sin(a)], -1)
    outline = np.vstack([[cx, cy], rim, [cx, cy]])
    veins = [(np.array([[cx, cy], [cx + r * 0.9 * np.cos(v), cy + r * 0.29 * np.sin(v)]]),
              LEAF_EDGE, 0.12, 1) for v in a[4::6]]
    return outline, veins


def draw_pad(buf, cx, cy, r, rot, alpha=1.0):
    outline, veins = pad_strokes(cx, cy, r, rot)
    x0, y0 = int(cx - r) - 4, int(cy - r * 0.32) - 4
    layer = np.zeros((int(r * 0.64) + 9, int(2 * r) + 9, 3), np.uint8)
    poly = (outline - [x0, y0]).round().astype(np.int32)
    cv2.fillPoly(layer, [poly], scale(LEAF, 0.08), cv2.LINE_AA)
    cv2.polylines(layer, [poly], True, scale(LEAF_EDGE, 0.5), 1, cv2.LINE_AA)
    add_patch(buf, layer, x0, y0, alpha)
    draw_strokes(buf, veins, alpha)


class WaterLily:
    def __init__(self, x, y, now, rng):
        self.x, self.y, self.born = x, y, now
        self.L = 260 * rng.uniform(0.16, 0.22)
        self.yaw = rng.uniform(0, 360)
        self.seed = int(rng.integers(1_000_000))
        self.style = WATERLILY_STYLES[rng.integers(len(WATERLILY_STYLES))]
        self.pad = (self.L * rng.uniform(1.0, 1.3), rng.uniform(0, 2 * np.pi))
        self.sprite = Sprite(5)

    def draw(self, canvas, now):
        age = now - self.born
        bob = 1.2 * np.sin(now * 1.1 + self.seed)          # gentle bobbing on the water
        y = self.y + bob
        r, rot = self.pad
        draw_pad(canvas, self.x, y + 3, r * ease_out_back(progress(age, 0, 1.0)), rot)
        bud = ease_out_back(progress(age, 0.3, 0.8))
        op = ease_out_back(progress(age, 0.8, 2.5), overshoot=1.2)
        if bud > 0:
            yaw = self.yaw + 6 * np.sin(now * 0.3 + self.seed)
            self.sprite.draw(canvas, (self.x, y),
                             lambda: render_head("waterlily", self.L * bud, op, now, self.style,
                                                 yaw, 0, 0, self.seed, alpha=0.6),
                             fresh=age < 3.5, reflect=0.15)


class Pond:
    def __init__(self, rng, now):
        self.rng = rng
        cx, cy = POND_C
        rx, ry = POND_R
        # the static part (water, shore, pads) - computed ONCE and just added every frame
        self.x0, self.y0 = int(cx - rx) - 10, int(cy - ry) - 10
        layer = np.zeros((int(2 * ry) + 21, int(2 * rx) + 21, 3), np.uint8)
        c = (int(cx) - self.x0, int(cy) - self.y0)
        cv2.ellipse(layer, c, (int(rx), int(ry)), 0, 0, 360, scale(WATER, 0.11), -1, cv2.LINE_AA)
        cv2.ellipse(layer, c, (int(rx), int(ry)), 0, 0, 360, scale(SHINE, 0.35), 2, cv2.LINE_AA)
        cv2.ellipse(layer, c, (int(rx * 0.97), int(ry * 0.9)), 0, 0, 360, scale(WATER, 0.25), 1,
                    cv2.LINE_AA)                 # a second, inner shore line - clearer surface
        self.static = layer.astype(np.float32) / 255
        for _ in range(14):                              # lily pads
            px, py = self.random_point(0.8)
            draw_pad(self.static, px - self.x0, py - self.y0, rng.uniform(18, 34),
                     rng.uniform(0, 2 * np.pi), 0.8)
        # twinkling glints on the water
        n = 70
        self.shine = [(*self.random_point(0.85), rng.uniform(6, 26), rng.uniform(0, 6.3))
                      for _ in range(n)]
        self.lilies = [WaterLily(*self.random_point(0.6), now - 10, rng) for _ in range(3)]
        self.ripples = []

    def random_point(self, margin):
        while True:
            x = self.rng.uniform(POND_C[0] - POND_R[0], POND_C[0] + POND_R[0])
            y = self.rng.uniform(POND_C[1] - POND_R[1], H - 12)   # only the visible half
            if in_pond(x, y, margin):
                return x, y

    def add_lily(self, x, y, now):
        self.lilies.append(WaterLily(x, y, now, self.rng))
        self.ripple(x, y, now)

    def ripple(self, x, y, now):
        self.ripples.append((x, y, now))

    def draw(self, canvas, now):
        add_float(canvas, self.static, self.x0, self.y0)
        strokes = []
        for x, y, length, ph in self.shine:
            k = 0.1 + 0.2 * (0.5 + 0.5 * np.sin(now * 1.3 + ph))
            dx = 6 * np.sin(now * 0.4 + ph)
            strokes.append((np.array([[x + dx, y], [x + dx + length, y]]), SHINE, k, 1))
        self.ripples = [r for r in self.ripples if now - r[2] < 3]
        for x, y, t0 in self.ripples:                     # spreading ripples
            a = now - t0
            rad = 8 + 45 * a
            ang = np.linspace(0, 2 * np.pi, 40)
            ring = np.stack([x + rad * np.cos(ang), y + rad * 0.3 * np.sin(ang)], -1)
            strokes.append((ring, SHINE, 0.35 * (1 - a / 3), 1))
        draw_strokes(canvas, strokes)
        for lily in self.lilies:
            lily.draw(canvas, now)


class SoftGrass:
    """Dense, soft grass at the sides and behind the pond, a ground mist (so you can't see
    where the blades start) and tall cattails along the shore."""

    def __init__(self, rng, count=520):
        cx, cy = POND_C
        rx, ry = POND_R
        zone = GRASS_TOP_OFFSET                          # grass reaches the planting line
        x = rng.uniform(0, W, count)
        u = np.clip((x - cx) / (rx * 1.04), -1, 1)
        over_pond = np.abs(x - cx) < rx * 1.04
        # above the pond: blades grow from the BACK shore (the front of the pond stays clear)
        back_edge = cy - ry * 1.04 * np.sqrt(1 - u ** 2)
        self.base = np.where(over_pond, back_edge + rng.uniform(0, 6, count), H + 8.0)
        # height: up to the planting line at the sides, a bit taller at the back
        top_side = H - zone * rng.uniform(0.8, 1.1, count)
        top_back = H - zone * rng.uniform(0.95, 1.2, count)
        self.h = np.maximum(self.base - np.where(over_pond, top_back, top_side), 15)
        self.x = x
        n = count
        self.lean = rng.uniform(-0.3, 0.3, n)
        self.phase = rng.uniform(0, 2 * np.pi, n)
        mix = rng.uniform(0, 1, (n, 1))
        self.colors = (1 - mix) * np.array([0.45, 0.85, 0.4]) + mix * np.array([0.65, 0.9, 0.6])
        self.bright = rng.uniform(0.18, 0.42, n)

        # ground mist - only at the sides and behind the pond, not in front of it
        mist = np.zeros((H, W, 3), np.uint8)
        green = scale((0.4, 0.7, 0.35), 0.22)
        cv2.rectangle(mist, (0, H - 26), (int(cx - rx * 1.02), H), green, -1)
        cv2.rectangle(mist, (int(cx + rx * 1.02), H - 26), (W, H), green, -1)
        cv2.ellipse(mist, (int(cx), int(cy)), (int(rx * 1.05), int(ry * 1.1)), 0, 180, 360,
                    green, 12, cv2.LINE_AA)
        mist = cv2.GaussianBlur(mist, (0, 0), 7)
        self.mist_y0 = int(cy - ry * 1.5)
        self.mist = mist[self.mist_y0:].astype(np.float32) / 255

        # cattails around the pond: many at the sides, some at the back (none in front)
        self.reeds = []
        for _ in range(26):
            ang = rng.uniform(np.pi * 1.02, np.pi * 1.98)      # along the visible shore
            x = cx + rx * rng.uniform(0.9, 1.06) * np.cos(ang)
            y = cy + ry * rng.uniform(0.9, 1.06) * np.sin(ang)
            side_weight = abs(np.cos(ang))                     # taller near the sides
            self.reeds.append((x, y, rng.uniform(150, 210) + 110 * side_weight,
                               rng.uniform(0, 6.3), rng.uniform(-0.15, 0.15)))

    def draw(self, canvas, now):
        add_float(canvas, self.mist, 0, self.mist_y0)
        s = np.linspace(0, 1, 6)[None, :]
        wind = 0.18 * np.sin(now * 0.8 - self.x * 0.008) + 0.04 * np.sin(now * 2.2 + self.phase)
        xs = self.x[:, None] + ((self.lean + wind) * self.h)[:, None] * s ** 2
        ys = self.base[:, None] - self.h[:, None] * s
        strokes = [(np.stack([xs[i], ys[i]], -1), self.colors[i], self.bright[i], 1)
                   for i in range(len(self.x))]
        t = np.linspace(0, 1, 12)
        for x, y, h, ph, lean in self.reeds:
            sway = (lean * h + 12 * np.sin(now * 0.6 + ph)) * t ** 2
            stalk = np.stack([x + sway, y - h * t], -1)
            strokes.append((stalk, (0.5, 0.8, 0.65), 0.35, 1))
            # cattail head: golden-brown, elongated, a bit below the tip
            strokes.append((stalk[8:11], (0.25, 0.5, 0.85), 0.75, 3))
            # a long, narrow leaf leaning to the side
            leaf_x = x + (lean * 0.6 * h + 25 * np.sign(lean + 1e-3) + 8 * np.sin(now * 0.7 + ph)) * t ** 2
            strokes.append((np.stack([leaf_x, y - h * 0.75 * t], -1), (0.45, 0.85, 0.55), 0.3, 1))
        draw_strokes(canvas, strokes)


# ---------- ASCII filter ----------

RAMP = " .:-=+*#%@"                    # from the darkest to the brightest character
CELL_SIZES = [(5, 8), (6, 10), (4, 7)]  # character cell sizes (w, h) - smaller = more characters
_ATLASES = {}


def _atlas(cw, ch):
    """Images of all characters for one cell size (drawn once, then remembered):
    array (number of chars, ch, cw)."""
    if (cw, ch) not in _ATLASES:
        atlas = np.zeros((len(RAMP), ch, cw), np.float32)
        for i, c in enumerate(RAMP):
            img = np.zeros((ch, cw), np.uint8)
            cv2.putText(img, c, (0, ch - 2), cv2.FONT_HERSHEY_PLAIN, 0.06 * ch, 255, 1,
                        cv2.LINE_AA)
            atlas[i] = img / 255
        _ATLASES[(cw, ch)] = atlas
    return _ATLASES[(cw, ch)]


def tone(canvas):
    """Tone mapping only, without glow: a sharp 0..255 image."""
    return np.clip((1 - np.exp(-canvas * 1.5)) * 255, 0, 255).astype(np.uint8)


def ascii_filter(sharp, glow_img=None, glow=0.35, cell=CELL_SIZES[0]):
    """Turns the image into glowing ASCII characters.
    Each cell (e.g. 5x8 px) -> one character: brightness picks the character, color comes from the image.
    sharp = the sharp image (without glow) - shapes are read from it,
    glow_img * glow = soft glow added underneath the characters."""
    h, w = sharp.shape[:2]
    CELL_W, CELL_H = cell
    rows, cols = h // CELL_H, w // CELL_W
    small = cv2.resize(sharp[:rows * CELL_H, :cols * CELL_W], (cols, rows),
                       interpolation=cv2.INTER_AREA).astype(np.float32)
    lum = small.max(axis=2) / 255
    lum = np.clip(lum * 1.6, 0, 1)                      # thin lines only cover part of a cell
    idx = (lum * (len(RAMP) - 1) + 0.5).astype(int)
    idx[lum < 0.06] = 0                                 # dark cells = empty (no noise)
    # character color: the cell's hue, brightened so even small characters keep their color
    color = small / np.maximum(small.max(axis=2, keepdims=True), 1) * 255
    gray = color.mean(axis=2, keepdims=True)
    color = np.clip(gray + (color - gray) * 1.8, 0, 255)   # stronger color saturation
    color *= 0.45 + 0.55 * lum[..., None]
    glyphs = _atlas(CELL_W, CELL_H)[idx].transpose(0, 2, 1, 3).reshape(rows * CELL_H, cols * CELL_W)
    color_big = np.repeat(np.repeat(color, CELL_H, axis=0), CELL_W, axis=1)
    out = np.zeros_like(sharp)
    out[:rows * CELL_H, :cols * CELL_W] = np.clip(color_big * glyphs[..., None] * 1.4, 0, 255)
    if glow_img is not None and glow:
        out = cv2.addWeighted(out, 1.0, glow_img, glow, 0)
    return out
