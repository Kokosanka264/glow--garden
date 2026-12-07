"""STEP 1: a single glowing, transparent lotus petal on a black background (no camera)."""
import cv2
import numpy as np

W, H = 800, 800
PINK = (0.75, 0.5, 1.0)  # color in BGR (OpenCV!), values 0..1


def to_screen(base, angle_deg, along, across):
    """Converts "petal" coordinates into screen coordinates.

    along  = pixels from the petal base towards its tip
    across = pixels sideways from the petal's center line
    angle_deg = 0 -> the petal points straight up, positive -> it leans to the right
    """
    a = np.radians(angle_deg)
    x = base[0] + along * np.sin(a) + across * np.cos(a)
    y = base[1] - along * np.cos(a) + across * np.sin(a)  # in images y grows DOWNWARDS
    return np.stack([x, y], axis=-1)


def petal_shape(length, width, bend, t):
    """For t from 0 (base) to 1 (tip) returns the petal's center line and half-width."""
    half = width / 2 * np.sin(np.pi * t ** 1.3)  # 0 at the base, max at ~60%, 0 at the tip
    mid = bend * length * t ** 2                  # slight sideways bend
    return mid, half


def draw_veins(layer, base, angle, length, width, bend, color):
    """Delicate petal veins: a central one + two on each side."""
    t = np.linspace(0, 1, 40)                    # 40 points from base to tip
    mid, half = petal_shape(length, width, bend, t)

    # k = where the vein lies across the petal: 0 = center, ±1 = edge
    for k in (0, -0.3, 0.3, -0.6, 0.6):
        points = to_screen(base, angle, t * length, mid + half * k)
        brightness = 0.35 if k == 0 else 0.2     # the central vein is a bit brighter
        cv2.polylines(layer, [points.round().astype(np.int32)], False,
                      scale(color, brightness), 1, cv2.LINE_AA)


def scale(color, k):
    """Color 0..1 -> color 0..255 for OpenCV, dimmed by factor k."""
    return tuple(float(c * k * 255) for c in color)


def add_patch(canvas, patch, x0, y0, alpha=1.0):
    """Adds a small (uint8) image to the canvas at (x0, y0) - additive blending.
    Crops it if it sticks out of the screen."""
    h, w = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x0 + pw, w), min(y0 + ph, h)
    if cx1 <= cx0 or cy1 <= cy0:
        return  # completely off screen
    piece = patch[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    canvas[cy0:cy1, cx0:cx1] += piece.astype(np.float32) * (alpha / 255)


def draw_petal(canvas, base, angle, length, width, color, bend=0.0, alpha=1.0):
    t = np.linspace(0, 1, 60)
    mid, half = petal_shape(length, width, bend, t)
    left = to_screen(base, angle, t * length, mid - half)
    right = to_screen(base, angle, t * length, mid + half)
    outline = np.vstack([left, right[::-1]])

    # Every petal is drawn on its OWN black layer - only as big as the petal
    # (a box around it), because drawing on the whole screen would be too slow to animate
    x0, y0 = np.floor(outline.min(axis=0)).astype(int) - 4
    x1, y1 = np.ceil(outline.max(axis=0)).astype(int) + 5
    layer = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    outline = (outline - [x0, y0]).round().astype(np.int32)
    local_base = (base[0] - x0, base[1] - y0)

    cv2.fillPoly(layer, [outline], scale(color, 0.07), cv2.LINE_AA)    # almost transparent inside
    cv2.polylines(layer, [outline], True, scale(color, 0.9), 2, cv2.LINE_AA)  # bright edge
    cv2.polylines(layer, [outline], True, scale((1, 1, 1), 0.5), 1, cv2.LINE_AA)  # white "core"
    draw_veins(layer, local_base, angle, length, width, bend, color)

    # ...and ADDED to the canvas (additive blending): overlapping petals get brighter
    add_patch(canvas, layer, x0, y0, alpha)


def bloom(img, strength=1.8):
    """Glow: blurred copies of the image added back onto the original.
    We blur a DOWNSCALED image (2x and 4x) - it looks almost the same and is much faster."""
    h, w = img.shape[:2]
    half = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    quarter = cv2.resize(half, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(half, (0, 0), 2)                         # tight glow
    big = cv2.resize(cv2.GaussianBlur(quarter, (0, 0), 6), (w // 2, h // 2))  # wide soft haze
    glow = cv2.resize(cv2.addWeighted(small, 0.6, big, 1.0, 0), (w, h))
    return cv2.scaleAdd(glow, strength, img)      # img + strength * glow, in one step


def render(canvas):
    out = bloom(canvas)
    # "tone mapping": 1 - e^(-1.5x) softly limits brightness to 0..1, without blown-out whites
    cv2.exp(out * -1.5, out)
    return cv2.convertScaleAbs(out, alpha=-255, beta=255)   # 255 * (1 - out)


if __name__ == "__main__":
    canvas = np.zeros((H, W, 3), np.float32)  # float, so sums can go above 1
    draw_petal(canvas, base=(400, 650), angle=0, length=380, width=170, color=PINK, bend=0.05)

    # A second petal leaning left: where they overlap it gets BRIGHTER instead of covered
    draw_petal(canvas, base=(400, 650), angle=-25, length=380, width=170, color=PINK, bend=0.05)

    cv2.imshow("step 1 - petal", render(canvas))
    cv2.waitKey(0)  # waits for any key
    cv2.destroyAllWindows()
