"""
Hand Nodal Tracker
==================
Computer-vision playground built on MediaPipe hand landmarks.

  MESH      Delaunay triangle mesh over the 21 hand nodes, filled with the
            colours of the live image underneath (a "meshed image" look).
  GRAPH     Live scrolling graph of palm-flip, pinch, snap gap and reach.
  NODES     Every one of the 21 hand nodes owns a different filter.
            Touch a node with your INDEX FINGERTIP to switch its filter on,
            touch the same node again to switch it off.
              - two hands : index tip of one hand touches the other hand's nodes
              - one hand  : index tip touches its own palm / other fingers
  FLIP      Knuckles to camera = negative, palm to camera = normal,
            half way = smooth blend.
  SNAP      Snap your fingers -> red rays burst out.

Keys:  q quit | m mesh | g graph | n node numbers | c clear filter
       f swap palm/back (use if flip looks reversed)

Only needs:  pip install mediapipe   (it already brings opencv + numpy)
"""
import os
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"

import math
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
MODEL_PATH = os.path.expanduser("~/hand_landmarker.task")

# ── Tuning ───────────────────────────────────────────────────────────────────
TOUCH_RADIUS    = 0.20   # fingertip-to-node distance (in hand sizes) that counts as a touch
HOVER_RADIUS    = 0.40   # glow ring appears when this close
DEBOUNCE_FRAMES = 4      # frames a touch must be held
TOUCH_COOLDOWN  = 0.6    # seconds between toggles
FILTER_FADE     = 0.18   # how fast filters fade in/out (0-1, lower = smoother)
EXPOSURE_FADE   = 0.08   # how fast flip exposure follows your hand
PALM_FADE       = 0.15

SNAP_COOLDOWN   = 0.6
RAY_DURATION    = 0.45
RAY_FADE_START  = 0.20
NUM_RAYS        = 18
RAY_MAX_LEN     = 300

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

NODE_NAMES = [
    "Wrist",
    "Thumb base", "Thumb 2", "Thumb 3", "Thumb tip",
    "Index base", "Index 2", "Index 3", "Index tip",
    "Middle base", "Middle 2", "Middle 3", "Middle tip",
    "Ring base", "Ring 2", "Ring 3", "Ring tip",
    "Pinky base", "Pinky 2", "Pinky 3", "Pinky tip",
]


# ── Small helpers ────────────────────────────────────────────────────────────
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def lerp(a, b, t):
    return a + (b - a) * t


# ═════════════════════════════════════════════════════════════════════════════
#  FILTERS  (each takes a BGR uint8 frame, returns a BGR uint8 frame)
# ═════════════════════════════════════════════════════════════════════════════
def f_negative(f):
    return cv2.bitwise_not(f)


def f_sepia(f):
    k = np.array([[0.131, 0.534, 0.272],
                  [0.168, 0.686, 0.349],
                  [0.189, 0.769, 0.393]], dtype=np.float32)
    return cv2.transform(f, k)


def _soft_blur(f, sigma, div=4):
    """Gaussian blur computed at reduced size - looks the same, far cheaper."""
    h, w = f.shape[:2]
    s = cv2.resize(f, (max(1, w // div), max(1, h // div)), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s, (0, 0), max(0.5, sigma / div))
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)


def f_blur(f):
    return _soft_blur(f, 16)


def f_pixelate(f):
    h, w = f.shape[:2]
    small = cv2.resize(f, (max(1, w // 24), max(1, h // 24)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def f_neon(f):
    h, w = f.shape[:2]
    g = cv2.cvtColor(cv2.resize(f, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    edges = cv2.resize(cv2.Canny(g, 60, 140), (w, h), interpolation=cv2.INTER_NEAREST)
    edges = cv2.dilate(edges, None)
    out = cv2.convertScaleAbs(f, alpha=0.22)
    out[edges > 0] = (255, 230, 60)
    return out


def f_emboss(f):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    k = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
    e = cv2.add(cv2.filter2D(g, -1, k), 110)
    return cv2.cvtColor(e, cv2.COLOR_GRAY2BGR)


def f_thermal(f):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(g, cv2.COLORMAP_JET)


def f_glow(f):
    bright = np.maximum(f, 110) - 110
    bloom = _soft_blur(bright, 24)
    return cv2.add(f, cv2.convertScaleAbs(bloom, alpha=2.4))


def f_cartoon(f):
    h, w = f.shape[:2]
    small = cv2.resize(f, (w // 3, h // 3), interpolation=cv2.INTER_AREA)
    small = cv2.bilateralFilter(small, 7, 40, 40)
    color = cv2.resize(small, (w, h))
    color = (color // 40) * 40 + 20
    g = cv2.medianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), 7)
    edges = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 7)
    return cv2.bitwise_and(color, color, mask=edges)


_lowpoly_cache = {}


def f_lowpoly(f, cols=30):
    h, w = f.shape[:2]
    cell = w / cols
    rows = int(math.ceil(h / cell))
    small = cv2.resize(f, (cols + 1, rows + 1), interpolation=cv2.INTER_AREA).astype(np.int32)
    key = (w, h)
    if key not in _lowpoly_cache:
        xs = [int(round(c * cell)) for c in range(cols + 1)]
        ys = [int(round(r * cell)) for r in range(rows + 1)]
        _lowpoly_cache[key] = (xs, ys)
    xs, ys = _lowpoly_cache[key]
    out = np.empty_like(f)
    for r in range(rows):
        for c in range(cols):
            x0, x1, y0, y1 = xs[c], xs[c + 1], ys[r], ys[r + 1]
            a, b, d, e = small[r, c], small[r, c + 1], small[r + 1, c], small[r + 1, c + 1]
            t1 = ((a + b + d) // 3).tolist()
            t2 = ((b + d + e) // 3).tolist()
            cv2.fillConvexPoly(out, np.array([(x0, y0), (x1, y0), (x0, y1)], np.int32), t1)
            cv2.fillConvexPoly(out, np.array([(x1, y0), (x1, y1), (x0, y1)], np.int32), t2)
    return out


def f_hue(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + 60) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def f_mirror(f):
    w = f.shape[1]
    w2 = w // 2
    out = f.copy()
    out[:, w - w2:] = f[:, :w2][:, ::-1]
    return out


def f_sketch(f):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    blur = _soft_blur(255 - g, 12, div=2)
    s = cv2.divide(g, 255 - blur, scale=256)
    return cv2.cvtColor(s, cv2.COLOR_GRAY2BGR)


def f_night(f):
    g = cv2.convertScaleAbs(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), alpha=1.5, beta=10)
    noise = np.random.randint(0, 28, g.shape, dtype=np.uint8)
    g = cv2.add(g, noise)
    return cv2.merge([g >> 3, g, g >> 3])


def f_vignette(f):
    h, w = f.shape[:2]
    key = ("vig", w, h)
    if key not in _lowpoly_cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        _lowpoly_cache[key] = np.clip(1.15 - r ** 2 * 0.75, 0.05, 1.0)[..., None]
    m = _lowpoly_cache[key]
    return (f.astype(np.float32) * m).astype(np.uint8)


def f_warm(f):
    return np.clip(f.astype(np.int16) + np.array([-25, 5, 45], np.int16), 0, 255).astype(np.uint8)


def f_cool(f):
    return np.clip(f.astype(np.int16) + np.array([45, 8, -25], np.int16), 0, 255).astype(np.uint8)


def f_glitch(f):
    out = f.copy()
    out[:, :, 2] = np.roll(f[:, :, 2], 14, axis=1)
    out[:, :, 0] = np.roll(f[:, :, 0], -14, axis=1)
    out[::4] = (out[::4] * 0.7).astype(np.uint8)
    return out


_SOLAR = np.clip(np.where(np.arange(256) < 128, np.arange(256) * 2, (255 - np.arange(256)) * 2),
                 0, 255).astype(np.uint8)


def f_solarize(f):
    return cv2.LUT(f, _SOLAR)


# node index -> (label, filter function or None for action nodes, kind)
FEATURES = [
    ("Negative",       f_negative,  "filter"),   # 0  wrist
    ("Sepia",          f_sepia,     "filter"),   # 1
    ("Blur",           f_blur,      "filter"),   # 2
    ("Pixelate",       f_pixelate,  "filter"),   # 3
    ("Red rays",       None,        "rays"),     # 4  thumb tip
    ("Neon edges",     f_neon,      "filter"),   # 5
    ("Emboss",         f_emboss,    "filter"),   # 6
    ("Thermal",        f_thermal,   "filter"),   # 7
    ("Glow",           f_glow,      "filter"),   # 8
    ("Cartoon",        f_cartoon,   "filter"),   # 9
    ("Low-poly mesh",  f_lowpoly,   "filter"),   # 10
    ("Hue shift",      f_hue,       "filter"),   # 11
    ("Mirror",         f_mirror,    "filter"),   # 12
    ("Pencil sketch",  f_sketch,    "filter"),   # 13
    ("Night vision",   f_night,     "filter"),   # 14
    ("Vignette",       f_vignette,  "filter"),   # 15
    ("Warm",           f_warm,      "filter"),   # 16
    ("Cool",           f_cool,      "filter"),   # 17
    ("Glitch",         f_glitch,    "filter"),   # 18
    ("Solarize",       f_solarize,  "filter"),   # 19
    ("Red rays",       None,        "rays"),     # 20 pinky tip
]


# ═════════════════════════════════════════════════════════════════════════════
#  FLIP -> EXPOSURE
# ═════════════════════════════════════════════════════════════════════════════
def palm_ratio(lms, label, w, h, swap=False):
    """0.0 = knuckles facing camera, 1.0 = palm facing camera, smooth in between."""
    p0, p5, p17 = lms[0], lms[5], lms[17]
    v1 = np.array([(p5.x - p0.x) * w, (p5.y - p0.y) * h, (p5.z - p0.z) * w])
    v2 = np.array([(p17.x - p0.x) * w, (p17.y - p0.y) * h, (p17.z - p0.z) * w])
    n = np.cross(v1, v2)
    norm = np.linalg.norm(n)
    if norm < 1e-6:
        return 0.5
    nz = n[2] / norm                       # -1 .. 1 (cosine toward camera)
    if (label == "Left") != swap:          # mirrored image: left hand reads reversed
        nz = -nz
    return float(np.clip(0.5 + 0.5 * nz / 0.8, 0.0, 1.0))


def build_lut(val):
    """val: -1 (negative) ... 0 (normal). Smooth: darken first, then invert."""
    x = np.arange(256, dtype=np.float32)
    t = float(np.clip(-val, 0.0, 1.0))
    if t == 0.0:
        return np.arange(256, dtype=np.uint8)
    gain = 1.0 - 0.45 * t
    lut = lerp(x * gain, 255.0 - x, t * t)
    return np.clip(lut, 0, 255).astype(np.uint8)


def apply_exposure(frame, val):
    if val > -0.005:
        return frame
    return cv2.LUT(frame, build_lut(val))


# ═════════════════════════════════════════════════════════════════════════════
#  SNAP + RAYS
# ═════════════════════════════════════════════════════════════════════════════
class SnapDetector:
    """Fires when thumb tip and middle tip close quickly (sizes are relative to the hand)."""

    def __init__(self):
        self._prev = None
        self._last = 0.0

    def check(self, pts, scale, now):
        d = dist(pts[4], pts[12]) / scale
        fired = False
        if self._prev is not None:
            if d < 0.20 and (self._prev - d) > 0.10 and now - self._last > SNAP_COOLDOWN:
                fired = True
                self._last = now
        self._prev = d
        return fired


class RayBurst:
    def __init__(self, origin, birth):
        self.origin = (int(origin[0]), int(origin[1]))
        self.birth = birth
        rng = np.random.default_rng()
        self.angles = np.linspace(0, 2 * math.pi, NUM_RAYS, endpoint=False) + rng.uniform(-0.18, 0.18, NUM_RAYS)
        self.lengths = rng.uniform(0.55, 1.0, NUM_RAYS) * RAY_MAX_LEN
        self.widths = rng.integers(1, 4, NUM_RAYS)
        self.forks = rng.random(NUM_RAYS) > 0.55
        self.fork_params = rng.uniform(0, 1, (NUM_RAYS, 3))

    def draw(self, frame, now):
        elapsed = now - self.birth
        if elapsed > RAY_DURATION:
            return False
        if elapsed < RAY_FADE_START:
            alpha = 1.0
        else:
            alpha = 1.0 - (elapsed - RAY_FADE_START) / (RAY_DURATION - RAY_FADE_START)
        ox, oy = self.origin
        overlay = frame.copy()
        grow = min(elapsed / 0.06, 1.0)
        for i, a in enumerate(self.angles):
            length = self.lengths[i] * grow
            ex = int(ox + math.cos(a) * length)
            ey = int(oy + math.sin(a) * length)
            wd = int(self.widths[i])
            cv2.line(overlay, (ox, oy), (ex, ey), (30, 60, 255), wd + 2, cv2.LINE_AA)
            cv2.line(overlay, (ox, oy), (ex, ey), (200, 220, 255), max(1, wd - 1), cv2.LINE_AA)
            if self.forks[i]:
                p = self.fork_params[i]
                ff = 0.4 + 0.35 * p[0]
                fx = int(ox + math.cos(a) * length * ff)
                fy = int(oy + math.sin(a) * length * ff)
                fa = a + (p[1] - 0.5)
                fl = length * (0.2 + 0.25 * p[2])
                cv2.line(overlay, (fx, fy),
                         (int(fx + math.cos(fa) * fl), int(fy + math.sin(fa) * fl)),
                         (0, 80, 255), 1, cv2.LINE_AA)
        r = int(12 * min(elapsed / 0.05, 1.0))
        cv2.circle(overlay, (ox, oy), r + 6, (0, 20, 180), -1, cv2.LINE_AA)
        cv2.circle(overlay, (ox, oy), r, (180, 200, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        return True


# ═════════════════════════════════════════════════════════════════════════════
#  NODE TOUCH
# ═════════════════════════════════════════════════════════════════════════════
def find_touch(hands):
    """
    Index fingertip -> nearest node.  Returns (dist_in_hand_sizes, node, pointer_xy, node_xy) or None.
    Two hands: pointer hand touches the other hand. One hand: touches itself (not its own index finger).
    """
    best = None
    for pi, p in enumerate(hands):
        tip = p["pts"][8]
        if len(hands) > 1:
            targets = [t for ti, t in enumerate(hands) if ti != pi]
            skip = set()
        else:
            targets = [p]
            skip = {6, 7, 8}
        for t in targets:
            for n, xy in enumerate(t["pts"]):
                if t is p and n in skip:
                    continue
                d = dist(tip, xy) / t["scale"]
                if best is None or d < best[0]:
                    best = (d, n, tip, xy)
    return best


class NodeSelector:
    """Debounced touch -> one event per touch."""

    def __init__(self):
        self.cand = None
        self.count = 0
        self.last_t = 0.0

    def update(self, touch, now):
        if touch is None or touch[0] > TOUCH_RADIUS:
            self.cand, self.count = None, 0
            return None
        node = touch[1]
        if node == self.cand:
            self.count += 1
        else:
            self.cand, self.count = node, 1
        if self.count == DEBOUNCE_FRAMES and now - self.last_t > TOUCH_COOLDOWN:
            self.last_t = now
            return node, touch[3]
        return None


# ═════════════════════════════════════════════════════════════════════════════
#  DRAWING: mesh, nodes, graph, HUD
# ═════════════════════════════════════════════════════════════════════════════
def draw_hand_mesh(frame, pts, alpha=0.38):
    """Delaunay triangles over the hand nodes, filled with the image colours beneath."""
    h, w = frame.shape[:2]
    sub = cv2.Subdiv2D((0, 0, w, h))
    for x, y in pts:
        sub.insert((float(np.clip(x, 1, w - 2)), float(np.clip(y, 1, h - 2))))
    tris = sub.getTriangleList()
    if tris is None or len(tris) == 0:
        return
    xs, ys = tris[:, 0::2], tris[:, 1::2]
    keep = (xs >= 0).all(1) & (xs < w).all(1) & (ys >= 0).all(1) & (ys < h).all(1)
    tris = tris[keep]
    if len(tris) == 0:
        return
    overlay = frame.copy()
    polys = []
    for t in tris:
        poly = t.reshape(3, 2).astype(np.int32)
        cx = int(np.clip(poly[:, 0].mean(), 0, w - 1))
        cy = int(np.clip(poly[:, 1].mean(), 0, h - 1))
        color = tuple(int(c) for c in frame[cy, cx])
        cv2.fillConvexPoly(overlay, poly, color)
        polys.append(poly)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.polylines(frame, polys, True, (230, 255, 130), 1, cv2.LINE_AA)


def draw_nodes(frame, pts, active_node, hover_node, show_numbers, now):
    for a, b in CONNECTIONS:
        p1 = (int(pts[a][0]), int(pts[a][1]))
        p2 = (int(pts[b][0]), int(pts[b][1]))
        cv2.line(frame, p1, p2, (255, 255, 255), 2, cv2.LINE_AA)
    pulse = 0.5 + 0.5 * math.sin(now * 8)
    for i, (x, y) in enumerate(pts):
        c = (int(x), int(y))
        if i == active_node:
            cv2.circle(frame, c, int(9 + 4 * pulse), (0, 215, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, c, 5, (0, 215, 255), -1, cv2.LINE_AA)
        elif i == hover_node:
            cv2.circle(frame, c, 9, (60, 140, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, c, 4, (60, 140, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, c, 4, (40, 40, 40), -1, cv2.LINE_AA)
            cv2.circle(frame, c, 3, (255, 255, 255), -1, cv2.LINE_AA)
        if show_numbers:
            cv2.putText(frame, str(i), (c[0] + 6, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 0), 1, cv2.LINE_AA)


class LiveGraph:
    COLORS = {
        "Palm":  (0, 200, 255),
        "Pinch": (120, 255, 120),
        "Snap":  (80, 80, 255),
        "Reach": (255, 160, 60),
    }

    def __init__(self, n=150):
        self.n = n
        self.series = {k: deque([0.0] * n, maxlen=n) for k in self.COLORS}

    def push(self, name, value):
        self.series[name].append(float(np.clip(value, 0.0, 1.0)))

    def draw(self, frame, x, y, w, h):
        H, W = frame.shape[:2]
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)
        roi = frame[y:y + h, x:x + w]
        frame[y:y + h, x:x + w] = (roi * 0.30).astype(np.uint8)
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (110, 110, 110), 1)
        cv2.line(frame, (x, y + h // 2), (x + w - 1, y + h // 2), (70, 70, 70), 1)
        top = 16
        for k, (name, col) in enumerate(self.COLORS.items()):
            vals = self.series[name]
            pts = np.array([[x + int(i * (w - 1) / (self.n - 1)),
                             y + h - 4 - int(v * (h - top - 8))]
                            for i, v in enumerate(vals)], np.int32)
            cv2.polylines(frame, [pts], False, col, 2, cv2.LINE_AA)
            cv2.putText(frame, name, (x + 6 + k * 62, y + 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, col, 1, cv2.LINE_AA)


def draw_hud(frame, exposure, shown_name, active_name, hover_text, face_text, swap, snaps):
    h, w = frame.shape[:2]
    frame[0:88] = (frame[0:88] * 0.45).astype(np.uint8)          # readable text strip (top)
    frame[h - 56:h, 0:260] = (frame[h - 56:h, 0:260] * 0.45).astype(np.uint8)   # (bottom-left)
    cv2.putText(frame, "Touch a node with your index fingertip  |  q quit  m mesh  g graph  n numbers  c clear  f swap",
                (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    label = f"Filter: {active_name}" if active_name else "Filter: none"
    cv2.putText(frame, label, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2, cv2.LINE_AA)
    if hover_text:
        cv2.putText(frame, hover_text, (14, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 140, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Snaps: {snaps}", (w - 130, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 255), 2, cv2.LINE_AA)

    bx, by, bw, bh = 14, h - 34, 200, 14
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (40, 40, 40), -1)
    fill = int((exposure + 1) / 2.0 * bw)
    cv2.rectangle(frame, (bx, by), (bx + fill, by + bh),
                  (80, 200, 80) if exposure >= -0.01 else (200, 90, 90), -1)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (120, 120, 120), 1)
    cv2.putText(frame, f"Exposure {exposure:+.2f}   {face_text}{' (swapped)' if swap else ''}",
                (bx, by - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════════════
def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading hand model (~8 MB, one time) ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Saved to", MODEL_PATH)


def main():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    ensure_model()
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the camera. Check System Settings > Privacy & Security > Camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    snaps = [SnapDetector(), SnapDetector()]
    selector = NodeSelector()
    graph = LiveGraph()
    bursts = []
    snap_count = 0

    exposure = 0.0
    palm_smooth = 1.0
    active_node = None       # node whose filter is switched on
    shown_node = None        # node whose filter is currently drawn (fades out after switch-off)
    strength = 0.0

    show_mesh, show_graph, show_numbers, swap = True, True, False, False
    last_ts = 0

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, raw = cap.read()
            if not ok:
                break
            raw = cv2.flip(raw, 1)
            h, w = raw.shape[:2]
            now = time.time()
            ts = max(int(now * 1000), last_ts + 1)
            last_ts = ts

            rgb = np.ascontiguousarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            hands = []
            for i, lms in enumerate(res.hand_landmarks):
                label = res.handedness[i][0].category_name
                pts = [(l.x * w, l.y * h) for l in lms]
                hands.append({"lms": lms, "label": label, "pts": pts,
                              "scale": max(dist(pts[0], pts[9]), 1.0)})

            # ── flip -> exposure ────────────────────────────────────────────
            face_text = ""
            if hands:
                ratio = palm_ratio(hands[0]["lms"], hands[0]["label"], w, h, swap)
                face_text = "palm" if ratio > 0.66 else ("knuckles" if ratio < 0.34 else "turning")
            else:
                ratio = 1.0
            palm_smooth = lerp(palm_smooth, ratio, PALM_FADE)
            exposure = lerp(exposure, lerp(-1.0, 0.0, palm_smooth), EXPOSURE_FADE)

            # ── snap ────────────────────────────────────────────────────────
            for i, hd in enumerate(hands[:2]):
                if snaps[i].check(hd["pts"], hd["scale"], now):
                    mid = ((hd["pts"][4][0] + hd["pts"][12][0]) / 2,
                           (hd["pts"][4][1] + hd["pts"][12][1]) / 2)
                    bursts.append(RayBurst(mid, now))
                    snap_count += 1

            # ── node touch ──────────────────────────────────────────────────
            touch = find_touch(hands) if hands else None
            event = selector.update(touch, now)
            hover_node = touch[1] if touch and touch[0] < HOVER_RADIUS else None
            if event:
                node, node_xy = event
                name, fn, kind = FEATURES[node]
                if kind == "rays":
                    bursts.append(RayBurst(node_xy, now))
                else:
                    active_node = None if active_node == node else node
            if active_node is not None:
                shown_node = active_node
            strength = lerp(strength, 1.0 if active_node is not None else 0.0, FILTER_FADE)

            # ── compose picture ─────────────────────────────────────────────
            frame = apply_exposure(raw, exposure)
            if strength > 0.02 and shown_node is not None:
                filtered = FEATURES[shown_node][1](frame)
                frame = cv2.addWeighted(filtered, strength, frame, 1 - strength, 0)
            else:
                frame = frame.copy()

            if show_mesh:
                for hd in hands:
                    draw_hand_mesh(frame, hd["pts"])
            for hd in hands:
                draw_nodes(frame, hd["pts"], None, None, show_numbers, now)
            # highlight active / hover node on the hand it belongs to
            if touch is not None:
                if hover_node is not None:
                    cv2.circle(frame, (int(touch[3][0]), int(touch[3][1])), 11, (60, 140, 255), 2, cv2.LINE_AA)
                    cv2.line(frame, (int(touch[2][0]), int(touch[2][1])),
                             (int(touch[3][0]), int(touch[3][1])), (60, 140, 255), 1, cv2.LINE_AA)
                cv2.circle(frame, (int(touch[2][0]), int(touch[2][1])), 8, (0, 215, 255), 2, cv2.LINE_AA)
            if active_node is not None:
                for hd in hands:
                    x, y = hd["pts"][active_node]
                    pulse = 0.5 + 0.5 * math.sin(now * 8)
                    cv2.circle(frame, (int(x), int(y)), int(10 + 4 * pulse), (0, 215, 255), 2, cv2.LINE_AA)

            bursts = [b for b in bursts if b.draw(frame, now)]

            # ── graph ───────────────────────────────────────────────────────
            if hands:
                p = hands[0]
                graph.push("Palm", palm_smooth)
                graph.push("Pinch", dist(p["pts"][4], p["pts"][8]) / p["scale"] / 1.5)
                graph.push("Snap", dist(p["pts"][4], p["pts"][12]) / p["scale"] / 1.5)
                graph.push("Reach", (touch[0] / 1.5) if touch else 1.0)
            else:
                for k in graph.series:
                    graph.push(k, graph.series[k][-1])
            if show_graph:
                graph.draw(frame, w - 330, h - 150, 316, 136)

            active_name = FEATURES[active_node][0] if active_node is not None else None
            hover_text = (f"Near node {hover_node}: {NODE_NAMES[hover_node]} -> {FEATURES[hover_node][0]}"
                          if hover_node is not None else "")
            draw_hud(frame, exposure, shown_node, active_name, hover_text, face_text, swap, snap_count)

            cv2.imshow("Hand Nodal Tracker", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m"):
                show_mesh = not show_mesh
            elif key == ord("g"):
                show_graph = not show_graph
            elif key == ord("n"):
                show_numbers = not show_numbers
            elif key == ord("c"):
                active_node = None
            elif key == ord("f"):
                swap = not swap

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
