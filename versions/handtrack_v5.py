"""
Hand Looks v5  -  your hand's shape IS the control
==================================================
Every finger pattern, fingertip contact and hand movement has its own effect.

FINGER PATTERNS  (5 fingers on/off = 32 patterns per hand, press H in the app for the full list)
  all five fingers out ........ plain image, NO filter (neutral)
  closed fist ................. RIGHT: infrared    LEFT: x-ray
  only index finger out ....... RIGHT: low-poly mesh    LEFT: wire mesh
  ...and 30 more per hand. RIGHT hand = structure/geometry looks, LEFT hand = colour looks.
  Use both hands and the two looks stack.

COLLISIONS  (one fixed rule set - the picture is never changed by a collision, only drawn on)
  any fingertip (the POINTER) meeting any point of any hand (the TARGET) = one effect, chosen by
    which finger points (5 colours/spark styles)  x  where it lands (4 zones):
      TIP = ring + sparks | FINGER = double ring + streak | KNUCKLE = diamond | PALM = ripple + glow
    = 20 effects, shown live in the 5x4 collision grid on the left.
  3 stages: APPROACH (guide line) -> TOUCH (effect once) -> HOLD (pulsing ring after 0.6 s) -> RELEASE.
  Only fingers that ARRIVE trigger; resting/adjacent fingers and a closing fist stay quiet.
  Thumb+index pinch paints in the air (and keeps your current look while you pinch).

MOVEMENTS
  swipe left/right = slide-glitch   swipe up = flash   swipe down = dim
  shake = earthquake   circle = vortex   push/pull toward camera = zoom
  tilt hand sideways = hue spin   flip hand: knuckles to camera = negative, palm = normal (smooth)
  snap = red rays   clap = shockwave   crossed fingers = sparkle

TWO HANDS
  both hands in an "L" (thumb+index) = viewfinder frame   both index fingers = lightning beam
  both fists = power aura

KEYS  h gesture list | s skeleton | t trails | m mesh | g graph | k collision grid | d debug | c clear
      r tilt-hue on/off | f swap palm/back (flip) | x swap left/right hand | q quit

Needs only:  pip install mediapipe   (it already brings opencv + numpy)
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

# ── Tuning (all in hand sizes = wrist-to-middle-knuckle length unless noted) ─
MIN_TRACK_SCORE  = 0.65     # ignore hands the detector is unsure about
STABLE_S         = 0.15     # a finger pattern must hold this long before its look switches
FILTER_FADE_S    = 0.09     # cross-fade time between looks
FINGER_ON, FINGER_OFF = 1.20, 1.05   # tip/pip distance-to-wrist ratio: extended above ON, curled below OFF
THUMB_ON, THUMB_OFF   = 0.85, 0.70   # thumb-tip to index-knuckle distance
CONTACT_ON, CONTACT_OFF = 0.28, 0.40 # fingertips count as touching below ON, released above OFF
CONTACT_COOLDOWN = 0.45
LOW_FPS          = 22.0     # below this the looks run at half resolution

PINCH_ON, PINCH_OFF, PAINT_DECAY = 0.22, 0.34, 1
PINCH_LOCK_S = 5.0          # a pinch keeps the current look for at most this long
SNAP_COOLDOWN, RAY_DURATION, RAY_FADE_START, NUM_RAYS, RAY_MAX_LEN = 0.6, 0.45, 0.20, 18, 300

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
FINGER_COLORS = ((60, 60, 255), (0, 215, 255), (80, 230, 80), (255, 220, 60), (255, 80, 220))   # BGR
TIPS = (4, 8, 12, 16, 20)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def lerp(a, b, t):
    return a + (b - a) * t


def _ip(p):
    return int(p[0]), int(p[1])


# ═════════════════════════════════════════════════════════════════════════════
#  FILTERS (reused)
# ═════════════════════════════════════════════════════════════════════════════
def _soft_blur(f, sigma, div=4):
    """Gaussian blur computed at reduced size - looks the same, far cheaper."""
    h, w = f.shape[:2]
    s = cv2.resize(f, (max(1, w // div), max(1, h // div)), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(s, (0, 0), max(0.5, sigma / div))
    return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)


def f_negative(f):
    return cv2.bitwise_not(f)


def f_sepia(f):
    k = np.array([[0.131, 0.534, 0.272],
                  [0.168, 0.686, 0.349],
                  [0.189, 0.769, 0.393]], dtype=np.float32)
    return cv2.transform(f, k)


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
    return cv2.applyColorMap(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)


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
    edges = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 7)
    return cv2.bitwise_and(color, color, mask=edges)


_cache = {}


def f_lowpoly(f, cols=30):
    h, w = f.shape[:2]
    cell = w / cols
    rows = int(math.ceil(h / cell))
    small = cv2.resize(f, (cols + 1, rows + 1), interpolation=cv2.INTER_AREA).astype(np.int32)
    key = ("lp", w, h, cols)
    if key not in _cache:
        _cache[key] = ([int(round(c * cell)) for c in range(cols + 1)],
                       [int(round(r * cell)) for r in range(rows + 1)])
    xs, ys = _cache[key]
    out = np.empty_like(f)
    for r in range(rows):
        for c in range(cols):
            x0, x1, y0, y1 = xs[c], xs[c + 1], ys[r], ys[r + 1]
            a, b, d, e = small[r, c], small[r, c + 1], small[r + 1, c], small[r + 1, c + 1]
            cv2.fillConvexPoly(out, np.array([(x0, y0), (x1, y0), (x0, y1)], np.int32),
                               ((a + b + d) // 3).tolist())
            cv2.fillConvexPoly(out, np.array([(x1, y0), (x1, y1), (x0, y1)], np.int32),
                               ((b + d + e) // 3).tolist())
    return out


def f_hue(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + 60) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def f_mirror(f):
    w2 = f.shape[1] // 2
    out = f.copy()
    out[:, f.shape[1] - w2:] = f[:, :w2][:, ::-1]
    return out


def f_sketch(f):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    blur = _soft_blur(255 - g, 12, div=2)
    return cv2.cvtColor(cv2.divide(g, 255 - blur, scale=256), cv2.COLOR_GRAY2BGR)


def f_night(f):
    g = cv2.convertScaleAbs(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), alpha=1.5, beta=10)
    g = cv2.add(g, np.random.randint(0, 28, g.shape, dtype=np.uint8))
    return cv2.merge([g >> 3, g, g >> 3])


def f_vignette(f):
    h, w = f.shape[:2]
    key = ("vig", w, h)
    if key not in _cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        _cache[key] = np.clip(1.15 - r ** 2 * 0.75, 0.05, 1.0)[..., None]
    return (f.astype(np.float32) * _cache[key]).astype(np.uint8)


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


# ═════════════════════════════════════════════════════════════════════════════
#  FLIP -> EXPOSURE
# ═════════════════════════════════════════════════════════════════════════════
def palm_ratio(lms, label, w, h, swap=False):
    """0.0 = knuckles to camera, 1.0 = palm to camera, smooth in between."""
    p0, p5, p17 = lms[0], lms[5], lms[17]
    v1 = np.array([(p5.x - p0.x) * w, (p5.y - p0.y) * h, (p5.z - p0.z) * w])
    v2 = np.array([(p17.x - p0.x) * w, (p17.y - p0.y) * h, (p17.z - p0.z) * w])
    n = np.cross(v1, v2)
    norm = np.linalg.norm(n)
    if norm < 1e-6:
        return 0.5
    nz = n[2] / norm
    if (label == "Left") != swap:
        nz = -nz
    return float(np.clip(0.5 + 0.5 * nz / 0.8, 0.0, 1.0))


def build_lut(val):
    x = np.arange(256, dtype=np.float32)
    t = float(np.clip(-val, 0.0, 1.0))
    if t == 0.0:
        return np.arange(256, dtype=np.uint8)
    lut = lerp(x * (1.0 - 0.45 * t), 255.0 - x, t * t)
    return np.clip(lut, 0, 255).astype(np.uint8)


def apply_exposure(frame, val):
    if val > -0.005:
        return frame
    return cv2.LUT(frame, build_lut(val))


# ═════════════════════════════════════════════════════════════════════════════
#  SMOOTHING + HAND BUILDING
# ═════════════════════════════════════════════════════════════════════════════
class LM:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = float(x), float(y), float(z)


class VecOneEuro:
    """One-Euro filter on a whole array: strong smoothing at rest, almost none when moving fast."""

    def __init__(self, min_cutoff=1.2, beta=6.0, dcutoff=1.0):
        self.min_cutoff, self.beta, self.dcutoff = min_cutoff, beta, dcutoff
        self.x = None
        self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, dt):
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return self.x.copy()
        dx = (x - self.x) / dt
        self.dx = self.dx + self._alpha(self.dcutoff, dt) * (dx - self.dx)
        a = self._alpha(self.min_cutoff + self.beta * np.abs(self.dx), dt)
        self.x = self.x + a * (x - self.x)
        return self.x.copy()


class HandSmoother:
    """Keeps one filter per physical hand (matched by wrist position) so hands never swap or jump."""

    def __init__(self):
        self.slots = []
        self.next_id = 0

    def smooth(self, arrays, now):
        used, out = set(), []
        for arr in arrays:
            best, bd = None, 0.25
            for si, s in enumerate(self.slots):
                if si in used:
                    continue
                d = float(np.linalg.norm(s["wrist"] - arr[0, :2]))
                if d < bd:
                    best, bd = si, d
            if best is None:
                self.slots.append({"id": self.next_id, "filt": VecOneEuro(), "t": None,
                                   "wrist": arr[0, :2].copy(), "seen": now})
                self.next_id += 1
                best = len(self.slots) - 1
            used.add(best)
            s = self.slots[best]
            dt = 1 / 30.0 if s["t"] is None else float(np.clip(now - s["t"], 1e-3, 0.2))
            sm = s["filt"](arr.astype(np.float32), dt)
            s["t"], s["seen"], s["wrist"] = now, now, sm[0, :2].copy()
            out.append((s["id"], sm))
        self.slots = [s for s in self.slots if now - s["seen"] < 0.3]
        return out


def build_hands(raw_lms, labels, scores, w, h, smoother, now):
    """MediaPipe landmarks -> smoothed hand dicts with stable ids."""
    arrs, keep = [], []
    for i, lms in enumerate(raw_lms):
        if scores[i] < MIN_TRACK_SCORE:
            continue
        arrs.append(np.array([(l.x, l.y, l.z) for l in lms], np.float32))
        keep.append(i)
    hands = []
    for (sid, a), i in zip(smoother.smooth(arrs, now), keep):
        pts = [(float(x * w), float(y * h)) for x, y, _ in a]
        hands.append({"id": sid, "lms": [LM(*row) for row in a], "label": labels[i], "pts": pts,
                      "scale": max(dist(pts[0], pts[9]), 1.0), "score": float(scores[i])})
    hands.sort(key=lambda d: d["id"])
    return hands


def classify_pose(pts):
    """FIST / OPEN / PEACE / POINT / OTHER from fingertip-vs-knuckle distance to the wrist."""
    wrist = pts[0]
    ext = [dist(pts[tip], wrist) > dist(pts[pip], wrist) * 1.12
           for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]
    i, m, r, p = ext
    n = sum(ext)
    if n == 0:
        return "FIST"
    if n == 4:
        return "OPEN"
    if i and m and not r and not p:
        return "PEACE"
    if i and not (m or r or p):
        return "POINT"
    return "OTHER"


class HoldGesture:
    """Fires once after a pose has been held for `hold` seconds; progress feeds the HUD ring."""

    def __init__(self, hold):
        self.hold = hold
        self.t0 = None
        self.latched = False

    def update(self, active, now):
        if not active:
            self.t0, self.latched = None, False
            return False, 0.0
        if self.t0 is None:
            self.t0 = now
        prog = min((now - self.t0) / self.hold, 1.0)
        if prog >= 1.0 and not self.latched:
            self.latched = True
            return True, 1.0
        return False, (1.0 if self.latched else prog)


# ═════════════════════════════════════════════════════════════════════════════
#  SNAP + RAYS
# ═════════════════════════════════════════════════════════════════════════════
class SnapDetector:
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
        alpha = 1.0 if elapsed < RAY_FADE_START else \
            1.0 - (elapsed - RAY_FADE_START) / (RAY_DURATION - RAY_FADE_START)
        ox, oy = self.origin
        overlay = frame.copy()
        grow = min(elapsed / 0.06, 1.0)
        for i, a in enumerate(self.angles):
            length = self.lengths[i] * grow
            ex, ey = int(ox + math.cos(a) * length), int(oy + math.sin(a) * length)
            wd = int(self.widths[i])
            cv2.line(overlay, (ox, oy), (ex, ey), (30, 60, 255), wd + 2, cv2.LINE_AA)
            cv2.line(overlay, (ox, oy), (ex, ey), (200, 220, 255), max(1, wd - 1), cv2.LINE_AA)
            if self.forks[i]:
                p = self.fork_params[i]
                ff = 0.4 + 0.35 * p[0]
                fx, fy = int(ox + math.cos(a) * length * ff), int(oy + math.sin(a) * length * ff)
                fa, fl = a + (p[1] - 0.5), length * (0.2 + 0.25 * p[2])
                cv2.line(overlay, (fx, fy), (int(fx + math.cos(fa) * fl), int(fy + math.sin(fa) * fl)),
                         (0, 80, 255), 1, cv2.LINE_AA)
        r = int(12 * min(elapsed / 0.05, 1.0))
        cv2.circle(overlay, (ox, oy), r + 6, (0, 20, 180), -1, cv2.LINE_AA)
        cv2.circle(overlay, (ox, oy), r, (180, 200, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        return True


# ═════════════════════════════════════════════════════════════════════════════
#  AIR PAINTING
# ═════════════════════════════════════════════════════════════════════════════
def hue_to_bgr(hue):
    px = cv2.cvtColor(np.uint8([[[int(hue) % 180, 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(px[0]), int(px[1]), int(px[2])


class Painter:
    def __init__(self):
        self.canvas = None
        self.pen = {}          # hand index -> {"on": bool, "pt": (x, y) or None}
        self.hue = 0.0
        self.has_ink = False

    def clear(self):
        if self.canvas is not None:
            self.canvas[:] = 0
        self.has_ink = False
        self.pen = {}

    def update(self, hands, shape, enabled):
        h, w = shape[:2]
        if self.canvas is None or self.canvas.shape[:2] != (h, w):
            self.canvas = np.zeros((h, w, 3), np.uint8)
        cursors = []
        if self.has_ink:
            cv2.subtract(self.canvas, (PAINT_DECAY,) * 3 + (0,), dst=self.canvas)
        if not enabled:
            self.pen = {}
            return cursors
        self.hue = (self.hue + 2.0) % 180
        color = hue_to_bgr(self.hue)
        for i, hd in enumerate(hands):
            pts, scale = hd["pts"], hd["scale"]
            ratio = dist(pts[4], pts[8]) / scale
            if not any(hd["ext"][1:]) and dist(pts[8], pts[0]) / scale < 1.05:
                ratio = 9.0                                  # a fist is not a pinch - no ink
            st = self.pen.setdefault(i, {"on": False, "pt": None})
            if st["on"] and ratio > PINCH_OFF:
                st["on"], st["pt"] = False, None
            elif not st["on"] and ratio < PINCH_ON:
                st["on"], st["pt"] = True, None
            mid = ((pts[4][0] + pts[8][0]) / 2, (pts[4][1] + pts[8][1]) / 2)
            cursors.append((mid, st["on"], color))
            if st["on"]:
                prev = st["pt"]
                cur = mid if prev is None else (lerp(prev[0], mid[0], 0.6), lerp(prev[1], mid[1], 0.6))
                if prev is not None:
                    a, b = (int(prev[0]), int(prev[1])), (int(cur[0]), int(cur[1]))
                    dim = tuple(int(c * 0.5) for c in color)
                    cv2.line(self.canvas, a, b, dim, 9, cv2.LINE_AA)
                    cv2.line(self.canvas, a, b, color, 4, cv2.LINE_AA)
                    cv2.line(self.canvas, a, b, (255, 255, 255), 1, cv2.LINE_AA)
                    self.has_ink = True
                st["pt"] = cur
        return cursors

    def render(self, frame):
        if not self.has_ink or self.canvas is None:
            return
        if not self.canvas.any():
            self.has_ink = False
            return
        glow = _soft_blur(self.canvas, 12, div=4)
        cv2.add(frame, self.canvas, dst=frame)
        cv2.add(frame, glow, dst=frame)


# ═════════════════════════════════════════════════════════════════════════════
#  PARTICLES
# ═════════════════════════════════════════════════════════════════════════════
class Particles:
    def __init__(self, cap=900):
        self.cap = cap
        self.pos = np.zeros((cap, 2), np.float32)
        self.vel = np.zeros((cap, 2), np.float32)
        self.life = np.zeros(cap, np.float32)
        self.maxlife = np.ones(cap, np.float32)
        self.n = 0
        self.rng = np.random.default_rng()

    def clear(self):
        self.n = 0

    def emit(self, xy, count, speed_lo, speed_hi, life_lo, life_hi, base_vel=(0.0, 0.0)):
        count = int(min(count, self.cap - self.n))
        if count <= 0:
            return
        a = self.rng.uniform(0, 2 * math.pi, count)
        sp = self.rng.uniform(speed_lo, speed_hi, count)
        s = slice(self.n, self.n + count)
        self.pos[s] = (xy[0], xy[1])
        self.vel[s, 0] = np.cos(a) * sp + base_vel[0]
        self.vel[s, 1] = np.sin(a) * sp + base_vel[1]
        self.maxlife[s] = self.rng.uniform(life_lo, life_hi, count)
        self.life[s] = self.maxlife[s]
        self.n += count

    def update(self, dt, attractor=None, gravity=140.0):
        if self.n == 0:
            return
        n = self.n
        self.life[:n] -= dt
        if attractor is not None:
            acc = (np.array(attractor, np.float32) - self.pos[:n]) * 2.2
            # a little sideways push turns the pull into an orbit
            acc += np.stack([-(self.pos[:n, 1] - attractor[1]), self.pos[:n, 0] - attractor[0]], 1) * 1.1
            self.vel[:n] += acc * dt
            self.vel[:n] *= (1.0 - 1.4 * dt)
        else:
            self.vel[:n, 1] += gravity * dt
            self.vel[:n] *= (1.0 - 0.8 * dt)
        self.pos[:n] += self.vel[:n] * dt
        idx = np.nonzero(self.life[:n] > 0)[0]
        k = len(idx)
        if k < n:
            self.pos[:k], self.vel[:k] = self.pos[idx], self.vel[idx]
            self.life[:k], self.maxlife[:k] = self.life[idx], self.maxlife[idx]
            self.n = k

    def draw(self, frame):
        if self.n == 0:
            return
        h, w = frame.shape[:2]
        n = self.n
        p = self.pos[:n].astype(np.int32)
        f = np.clip(self.life[:n] / self.maxlife[:n], 0, 1)
        inb = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        if not inb.any():
            return
        r = 255 * np.minimum(1.0, f * 2.0)
        g = 255 * np.clip(f * 1.6 - 0.15, 0, 1)
        b = 255 * np.clip((f - 0.7) * 3.3, 0, 1)
        col = np.stack([b, g, r], 1).astype(np.uint8)
        layer = np.zeros_like(frame)
        layer[p[inb, 1], p[inb, 0]] = col[inb]
        layer = cv2.dilate(layer, np.ones((3, 3), np.uint8))
        glow = _soft_blur(layer, 10, div=4)
        cv2.add(frame, layer, dst=frame)
        cv2.add(frame, glow, dst=frame)


# ═════════════════════════════════════════════════════════════════════════════
#  ENERGY BEAM
# ═════════════════════════════════════════════════════════════════════════════
def palm_center(pts):
    idx = (0, 5, 9, 13, 17)
    return (sum(pts[i][0] for i in idx) / 5.0, sum(pts[i][1] for i in idx) / 5.0)


def beam_anchors(hands):
    if len(hands) >= 2:
        return palm_center(hands[0]["pts"]), palm_center(hands[1]["pts"])
    if len(hands) == 1:
        return hands[0]["pts"][4], hands[0]["pts"][8]
    return None


def draw_beam(frame, a, b, power, rng):
    length = dist(a, b)
    if power < 0.03 or length < 8:
        return
    n = max(4, int(length / 14))
    t = np.linspace(0, 1, n + 1)
    xs, ys = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
    nx, ny = -(b[1] - a[1]) / length, (b[0] - a[0]) / length
    amp = min(34.0, 0.14 * length) * (0.4 + 0.6 * power)
    off = rng.normal(0, 1, n + 1) * amp
    off[0] = off[-1] = 0
    pts = np.stack([xs + nx * off, ys + ny * off], 1).astype(np.int32)
    layer = np.zeros_like(frame)
    cv2.polylines(layer, [pts], False, (255, 90, 30), int(3 + 7 * power), cv2.LINE_AA)
    cv2.polylines(layer, [pts], False, (255, 220, 120), int(2 + 3 * power), cv2.LINE_AA)
    cv2.polylines(layer, [pts], False, (255, 255, 255), 1, cv2.LINE_AA)
    k = int(rng.integers(1, n))                                   # one random side branch
    bx = (int(pts[k][0] + nx * amp * 2.5), int(pts[k][1] + ny * amp * 2.5 * rng.choice([-1, 1])))
    cv2.line(layer, (int(pts[k][0]), int(pts[k][1])), bx, (255, 160, 90), 2, cv2.LINE_AA)
    layer = cv2.convertScaleAbs(layer, alpha=0.35 + 0.65 * power)
    glow = _soft_blur(layer, 18, div=4)
    cv2.add(frame, glow, dst=frame)
    cv2.add(frame, layer, dst=frame)
    for e in (a, b):
        cv2.circle(frame, (int(e[0]), int(e[1])), int(5 + 9 * power), (255, 210, 130), -1, cv2.LINE_AA)
        cv2.circle(frame, (int(e[0]), int(e[1])), int(2 + 4 * power), (255, 255, 255), -1, cv2.LINE_AA)


# ═════════════════════════════════════════════════════════════════════════════
#  MESH, NODES, GRAPH
# ═════════════════════════════════════════════════════════════════════════════
def draw_hand_mesh(frame, pts, alpha=0.38):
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
        cx, cy = int(np.clip(poly[:, 0].mean(), 0, w - 1)), int(np.clip(poly[:, 1].mean(), 0, h - 1))
        cv2.fillConvexPoly(overlay, poly, tuple(int(c) for c in frame[cy, cx]))
        polys.append(poly)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.polylines(frame, polys, True, (230, 255, 130), 1, cv2.LINE_AA)


def draw_nodes(frame, pts, show_numbers):
    for a, b in CONNECTIONS:
        cv2.line(frame, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])),
                 (255, 255, 255), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        c = (int(x), int(y))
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
        "Power": (255, 255, 120),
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
        frame[y:y + h, x:x + w] = (frame[y:y + h, x:x + w] * 0.30).astype(np.uint8)
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (110, 110, 110), 1)
        cv2.line(frame, (x, y + h // 2), (x + w - 1, y + h // 2), (70, 70, 70), 1)
        for k, (name, col) in enumerate(self.COLORS.items()):
            pts = np.array([[x + int(i * (w - 1) / (self.n - 1)), y + h - 4 - int(v * (h - 24))]
                            for i, v in enumerate(self.series[name])], np.int32)
            cv2.polylines(frame, [pts], False, col, 2, cv2.LINE_AA)
            cv2.putText(frame, name, (x + 6 + k * 60, y + 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, col, 1, cv2.LINE_AA)


# ═════════════════════════════════════════════════════════════════════════════
#  NEW LOOKS  (BGR uint8 in, BGR uint8 out)  - animated ones read CTX
# ═════════════════════════════════════════════════════════════════════════════
CTX = {"t": 0.0, "c": (0.5, 0.5)}      # animation time + effect centre (normalised), set every frame
_state = {}


def _cm(name):
    return getattr(cv2, "COLORMAP_" + name, cv2.COLORMAP_JET)


def _cmap(name):
    code = _cm(name)

    def fx(f):
        return cv2.applyColorMap(cv2.equalizeHist(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)), code)
    return fx


def _duotone(dark, light):
    t = np.linspace(0, 1, 256, dtype=np.float32)[:, None]
    lut = (np.array(dark, np.float32) * (1 - t) + np.array(light, np.float32) * t)
    lut = np.ascontiguousarray(lut.astype(np.uint8).reshape(256, 1, 3))

    def fx(f):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        return cv2.LUT(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), lut)
    return fx


def fx_xray(f):
    inv = cv2.convertScaleAbs(255 - cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), alpha=1.3, beta=-30)
    return cv2.merge([inv, cv2.convertScaleAbs(inv, alpha=0.8), cv2.convertScaleAbs(inv, alpha=0.35)])


def fx_ice(f):
    return _duotone((90, 40, 10), (255, 245, 230))(f)


def fx_blueprint(f):
    h, w = f.shape[:2]
    g = cv2.cvtColor(cv2.resize(f, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 50, 130)
    e = cv2.resize(e, (w, h), interpolation=cv2.INTER_NEAREST)
    out = np.full_like(f, (110, 50, 10))
    step = max(12, w // 24)
    out[::step, :] = (150, 80, 30)
    out[:, ::step] = (150, 80, 30)
    out[e > 0] = (255, 240, 220)
    return out


def fx_wiremesh(f, cols=26):
    h, w = f.shape[:2]
    out = cv2.convertScaleAbs(f_lowpoly(f, cols), alpha=0.55)
    cell = w / float(cols)
    rows = int(math.ceil(h / cell))
    col = (255, 240, 120)
    for c in range(cols + 1):
        x = int(round(c * cell)); cv2.line(out, (x, 0), (x, h), col, 1)
    for r in range(rows + 1):
        y = int(round(r * cell)); cv2.line(out, (0, y), (w, y), col, 1)
    for r in range(rows):
        for c in range(cols):
            cv2.line(out, (int(c * cell), int(r * cell)), (int((c + 1) * cell), int((r + 1) * cell)), col, 1)
    return out


def fx_matrix(f):
    out = _duotone((0, 12, 0), (80, 255, 90))(f)
    out[::3] = (out[::3] * 0.7).astype(np.uint8)
    return out


def fx_halftone(f, period=10):
    h, w = f.shape[:2]
    key = ("ht", w, h, period)
    if key not in _cache:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = (xx + yy) * 0.7071, (xx - yy) * 0.7071
        _cache[key] = ((np.cos(2 * np.pi * u / period) + np.cos(2 * np.pi * v / period)) * 0.25 + 0.5).astype(np.float32)
    mask = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0) > _cache[key]
    paper = cv2.convertScaleAbs(_soft_blur(f, period * 1.5, div=4), alpha=1.25, beta=15)
    return np.where(mask[..., None], paper, np.uint8(14))


def _kaleido(n):
    def fx(f):
        h, w = f.shape[:2]
        key = ("kal", w, h, n)
        if key not in _cache:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx, cy = w / 2.0, h / 2.0
            dx, dy = xx - cx, yy - cy
            r, th = np.hypot(dx, dy), np.arctan2(dy, dx)
            seg = 2 * np.pi / n
            th = np.abs((th % seg) - seg / 2)
            _cache[key] = ((cx + r * np.cos(th)).astype(np.float32), (cy + r * np.sin(th)).astype(np.float32))
        mx, my = _cache[key]
        return cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return fx


def _warp(f, mapper, div=4):
    """Remap with a map computed on a coarse grid and scaled up - cheap and smooth."""
    h, w = f.shape[:2]
    cw, ch = max(2, w // div), max(2, h // div)
    key = ("cg", cw, ch)
    if key not in _cache:
        gx, gy = np.meshgrid(np.linspace(0, 1, cw, dtype=np.float32), np.linspace(0, 1, ch, dtype=np.float32))
        _cache[key] = (gx, gy)
    ux, uy = _cache[key]
    sx, sy = mapper(ux, uy, w / float(h))
    mx = cv2.resize((sx * (w - 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    my = cv2.resize((sy * (h - 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _swirl(strength):
    def mapper(ux, uy, a):
        cx, cy = CTX["c"]
        dx, dy = (ux - cx) * a, uy - cy
        r = np.hypot(dx, dy)
        th = np.arctan2(dy, dx) + strength * np.exp(-(r / 0.35) ** 2)
        return cx + r * np.cos(th) / a, cy + r * np.sin(th)
    return lambda f: _warp(f, mapper)


def fx_fisheye(f):
    def mapper(ux, uy, a):
        cx, cy = CTX["c"]
        dx, dy = (ux - cx) * a, uy - cy
        r = np.hypot(dx, dy)
        k = 1.0 - 0.55 * np.exp(-(r / 0.30) ** 2)
        return cx + dx * k / a, cy + dy * k
    return _warp(f, mapper)


def fx_wave(f):
    t = CTX["t"]

    def mapper(ux, uy, a):
        return (ux + 0.012 * np.sin(2 * np.pi * (uy * 7 + t * 1.6)),
                uy + 0.012 * np.cos(2 * np.pi * (ux * 7 + t * 1.3)))
    return _warp(f, mapper)


def fx_zoomblur(f):
    h, w = f.shape[:2]
    cx, cy = CTX["c"][0] * w, CTX["c"][1] * h
    acc = f.astype(np.uint16)
    for s in (1.03, 1.06, 1.09):
        acc += cv2.warpAffine(f, cv2.getRotationMatrix2D((cx, cy), 0, s), (w, h), borderMode=cv2.BORDER_REFLECT)
    return (acc // 4).astype(np.uint8)


def fx_chroma(f):
    out = f.copy()
    out[:, :, 2] = np.roll(f[:, :, 2], 7, axis=1)
    out[:, :, 0] = np.roll(f[:, :, 0], -7, axis=1)
    return cv2.convertScaleAbs(out, alpha=1.08, beta=-6)


def fx_vhs(f):
    h, w = f.shape[:2]
    t = CTX["t"]
    out = f.copy()
    out[:, :, 2] = np.roll(f[:, :, 2], 5, axis=1)
    for k in range(3):
        y = int((t * 80 + k * h / 3) % h)
        hh = max(2, int(h * 0.04))
        out[y:y + hh] = np.roll(out[y:y + hh], int(20 * math.sin(t * 9 + k)), axis=1)
    out[::3] = (out[::3] * 0.85).astype(np.uint8)
    noise = np.random.randint(0, 20, (h, w), dtype=np.uint8)
    return cv2.add(out, cv2.merge([noise, noise, noise]))


def fx_crt(f):
    out = f.copy()
    out[1::2] = (out[1::2] * 0.55).astype(np.uint8)
    out[:, :, 1] = cv2.add(out[:, :, 1], 12)
    return f_vignette(out)


def fx_posterize(f):
    return cv2.convertScaleAbs((f // 51) * 51, alpha=1.15, beta=6)


def fx_comic(f):
    return cv2.addWeighted(f_cartoon(f), 0.65, fx_halftone(f, 8), 0.35, 0)


def fx_echo(f):
    prev = _state.get("echo")
    out = f if (prev is None or prev.shape != f.shape) else cv2.addWeighted(f, 0.45, prev, 0.55, 0)
    _state["echo"] = out
    return out


def fx_tilt(f):
    h, w = f.shape[:2]
    key = ("ts", w, h)
    if key not in _cache:
        yy = np.linspace(-1, 1, h, dtype=np.float32)
        _cache[key] = np.clip((np.abs(yy) - 0.25) / 0.5, 0, 1)[:, None, None]
    m = _cache[key]
    return (f.astype(np.float32) * (1 - m) + _soft_blur(f, 14, div=4).astype(np.float32) * m).astype(np.uint8)


def fx_isolate(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 90)
    out = cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out[m] = f[m]
    return out


def fx_dream(f):
    out = cv2.addWeighted(f, 0.55, _soft_blur(f, 18, div=4), 0.65, 0)
    return cv2.add(cv2.convertScaleAbs(out, alpha=1.0, beta=12), (14, 0, 22, 0))


def fx_bw(f):
    g = cv2.convertScaleAbs(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), alpha=1.6, beta=-70)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def fx_film(f):
    return f_vignette(f_sepia(f))


def fx_vintage(f):
    return f_vignette(cv2.addWeighted(f_sepia(f), 0.8, f, 0.2, 0))


def rotate_hue(f, shift):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + int(shift)) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# ── one-shot screen effects fired by movements: fn(frame, p 0..1, direction) ──
def tx_slide(f, p, d):
    w = f.shape[1]
    sh = int(d * (1 - p) ** 2 * 0.25 * w)
    out = np.roll(f, sh, axis=1)
    out[:, :, 2] = np.roll(f[:, :, 2], int(sh * 1.3), axis=1)
    out[:, :, 0] = np.roll(f[:, :, 0], int(sh * 0.7), axis=1)
    return out


def tx_flash(f, p, d):
    return cv2.convertScaleAbs(f, alpha=1.0, beta=200 * (1 - p) ** 2)


def tx_dim(f, p, d):
    return cv2.convertScaleAbs(f, alpha=1.0 - 0.75 * (1 - p) ** 2)


def tx_quake(f, p, d):
    h, w = f.shape[:2]
    a = (1 - p) * 18
    M = np.float32([[1, 0, np.random.uniform(-a, a)], [0, 1, np.random.uniform(-a, a)]])
    out = cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    out[:, :, 2] = np.roll(out[:, :, 2], int(a * 0.5), axis=1)
    return out


def tx_vortex(f, p, d):
    return _swirl(d * 5.0 * math.sin(math.pi * p))(f)


def tx_zoom(f, p, d):
    h, w = f.shape[:2]
    s = 1.0 + d * 0.22 * math.sin(math.pi * p)
    return cv2.warpAffine(f, cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0, s), (w, h), borderMode=cv2.BORDER_REFLECT)


def tx_pop(f, p, d):
    return cv2.convertScaleAbs(f, alpha=1.0, beta=70 * (1 - p) ** 2)


TRANSIENTS = {"slide": tx_slide, "flash": tx_flash, "dim": tx_dim, "quake": tx_quake,
              "vortex": tx_vortex, "zoom": tx_zoom, "pop": tx_pop}


# ═════════════════════════════════════════════════════════════════════════════
#  LOOK TABLES  -  finger pattern (bitmask) -> effect
#  bit 0 thumb, bit 1 index, bit 2 middle, bit 3 ring, bit 4 pinky (1 = finger out)
#  31 = all five fingers out = plain image (None)
# ═════════════════════════════════════════════════════════════════════════════
def _hue(deg):
    return lambda f: rotate_hue(f, deg)


# RIGHT hand: structure / geometry / distortion looks
RIGHT_LOOKS = [
    ("Infrared",        _cmap("INFERNO")),                       # 0  fist
    ("Ghost echo",      fx_echo),                                # 1  T
    ("Mesh",            f_lowpoly),                              # 2  I
    ("Blueprint",       fx_blueprint),                           # 3  T I
    ("Posterize",       fx_posterize),                           # 4  M
    ("Sunset duo",      _duotone((110, 20, 70), (60, 160, 255))),# 5  T M
    ("Neon edges",      f_neon),                                 # 6  I M  (peace)
    ("Cartoon",         f_cartoon),                              # 7  T I M
    ("Sepia",           f_sepia),                                # 8  R
    ("Halftone",        fx_halftone),                            # 9  T R
    ("Pixelate",        f_pixelate),                             # 10 I R
    ("Kaleidoscope 4",  _kaleido(4)),                            # 11 T I R
    ("Fisheye",         fx_fisheye),                             # 12 M R
    ("Chromatic",       fx_chroma),                              # 13 T M R
    ("Zoom blur",       fx_zoomblur),                            # 14 I M R (three)
    ("Swirl",           _swirl(3.0)),                            # 15 T I M R
    ("Solarize",        f_solarize),                             # 16 P
    ("Wave ripple",     fx_wave),                                # 17 T P  (shaka)
    ("Glitch",          f_glitch),                               # 18 I P  (rock)
    ("VHS",             fx_vhs),                                 # 19 T I P (love)
    ("Night vision",    f_night),                                # 20 M P
    ("Emboss",          f_emboss),                               # 21 T M P
    ("Pencil sketch",   f_sketch),                               # 22 I M P
    ("Tilt-shift",      fx_tilt),                                # 23 T I M P
    ("CRT scanlines",   fx_crt),                                 # 24 R P
    ("Comic",           fx_comic),                               # 25 T R P
    ("Isolate red",     fx_isolate),                             # 26 I R P
    ("Mirror",          f_mirror),                               # 27 T I R P
    ("Dream glow",      fx_dream),                               # 28 M R P
    ("Hue spin",        f_hue),                                  # 29 T M R P
    ("Kaleidoscope 8",  _kaleido(8)),                            # 30 I M R P (four, no thumb)
    ("Neutral",         None),                                   # 31 all five = plain image
]

# LEFT hand: colour / grade looks
LEFT_LOOKS = [
    ("X-ray",           fx_xray),                                # 0  fist
    ("Ice",             fx_ice),                                 # 1  T
    ("Wire mesh",       fx_wiremesh),                            # 2  I
    ("Matrix green",    fx_matrix),                              # 3  T I
    ("Fire",            _cmap("HOT")),                           # 4  M
    ("Ocean",           _cmap("OCEAN")),                         # 5  T M
    ("Plasma",          _cmap("PLASMA")),                        # 6  I M
    ("Magma",           _cmap("MAGMA")),                         # 7  T I M
    ("Viridis",         _cmap("VIRIDIS")),                       # 8  R
    ("Twilight",        _cmap("TWILIGHT")),                      # 9  T R
    ("Turbo",           _cmap("TURBO")),                         # 10 I R
    ("Cool map",        _cmap("COOL")),                          # 11 T I R
    ("Bone",            _cmap("BONE")),                          # 12 M R
    ("Spring",          _cmap("SPRING")),                        # 13 T M R
    ("Autumn",          _cmap("AUTUMN")),                        # 14 I M R
    ("Pink",            _cmap("PINK")),                          # 15 T I M R
    ("Winter",          _cmap("WINTER")),                        # 16 P
    ("Aqua duo",        _duotone((60, 30, 0), (255, 255, 120))), # 17 T P
    ("Gold duo",        _duotone((10, 20, 40), (60, 200, 255))), # 18 I P
    ("Synthwave duo",   _duotone((140, 0, 90), (255, 255, 0))),  # 19 T I P
    ("Warm",            f_warm),                                 # 20 M P
    ("Cool tone",       f_cool),                                 # 21 T M P
    ("Film",            fx_film),                                # 22 I M P
    ("Negative",        f_negative),                             # 23 T I M P
    ("Rainbow",         _cmap("RAINBOW")),                       # 24 R P
    ("Cividis",         _cmap("CIVIDIS")),                       # 25 T R P
    ("Deep green",      _cmap("DEEPGREEN")),                     # 26 I R P
    ("HSV colours",     _cmap("HSV")),                           # 27 T I R P
    ("Rose duo",        _duotone((60, 10, 90), (240, 230, 255))),# 28 M R P
    ("Vintage",         fx_vintage),                             # 29 T M R P
    ("Hi-con B&W",      fx_bw),                                  # 30 I M R P
    ("Neutral",         None),                                   # 31 all five = plain image
]
assert len(RIGHT_LOOKS) == 32 and len(LEFT_LOOKS) == 32
assert RIGHT_LOOKS[31][1] is None and LEFT_LOOKS[31][1] is None


def mask_code(mask):
    return "".join(n[0].upper() if (mask >> i) & 1 else "-" for i, n in enumerate(FINGER_NAMES))


class LookStack:
    """Cross-fades between looks; at most one look per hand, fading in and out smoothly."""

    def __init__(self):
        self.level, self.want, self.fns, self.names = {}, [], {}, {}
        self.broken = {}

    def set(self, wanted):
        """wanted: list of (key, name, fn)."""
        self.want = [k for k, _, _ in wanted]
        for k, name, fn in wanted:
            self.fns[k], self.names[k] = fn, name

    def active_names(self):
        return [self.names[k] for k in self.want]

    def apply(self, frame, dt, quality=1.0):
        a = 1.0 - math.exp(-dt / FILTER_FADE_S)
        for k in set(self.level) | set(self.want):
            tgt = 1.0 if k in self.want else 0.0
            lv = lerp(self.level.get(k, 0.0), tgt, a)
            if tgt == 0.0 and lv < 0.02:
                self.level.pop(k, None)
                continue
            self.level[k] = lv
        order = sorted(self.level, key=lambda k: (self.want.index(k) + 1) if k in self.want else 0)
        todo = [(k, self.level[k]) for k in order if self.level[k] > 0.02 and time.time() - self.broken.get(k, -99.0) > 8.0]
        if not todo:
            return frame
        full = frame
        if quality < 1.0:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (max(8, int(w * quality)), max(8, int(h * quality))), interpolation=cv2.INTER_AREA)
        for k, s in todo:
            try:
                eff = self.fns[k](frame)
            except Exception as e:                      # never let one look crash the whole app
                if k not in self.broken:
                    print("look failed (skipped for 8 s):", self.names[k], "->", e)
                self.broken[k] = time.time()
                continue
            frame = eff if s > 0.98 else cv2.addWeighted(eff, s, frame, 1 - s, 0)
        if quality < 1.0:
            frame = cv2.resize(frame, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_LINEAR)
        return frame


# ═════════════════════════════════════════════════════════════════════════════
#  HAND ANALYSIS: finger states, stable pose, crossings, movement gestures
# ═════════════════════════════════════════════════════════════════════════════
def finger_ratios(pts, scale):
    """thumb: tip-to-index-knuckle in hand sizes.  other fingers: tip/pip distance to the wrist."""
    wr = pts[0]
    r = [dist(pts[4], pts[5]) / scale]
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        r.append(dist(pts[tip], wr) / max(dist(pts[pip], wr), 1.0))
    return r


def extension_amount(ratios):
    """0 = fully curled .. 1 = fully out, for the HUD bars."""
    out = [float(np.clip((ratios[0] - 0.4) / 0.7, 0, 1))]
    out += [float(np.clip((r - 0.7) / 0.7, 0, 1)) for r in ratios[1:]]
    return out


class HandState:
    def __init__(self):
        self.ext = [False] * 5
        self.cand, self.cand_t, self.committed = None, 0.0, None
        self.labels = deque(maxlen=15)
        self.hist = deque(maxlen=70)               # (t, x, y, scale)
        self.last = {"swipe": -9.0, "shake": -9.0, "circle": -9.0, "zoom": -9.0, "cross": -9.0}
        self.pinch, self.pinch_t, self.locked = False, 0.0, None
        self.pinch_on, self.coll_lock = False, False   # pinch keeps the look you had before it
        self.mhist = deque(maxlen=40)                              # (time, committed mask)

    @property
    def label(self):
        if not self.labels:
            return "Right"
        return "Left" if sum(1 for l in self.labels if l == "Left") > len(self.labels) / 2.0 else "Right"

    def stable(self, mask, now):
        """A pattern must be held STABLE_S seconds before it counts - no flicker while fingers move."""
        if self.committed is None:
            self.committed, self.cand, self.cand_t = mask, mask, now
            return mask
        if mask != self.cand:
            self.cand, self.cand_t = mask, now
        if mask != self.committed and now - self.cand_t >= STABLE_S:
            self.committed = mask
        return self.committed


def analyse_hand(hd, st, now):
    st.labels.append(hd["label"])
    ratios = finger_ratios(hd["pts"], hd["scale"])
    for i, r in enumerate(ratios):
        on, off = (THUMB_ON, THUMB_OFF) if i == 0 else (FINGER_ON, FINGER_OFF)
        st.ext[i] = (r > off) if st.ext[i] else (r > on)       # hysteresis
    mask = sum(1 << i for i, e in enumerate(st.ext) if e)
    hd["mask"] = mask
    pr = dist(hd["pts"][4], hd["pts"][8]) / hd["scale"]
    st.mhist.append((now, st.committed))
    if st.pinch and pr > PINCH_OFF:
        st.pinch_on = False
    elif not st.pinch and pr < PINCH_ON:
        st.pinch_on = True
    want = st.pinch_on or st.coll_lock                       # pinching / touching your own palm: curling is not a new pose
    st.coll_lock = False                                     # the collision pass sets it again this frame
    if not st.pinch and want:
        st.pinch, st.pinch_t = True, now
        old = [m for t, m in st.mhist if now - t >= 0.35 and m is not None]
        st.locked = old[-1] if old else st.committed
        if st.locked is not None:
            st.committed = st.locked
    elif st.pinch and not want:
        st.pinch, st.locked = False, None
        st.cand, st.cand_t = mask, now
    if st.pinch and st.locked is not None and now - st.pinch_t < PINCH_LOCK_S:
        st.cand, st.cand_t = mask, now
        hd["committed"] = st.committed                      # frozen
    else:
        hd["committed"] = st.stable(mask, now)
    hd["pinching"] = st.pinch
    hd["ext"] = list(st.ext)
    hd["ratios"] = ratios
    hd["amount"] = extension_amount(ratios)
    pc = palm_center(hd["pts"])
    hd["pc"] = pc
    st.hist.append((now, pc[0], pc[1], hd["scale"]))
    return hd


def assign_sides(hands, states):
    """Stable Left/Right per hand (majority vote); two 'same' labels are fixed by screen position."""
    for hd in hands:
        hd["side"] = states[hd["id"]].label
    if len(hands) == 2 and hands[0]["side"] == hands[1]["side"]:
        a, b = sorted(hands, key=lambda d: d["pts"][0][0])      # selfie view: your left hand is on the left
        a["side"], b["side"] = "Left", "Right"


def crossed_index_middle(hd):
    """Index and middle finger crossed over each other."""
    if not (hd["ext"][1] and hd["ext"][2]):
        return False
    p = hd["pts"]
    ux, uy = p[17][0] - p[5][0], p[17][1] - p[5][1]
    n = math.hypot(ux, uy) or 1.0
    ux, uy = ux / n, uy / n
    base = (p[9][0] - p[5][0]) * ux + (p[9][1] - p[5][1]) * uy
    tip = (p[12][0] - p[8][0]) * ux + (p[12][1] - p[8][1]) * uy
    return base * tip < 0 and dist(p[8], p[12]) / hd["scale"] < 0.6


def detect_motion(st, now):
    """Swipe / shake / circle / push-pull from the last ~1.4 s of palm positions. Returns [(kind, arg)]."""
    ev = []
    h = [s for s in st.hist if now - s[0] <= 1.4]
    if len(h) < 6:
        return ev
    t1, x1, y1, s1 = h[-1]

    w = [s for s in h if now - s[0] <= 0.30]                       # swipe
    if len(w) >= 4 and now - st.last["swipe"] > 0.8:
        t0, x0, y0, _ = w[0]
        dx, dy = (x1 - x0) / s1, (y1 - y0) / s1
        mag = math.hypot(dx, dy)
        if mag > 1.8 and mag / max(t1 - t0, 1e-3) > 4.0 and max(abs(dx), abs(dy)) > 2 * min(abs(dx), abs(dy)):
            st.last["swipe"] = now
            ev.append(("swipe", ("right" if dx > 0 else "left") if abs(dx) > abs(dy) else ("down" if dy > 0 else "up")))

    w = [s for s in h if now - s[0] <= 0.9]                        # shake
    if len(w) >= 8 and now - st.last["shake"] > 1.2:
        vs = [(w[i + 1][1] - w[i][1]) / max(w[i + 1][0] - w[i][0], 1e-3) / w[i][3] for i in range(len(w) - 1)]
        vs = [v for v in vs if abs(v) > 1.5]
        if sum(1 for a, b in zip(vs, vs[1:]) if a * b < 0) >= 3:
            st.last["shake"] = now
            ev.append(("shake", None))

    if len(h) >= 15 and now - st.last["circle"] > 1.5:             # circle
        xs, ys = np.array([s[1] for s in h]), np.array([s[2] for s in h])
        sc = float(np.mean([s[3] for s in h]))
        cx, cy = xs.mean(), ys.mean()
        rad = np.hypot(xs - cx, ys - cy) / sc
        if rad.mean() > 0.6 and rad.min() > 0.25:
            ang = np.unwrap(np.arctan2(ys - cy, xs - cx))
            total = float(ang[-1] - ang[0])
            if abs(total) > 5.0:
                st.last["circle"] = now
                ev.append(("circle", "cw" if total > 0 else "ccw"))

    old = [s for s in h if now - s[0] >= 0.30]                     # push / pull (hand grows / shrinks)
    if old and now - st.last["zoom"] > 0.8:
        ratio = s1 / max(old[-1][3], 1.0)
        if ratio > 1.4 or ratio < 0.71:
            st.last["zoom"] = now
            ev.append(("zoom", "push" if ratio > 1.4 else "pull"))
    return ev


def hand_roll_deg(pts):
    """Sideways tilt of the hand in the picture: 0 = fingers up, +90 = fingers pointing right."""
    dx, dy = pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]
    return math.degrees(math.atan2(dx, -dy))


def pair_name(ia, ib):
    special = {(0, 1): "pinch (paints)", (0, 2): "snap pose"}
    return special.get((ia, ib), f"{FINGER_NAMES[ia]} + {FINGER_NAMES[ib]}")


# ═════════════════════════════════════════════════════════════════════════════
#  OVERLAYS
# ═════════════════════════════════════════════════════════════════════════════
class Graph5(LiveGraph):
    COLORS = {"Palm": (0, 200, 255), "Fingers": (120, 255, 120), "Spread": (255, 160, 60),
              "Speed": (80, 80, 255), "Pinch": (255, 255, 120)}


def dim_color(c, k):
    return tuple(int(v * k) for v in c)


def draw_skeleton(frame, hd):
    pts, ext = hd["pts"], hd["ext"]
    for a, b in ((0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)):
        cv2.line(frame, _ip(pts[a]), _ip(pts[b]), (210, 210, 210), 1, cv2.LINE_AA)
    for f, base in enumerate((1, 5, 9, 13, 17)):
        col = FINGER_COLORS[f] if ext[f] else dim_color(FINGER_COLORS[f], 0.45)
        chain = [base, base + 1, base + 2, base + 3]
        for a, b in zip(chain, chain[1:]):
            cv2.line(frame, _ip(pts[a]), _ip(pts[b]), col, 3 if ext[f] else 2, cv2.LINE_AA)
        for j in chain[:-1]:
            cv2.circle(frame, _ip(pts[j]), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, _ip(pts[chain[-1]]), 7 if ext[f] else 5, col, -1, cv2.LINE_AA)
        cv2.circle(frame, _ip(pts[chain[-1]]), 7 if ext[f] else 5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(frame, _ip(pts[0]), 5, (255, 255, 255), -1, cv2.LINE_AA)


def draw_arc(frame, a, b, color, rng):
    """Short jagged electric arc between two fingertips."""
    n = 7
    t = np.linspace(0, 1, n + 1)
    xs, ys = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
    off = rng.normal(0, 4.0, n + 1)
    off[0] = off[-1] = 0
    L = max(dist(a, b), 1.0)
    nx, ny = -(b[1] - a[1]) / L, (b[0] - a[0]) / L
    pts = np.stack([xs + nx * off, ys + ny * off], 1).astype(np.int32)
    cv2.polylines(frame, [pts], False, color, 3, cv2.LINE_AA)
    cv2.polylines(frame, [pts], False, (255, 255, 255), 1, cv2.LINE_AA)


def draw_viewfinder(frame, rect, lvl):
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = rect
    x0, x1, y0, y1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
    if x1 - x0 < 40 or y1 - y0 < 30 or lvl < 0.02:
        return frame
    dim = cv2.cvtColor(cv2.convertScaleAbs(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), alpha=0.35), cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(frame, 1 - 0.85 * lvl, dim, 0.85 * lvl, 0)
    out[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
    for k in (1, 2):
        cv2.line(out, (x0 + (x1 - x0) * k // 3, y0), (x0 + (x1 - x0) * k // 3, y1), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(out, (x0, y0 + (y1 - y0) * k // 3), (x1, y0 + (y1 - y0) * k // 3), (255, 255, 255), 1, cv2.LINE_AA)
    L = min(34, (x1 - x0) // 4, (y1 - y0) // 4)
    for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(out, (cx, cy), (cx + sx * L, cy), (0, 215, 255), 3, cv2.LINE_AA)
        cv2.line(out, (cx, cy), (cx, cy + sy * L), (0, 215, 255), 3, cv2.LINE_AA)
    cv2.putText(out, f"FRAME {x1 - x0}x{y1 - y0}", (x0 + 8, max(16, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 215, 255), 1, cv2.LINE_AA)
    return out


def draw_help(frame):
    h, w = frame.shape[:2]
    frame[:] = (frame * 0.22).astype(np.uint8)
    cv2.putText(frame, "GESTURE LIST   (finger dots: lit = finger out)   H to close", (14, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 1, cv2.LINE_AA)
    for pi, (title, table) in enumerate((("RIGHT HAND - structure looks", RIGHT_LOOKS),
                                         ("LEFT HAND - colour looks", LEFT_LOOKS))):
        x0 = 14 + pi * (w // 2)
        cv2.putText(frame, title, (x0, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for m in range(32):
            col, row = m // 16, m % 16
            x, y = x0 + col * (w // 4 - 4), 66 + row * 19
            for f in range(5):
                on = (m >> f) & 1
                cv2.circle(frame, (x + 5 + f * 11, y - 4), 4, FINGER_COLORS[f] if on else (70, 70, 70), -1 if on else 1,
                           cv2.LINE_AA)
            cv2.putText(frame, table[m][0], (x + 64, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (150, 255, 150) if table[m][1] is None else (230, 230, 230), 1, cv2.LINE_AA)
    lines = ["SWIPE left/right: slide  up: flash  down: dim | SHAKE: earthquake | CIRCLE: vortex | PUSH/PULL: zoom",
             "TILT hand sideways: hue spin | FLIP hand: knuckles = negative, palm = normal | SNAP: red rays | CLAP: shockwave",
             "COLLIDE a fingertip with any point of any hand: 5 fingers x 4 zones = 20 effects (grid, K) | PINCH: paint | CROSS: sparkle",
             "BOTH hands thumb+index (L-shape): viewfinder | BOTH index fingers: beam | BOTH fists: power aura"]
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (14, 400 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 215, 255), 1, cv2.LINE_AA)


# ═════════════════════════════════════════════════════════════════════════════
#  COLLISION MODEL  -  one rule set for every touch between any two points
#  pointer = any of the 10 fingertips      target = 21 landmarks + the palm centre of every hand
#  zones:  TIP (finger tips)  FINGER (inner joints)  KNUCKLE (finger bases)  PALM (wrist, thumb base, centre)
# ═════════════════════════════════════════════════════════════════════════════
ZONES = ("TIP", "FINGER", "KNUCKLE", "PALM")
ZONE_OF = {}
for _n in range(22):
    ZONE_OF[_n] = ("TIP" if _n in TIPS else "KNUCKLE" if _n in (5, 9, 13, 17) else
                   "PALM" if _n in (0, 1, 2, 21) else "FINGER")
FINGER_OF = {}                                           # node -> finger index (thumb 0 .. pinky 4), palm = -1
for _f, _b in enumerate((1, 5, 9, 13, 17)):
    for _n in range(_b, _b + 4):
        FINGER_OF[_n] = _f
FINGER_OF.update({0: -1, 21: -1})
CHAIN = [set(range(b, b + 4)) for b in (1, 5, 9, 13, 17)]
ZONE_ON = {"TIP": 0.28, "FINGER": 0.30, "KNUCKLE": 0.30, "PALM": 0.45}   # touch distance, in hand sizes
OFF_K, SEP_K, APPROACH_K = 1.4, 1.6, 2.4  # release at ON*1.4; "apart" beyond ON*1.6; guide line below ON*2.4
HOLD_S, ARRIVE_S, SETTLE_S, HAND_GAP_S = 0.6, 0.8, 0.09, 0.15
POINTER_FX = [  # per pointer finger: (colour, spark count, spark speed)  - thumb, index, middle, ring, pinky
    ((60, 60, 255), 40, 380), ((0, 215, 255), 30, 320), ((80, 230, 80), 26, 280),
    ((255, 220, 60), 24, 260), ((255, 80, 220), 20, 240)]
ZONE_LABEL = {"TIP": "tip", "FINGER": "finger", "KNUCKLE": "knuckle", "PALM": "palm"}


def node_pos(hd, node):
    return hd["pc"] if node == 21 else hd["pts"][node]


def target_label(hd, node):
    f = FINGER_OF[node]
    return "palm" if f < 0 else f"{FINGER_NAMES[f]} {ZONE_LABEL[ZONE_OF[node]]}"


def pointer_allowed(ha, hb, f, node):
    """Same-hand touches count only when deliberate: an extended finger, ONE finger folding onto the palm,
    or the thumb meeting a fingertip. A hand closing into a fist (2+ fingers folded) is not a collision."""
    if ha is not hb:
        return True
    if node in CHAIN[f]:
        return False
    curled = sum(1 for e in ha["ext"][1:] if not e)           # fingers (not thumb) that are folded in
    return bool(ha["ext"][f]) or curled <= 1 or (f == 0 and ZONE_OF[node] == "TIP")


# ═════════════════════════════════════════════════════════════════════════════
#  ENGINE  (everything per frame; camera-free so it can be tested)
# ═════════════════════════════════════════════════════════════════════════════
class Engine:
    def __init__(self):
        self.looks, self.painter, self.particles, self.graph = LookStack(), Painter(), Particles(), Graph5()
        self.states, self.snaps, self.trails = {}, {}, {}
        self.bursts, self.rings, self.toasts, self.trans = [], [], [], []
        self.pt, self.fired_at, self.hand_fire, self.hit, self.shapes = {}, [], {}, {}, []
        self.rng = np.random.default_rng()
        self.exposure, self.palm_smooth, self.roll = 0.0, 1.0, 0.0
        self.vf_level, self.vf_rect, self.beam_level, self.aura_level = 0.0, None, 0.0, 0.0
        self.snap_count = 0
        self.show_skel, self.show_trails, self.show_graph = True, True, True
        self.show_mesh = self.show_debug = self.show_help = False
        self.show_grid = True
        self.roll_on, self.swap_flip, self.swap_lr = True, False, False
        self.fps, self.quality, self.q_t, self.last_t = 30.0, 1.0, -99.0, None
        self.prev_pcd, self.clap_t = None, -9.0
        self.combo = None
        self.cx = [0.5, 0.5]
        self.quit = False
        self.toast("Show your hand - press H for the gesture list")

    # ── small helpers ────────────────────────────────────────────────────────
    def toast(self, text):
        self.toasts.append((text, time.time()))
        self.toasts = self.toasts[-4:]

    def clear_all(self):
        self.painter.clear()
        self.particles.clear()
        self.bursts, self.rings, self.trans, self.shapes = [], [], [], []

    def handle_key(self, key):
        flags = {ord("s"): "show_skel", ord("t"): "show_trails", ord("g"): "show_graph", ord("m"): "show_mesh",
                 ord("d"): "show_debug", ord("h"): "show_help", ord("r"): "roll_on", ord("f"): "swap_flip",
                 ord("x"): "swap_lr", ord("k"): "show_grid"}
        if key == ord("q"):
            self.quit = True
        elif key == ord("c"):
            self.clear_all()
        elif key in flags:
            setattr(self, flags[key], not getattr(self, flags[key]))

    def _ring(self, pos, color, big=70, now=None):
        self.rings.append({"pos": _ip(pos), "t0": now if now is not None else time.time(), "color": color, "big": big})

    def _fire_trans(self, kind, d, now):
        self.trans.append({"kind": kind, "t0": now, "dur": 0.55, "d": d})

    # ── collisions: any fingertip x any point of any hand ────────────────────
    def _collisions(self, hands, now):
        """Per pointer finger: free -> approach -> touch -> hold -> release.  Returns what to draw this frame."""
        live = []
        ids = {hd["id"] for hd in hands}
        self.pt = {k: v for k, v in self.pt.items() if k[0] in ids}
        for ha in hands:
            for f in range(5):
                st = self.pt.setdefault((ha["id"], f), {"tg": None, "stage": "free", "t_on": 0.0, "sep": {}})
                tip = ha["pts"][TIPS[f]]
                best, locked = None, None
                for hb in hands:
                    sc = (ha["scale"] + hb["scale"]) / 2.0
                    for node in range(22):
                        if not pointer_allowed(ha, hb, f, node):
                            continue
                        z = ZONE_OF[node]
                        d = dist(tip, node_pos(hb, node)) / sc
                        r = d / ZONE_ON[z]
                        skey = (hb["id"], node)
                        if r > SEP_K:
                            st["sep"][skey] = now                      # this pair was apart just now
                        item = (r, hb, node, z, d)
                        if st["tg"] == skey:
                            locked = item
                        if r <= SEP_K and now - st["sep"].get(skey, -9.0) > ARRIVE_S:
                            continue                                   # lying together for a while = resting, not a collision
                        if best is None or r < best[0]:
                            best = item
                if st["stage"] in ("touch", "hold") and locked is not None:
                    best = locked                                  # stay on the target we touched
                if best is None:
                    continue
                r, hb, node, z, d = best
                stage = st["stage"]
                if stage in ("touch", "hold"):
                    if r > OFF_K:
                        self._release(ha, hb, f, node, z, now)
                        st["stage"], st["tg"] = "free", None
                    elif stage == "touch" and now - st["t_on"] >= HOLD_S:
                        st["stage"] = "hold"
                        self._hold_fx(ha, hb, f, node, z, now)
                elif stage == "settle":                            # just arrived: pick the point it really lands on
                    if r > OFF_K:
                        st["stage"], st["tg"] = "free", None
                    elif r < 1.0 and now - st["t_on"] >= SETTLE_S:
                        st["stage"], st["t_on"], st["tg"] = "touch", now, (hb["id"], node)
                        self._touch_fx(ha, hb, f, node, z, now)
                elif r < 1.0:
                    st["tg"] = (hb["id"], node)
                    st["stage"], st["t_on"] = "settle", now
                elif r < APPROACH_K:
                    st["stage"] = "approach"
                else:
                    st["stage"] = "free"
                if st["stage"] in ("approach", "settle", "touch", "hold"):
                    live.append((st["stage"], f, z, ha, hb, node))
                    if ha is hb and z in ("PALM", "KNUCKLE") and (st["stage"] != "approach" or d < 0.45):
                        self.states[ha["id"]].coll_lock = True      # own-palm touch: hold the look until you let go
        return live

    def _touch_fx(self, ha, hb, f, node, z, now):
        a, bpos = ha["pts"][TIPS[f]], node_pos(hb, node)
        pos = ((a[0] + bpos[0]) / 2, (a[1] + bpos[1]) / 2)
        sc = (ha["scale"] + hb["scale"]) / 2.0
        for (q, tq) in self.fired_at:                              # the same meeting seen from the other finger
            if now - tq < 0.35 and dist(pos, q) < 0.4 * sc:
                return
        if now - self.hand_fire.get(ha["id"], -9.0) < HAND_GAP_S:
            return
        self.fired_at = [(q, tq) for q, tq in self.fired_at if now - tq < 0.5] + [(pos, now)]
        self.hand_fire[ha["id"]] = now
        color, count, speed = POINTER_FX[f]
        big = {"TIP": 55, "FINGER": 70, "KNUCKLE": 85, "PALM": 130}[z]
        cross = ha is not hb
        if cross:
            big = int(big * 1.3)
            count = int(count * 1.4)
        if z == "TIP":
            self._ring(pos, color, big, now)
        elif z == "FINGER":
            self._ring(pos, color, big, now)
            self._shape("ring2", pos, color, big, now)
        elif z == "KNUCKLE":
            self._shape("diamond", pos, color, big, now)
        else:
            self._shape("ripple", pos, color, big, now)
            self._shape("glow", bpos, color, big, now)
        self.particles.emit(pos, count, speed * 0.25, speed, 0.3, 0.7)
        self.hit[(f, ZONES.index(z))] = now
        if ha is hb and f == 0 and node == TIPS[1]:
            name = pair_name(0, 1)
        else:
            dest = ("own " if not cross else hb["side"][0] + " ") + target_label(hb, node)
            name = f"{FINGER_NAMES[f]} -> {dest}"
            name = (f"{ha['side'][0]}: " + name) if not cross else (f"{ha['side'][0]} " + name)
        self.toast(name)

    def _hold_fx(self, ha, hb, f, node, z, now):
        color = POINTER_FX[f][0]
        self._shape("ripple", node_pos(hb, node), color, 90, now)
        self.hit[(f, ZONES.index(z))] = now

    def _release(self, ha, hb, f, node, z, now):
        self._shape("ring2", node_pos(hb, node), dim_color(POINTER_FX[f][0], 0.5), 40, now)

    def _shape(self, kind, pos, color, big, now):
        self.shapes.append({"kind": kind, "pos": _ip(pos), "t0": now, "color": color, "big": big})
        self.shapes = self.shapes[-60:]

    def _draw_shapes(self, frame, now):
        self.shapes = [sh for sh in self.shapes if now - sh["t0"] < 0.6]
        for sh in self.shapes:
            age = (now - sh["t0"]) / 0.6
            x, y = sh["pos"]
            col = dim_color(sh["color"], 1 - age)
            rr = int(8 + sh["big"] * age)
            if sh["kind"] == "diamond":
                pts = np.array([(x, y - rr), (x + rr, y), (x, y + rr), (x - rr, y)], np.int32)
                cv2.polylines(frame, [pts], True, col, 3, cv2.LINE_AA)
                cv2.polylines(frame, [(pts - (x, y)) // 2 + (x, y)], True, col, 1, cv2.LINE_AA)
            elif sh["kind"] == "ring2":
                cv2.circle(frame, (x, y), rr, col, 2, cv2.LINE_AA)
                cv2.circle(frame, (x, y), max(2, rr // 2), col, 1, cv2.LINE_AA)
            elif sh["kind"] == "ripple":
                for k in range(3):
                    a2 = age - 0.15 * k
                    if a2 > 0:
                        cv2.circle(frame, (x, y), int(8 + sh["big"] * a2), dim_color(sh["color"], 1 - a2), 2, cv2.LINE_AA)
            elif sh["kind"] == "glow":
                r0 = max(6, int(sh["big"] * 0.55))
                x0, y0 = max(0, x - r0), max(0, y - r0)
                x1, y1 = min(frame.shape[1], x + r0), min(frame.shape[0], y + r0)
                if x1 > x0 and y1 > y0:
                    roi = frame[y0:y1, x0:x1]
                    lay = np.zeros_like(roi)
                    cv2.circle(lay, (x - x0, y - y0), r0 // 2, sh["color"], -1, cv2.LINE_AA)
                    lay = cv2.GaussianBlur(lay, (0, 0), max(2.0, r0 / 3))
                    cv2.addWeighted(roi, 1.0, lay, 0.9 * (1 - age), 0, dst=roi)

    def _draw_live(self, frame, live, now):
        for stage, f, z, ha, hb, node in live:
            color = POINTER_FX[f][0]
            a, b = ha["pts"][TIPS[f]], node_pos(hb, node)
            if stage in ("approach", "settle"):
                cv2.line(frame, _ip(a), _ip(b), dim_color(color, 0.35), 1, cv2.LINE_AA)
                cv2.circle(frame, _ip(b), 4, dim_color(color, 0.5), 1, cv2.LINE_AA)
            else:
                draw_arc(frame, a, b, color, self.rng)
                if stage == "hold":
                    pulse = 0.5 + 0.5 * math.sin(now * 9)
                    cv2.circle(frame, _ip(b), int(14 + 8 * pulse), dim_color(color, 0.5 + 0.5 * pulse), 2, cv2.LINE_AA)

    def _draw_grid(self, frame, now):
        """5 pointer fingers x 4 zones. A cell lights when that collision happens."""
        x0, y0, cw, ch = frame.shape[1] - 200, 100, 34, 17
        cv2.putText(frame, "collisions", (x0, y0 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
        for zi, z in enumerate(ZONES):
            cv2.putText(frame, z[:3].lower(), (x0 + 60 + zi * cw, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                        (170, 170, 170), 1, cv2.LINE_AA)
        for f in range(5):
            y = y0 + f * ch
            cv2.putText(frame, FINGER_NAMES[f][:5], (x0, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
            for zi in range(4):
                x = x0 + 56 + zi * cw
                k = max(0.0, 1.0 - (now - self.hit.get((f, zi), -9.0)) / 1.2)
                col = dim_color(POINTER_FX[f][0], 0.12 + 0.88 * k)
                cv2.rectangle(frame, (x, y), (x + cw - 4, y + ch - 3), col, -1)
                cv2.rectangle(frame, (x, y), (x + cw - 4, y + ch - 3), (110, 110, 110), 1)

    # ── one frame ────────────────────────────────────────────────────────────
    def step(self, raw, hands, now):
        h, w = raw.shape[:2]
        dt = 0.033 if self.last_t is None else float(np.clip(now - self.last_t, 0.001, 0.1))
        self.last_t = now
        self.fps = lerp(self.fps, 1.0 / dt, 0.08)
        if now - self.q_t > 3.0:
            if self.quality == 1.0 and self.fps < LOW_FPS:
                self.quality, self.q_t = 0.5, now
            elif self.quality < 1.0 and not self.looks.want:
                self.quality, self.q_t = 1.0, now

        # ── analyse every hand ──────────────────────────────────────────────
        ids = {hd["id"] for hd in hands}
        for k in [k for k in self.states if k not in ids]:
            del self.states[k]
        for k in [k for k in self.trails if k[0] not in ids]:
            del self.trails[k]
        for k in [k for k in self.snaps if k not in ids]:
            del self.snaps[k]
        for hd in hands:
            analyse_hand(hd, self.states.setdefault(hd["id"], HandState()), now)
        assign_sides(hands, self.states)
        h0 = hands[0] if hands else None

        # ── two-hand combos ─────────────────────────────────────────────────
        masks = [hd["committed"] for hd in hands]
        combo = None
        if len(hands) == 2:
            combo = {(3, 3): "frame", (2, 2): "beam", (0, 0): "aura"}.get((masks[0], masks[1]))
        if combo != self.combo and combo:
            self.toast({"frame": "FRAME: viewfinder", "beam": "BEAM: lightning", "aura": "AURA: power up"}[combo])
        self.combo = combo

        # ── choose the looks ────────────────────────────────────────────────
        wanted = []
        if combo not in ("frame", "beam"):
            for hd in hands:
                left = (hd["side"] == "Left") != self.swap_lr
                name, fn = (LEFT_LOOKS if left else RIGHT_LOOKS)[hd["committed"]]
                hd["look"] = name
                if fn is not None:
                    key = ("L" if left else "R", hd["committed"])
                    if key not in [k for k, _, _ in wanted]:
                        wanted.append((key, name, fn))
        else:
            for hd in hands:
                hd["look"] = "-"
        self.looks.set(wanted)

        # ── centre for animated looks, flip exposure, tilt hue ──────────────
        if h0:
            self.cx[0] = lerp(self.cx[0], h0["pc"][0] / w, 0.3)
            self.cx[1] = lerp(self.cx[1], h0["pc"][1] / h, 0.3)
        CTX["t"], CTX["c"] = now, (self.cx[0], self.cx[1])
        face_text = ""
        if h0:
            ratio = palm_ratio(h0["lms"], self.states[h0["id"]].label, w, h, self.swap_flip)
            face_text = "palm" if ratio > 0.66 else ("knuckles" if ratio < 0.34 else "turning")
            self.roll = lerp(self.roll, hand_roll_deg(h0["pts"]), 0.2)
        else:
            ratio = 1.0
            self.roll = lerp(self.roll, 0.0, 0.1)
        self.palm_smooth = lerp(self.palm_smooth, ratio, 0.15)
        self.exposure = lerp(self.exposure, lerp(-1.0, 0.0, self.palm_smooth), 0.08)

        # ── events: snap, motion gestures, contacts, crossed fingers, clap ──
        for hd in hands[:2]:
            sd = self.snaps.setdefault(hd["id"], SnapDetector())
            if sd.check(hd["pts"], hd["scale"], now):
                mid = ((hd["pts"][4][0] + hd["pts"][12][0]) / 2, (hd["pts"][4][1] + hd["pts"][12][1]) / 2)
                self.bursts.append(RayBurst(mid, now))
                self.particles.emit(mid, 140, 200, 700, 0.5, 1.1)
                self.snap_count += 1
                self.toast("SNAP")
        for hd in hands:
            st = self.states[hd["id"]]
            for kind, arg in detect_motion(st, now):
                if kind == "swipe":
                    d = {"right": ("slide", 1), "left": ("slide", -1), "up": ("flash", 1), "down": ("dim", 1)}[arg]
                    self._fire_trans(d[0], d[1], now)
                    self.toast(f"SWIPE {arg.upper()}")
                elif kind == "shake":
                    self._fire_trans("quake", 1, now); self.toast("SHAKE")
                elif kind == "circle":
                    self._fire_trans("vortex", 1 if arg == "cw" else -1, now); self.toast("CIRCLE " + arg.upper())
                elif kind == "zoom":
                    self._fire_trans("zoom", 1 if arg == "push" else -1, now); self.toast(arg.upper())
            if crossed_index_middle(hd) and now - st.last["cross"] > 1.0:
                st.last["cross"] = now
                p = ((hd["pts"][8][0] + hd["pts"][12][0]) / 2, (hd["pts"][8][1] + hd["pts"][12][1]) / 2)
                self._ring(p, (0, 215, 255), 60, now)
                self.particles.emit(p, 40, 60, 260, 0.5, 1.0)
                self.toast("CROSSED FINGERS")
        live = self._collisions(hands, now)
        if len(hands) == 2:
            pcd = dist(hands[0]["pc"], hands[1]["pc"]) / ((hands[0]["scale"] + hands[1]["scale"]) / 2.0)
            if (self.prev_pcd is not None and pcd < 1.4 and self.prev_pcd - pcd > 0.5 and now - self.clap_t > 0.8):
                self.clap_t = now
                mid = ((hands[0]["pc"][0] + hands[1]["pc"][0]) / 2, (hands[0]["pc"][1] + hands[1]["pc"][1]) / 2)
                self._ring(mid, (255, 255, 255), 220, now)
                self._shape("ripple", mid, (255, 255, 255), 200, now)
                self.particles.emit(mid, 120, 150, 650, 0.4, 0.9)
                self.toast("CLAP")
            self.prev_pcd = pcd
        else:
            self.prev_pcd = None

        # ── compose the picture ─────────────────────────────────────────────
        frame = apply_exposure(raw, self.exposure)
        if frame is raw:
            frame = raw.copy()
        if self.roll_on and abs(self.roll) > 22:
            shift = float(np.clip((abs(self.roll) - 22) * math.copysign(1.1, self.roll), -90, 90))
            frame = rotate_hue(frame, shift)
        frame = self.looks.apply(frame, dt, self.quality)

        self.trans = [t for t in self.trans if now - t["t0"] < t["dur"]]
        for t in self.trans:
            frame = TRANSIENTS[t["kind"]](frame, (now - t["t0"]) / t["dur"], t["d"])

        if combo == "frame":
            xs = [hd["pts"][i][0] for hd in hands for i in (4, 8)]
            ys = [hd["pts"][i][1] for hd in hands for i in (4, 8)]
            self.vf_rect = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
        self.vf_level = lerp(self.vf_level, 1.0 if combo == "frame" else 0.0, 0.25)
        if self.vf_rect and self.vf_level > 0.02:
            frame = draw_viewfinder(frame, self.vf_rect, self.vf_level)

        cursors = self.painter.update(hands, frame.shape, True)
        self.painter.render(frame)

        if self.show_mesh:
            for hd in hands:
                draw_hand_mesh(frame, hd["pts"], 0.35)
        if self.show_trails:
            self._trails(frame, hands)
        if self.show_skel:
            for hd in hands:
                draw_skeleton(frame, hd)
        self._draw_live(frame, live, now)
        for (x, y), on, color in cursors:
            if on:
                cv2.circle(frame, _ip((x, y)), 12, color, 2, cv2.LINE_AA)

        # beam / aura
        self.beam_level = lerp(self.beam_level, 1.0 if combo == "beam" else 0.0, 0.25)
        if combo == "beam" and len(hands) == 2:
            a, b = hands[0]["pts"][8], hands[1]["pts"][8]
            self._beam = (a, b, 0.35 + 0.65 * float(np.clip(1 - dist(a, b) / (0.7 * w), 0, 1)))
        if self.beam_level > 0.05 and getattr(self, "_beam", None):
            a, b, pw = self._beam
            draw_beam(frame, a, b, pw * self.beam_level, self.rng)
        self.aura_level = lerp(self.aura_level, 1.0 if combo == "aura" else 0.0, 0.2)
        if self.aura_level > 0.05:
            layer = np.zeros_like(frame)
            for hd in hands:
                r = int(hd["scale"] * 1.5 * (1 + 0.1 * math.sin(now * 10)))
                cv2.circle(layer, _ip(hd["pc"]), r, (30, 90, 255), -1, cv2.LINE_AA)
                self.particles.emit(hd["pc"], 3, 40, 200, 0.3, 0.8)
            layer = cv2.convertScaleAbs(_soft_blur(layer, 30, div=4), alpha=1.6 * self.aura_level)
            cv2.add(frame, layer, dst=frame)

        # sparks, rings, rays
        self.particles.update(dt, None, 140.0)
        self.particles.draw(frame)
        self.rings = [r for r in self.rings if now - r["t0"] < 0.5]
        for r in self.rings:
            age = (now - r["t0"]) / 0.5
            cv2.circle(frame, r["pos"], int(8 + r["big"] * age), dim_color(r["color"], 1 - age), 3, cv2.LINE_AA)
        self.bursts = [b for b in self.bursts if b.draw(frame, now)]
        self._draw_shapes(frame, now)

        # labels above hands
        for hd in hands:
            x, y = min(p[0] for p in hd["pts"]), min(p[1] for p in hd["pts"])
            cv2.putText(frame, f"{hd['side'][0]}: {hd['look']}", (int(x), int(max(18, y - 10))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        # ── graph, HUD ──────────────────────────────────────────────────────
        if h0:
            sp = 0.0
            if len(self.states[h0["id"]].hist) >= 2:
                a, b = self.states[h0["id"]].hist[-2], self.states[h0["id"]].hist[-1]
                sp = dist((a[1], a[2]), (b[1], b[2])) / max(b[0] - a[0], 1e-3) / h0["scale"]
            self.graph.push("Palm", self.palm_smooth)
            self.graph.push("Fingers", sum(h0["ext"]) / 5.0)
            self.graph.push("Spread", dist(h0["pts"][4], h0["pts"][20]) / h0["scale"] / 2.2)
            self.graph.push("Speed", sp / 6.0)
            self.graph.push("Pinch", dist(h0["pts"][4], h0["pts"][8]) / h0["scale"] / 1.5)
        else:
            for k in self.graph.series:
                self.graph.push(k, self.graph.series[k][-1])
        if self.show_graph:
            self.graph.draw(frame, w - 330, h - 150, 316, 136)
        self._hud(frame, hands, face_text, now)
        if self.show_grid:
            self._draw_grid(frame, now)
        if self.show_help:
            draw_help(frame)
        return frame

    def _trails(self, frame, hands):
        for hd in hands:
            for f, tip in enumerate(TIPS):
                tr = self.trails.setdefault((hd["id"], f), deque(maxlen=12))
                tr.append(hd["pts"][tip])
                pts = list(tr)
                for k in range(1, len(pts)):
                    s = k / len(pts)
                    cv2.line(frame, _ip(pts[k - 1]), _ip(pts[k]), dim_color(FINGER_COLORS[f], 0.25 + 0.75 * s),
                             max(1, int(4 * s)), cv2.LINE_AA)

    def _hud(self, frame, hands, face_text, now):
        h, w = frame.shape[:2]
        frame[0:80] = (frame[0:80] * 0.45).astype(np.uint8)
        frame[h - 56:h, 0:300] = (frame[h - 56:h, 0:300] * 0.45).astype(np.uint8)
        cv2.putText(frame, f"{self.fps:4.1f} fps{' lite' if self.quality < 1 else ''}   H = gesture list",
                    (w - 300, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        rows = sorted(hands, key=lambda d: d["side"] != "Left")
        for i, hd in enumerate(rows):
            y = 26 + i * 26
            cv2.putText(frame, f"{hd['side'].upper():5s}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            for f in range(5):
                x = 86 + f * 22
                cv2.rectangle(frame, (x, y - 14), (x + 14, y), (50, 50, 50), -1)
                fill = int(14 * hd["amount"][f])
                cv2.rectangle(frame, (x, y - fill), (x + 14, y), FINGER_COLORS[f], -1)
                cv2.rectangle(frame, (x, y - 14), (x + 14, y), (130, 130, 130), 1)
            cv2.putText(frame, f"{mask_code(hd['committed'])}  ->  {hd['look']}", (206, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 1, cv2.LINE_AA)
            if self.show_debug:
                cv2.putText(frame, " ".join(f"{r:.2f}" for r in hd["ratios"]), (470, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
        if not hands:
            cv2.putText(frame, "show a hand", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)
        bx, by, bw, bh = 14, h - 34, 200, 14
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (40, 40, 40), -1)
        cv2.rectangle(frame, (bx, by), (bx + int((self.exposure + 1) / 2.0 * bw), by + bh),
                      (80, 200, 80) if self.exposure >= -0.01 else (200, 90, 90), -1)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (120, 120, 120), 1)
        cv2.putText(frame, f"Exposure {self.exposure:+.2f}  {face_text}  tilt {self.roll:+.0f}",
                    (bx, by - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        wall = time.time()
        self.toasts = [t for t in self.toasts if wall - t[1] < 1.8]
        for i, (text, t0) in enumerate(reversed(self.toasts)):
            k = 1 - (wall - t0) / 1.8
            cv2.putText(frame, text, (w // 2 - 120, h - 20 - i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        dim_color((0, 230, 255), max(0.2, k)), 2, cv2.LINE_AA)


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
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    engine, smoother, last_ts = Engine(), HandSmoother(), 0
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while not engine.quit:
            ok, raw = cap.read()
            if not ok:
                break
            raw = cv2.flip(raw, 1)
            h, w = raw.shape[:2]
            now = time.time()
            ts = max(int(now * 1000), last_ts + 1)
            last_ts = ts

            det = raw if w <= 640 else cv2.resize(raw, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)
            rgb = np.ascontiguousarray(cv2.cvtColor(det, cv2.COLOR_BGR2RGB))
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            labels = [hd[0].category_name for hd in res.handedness]
            scores = [hd[0].score for hd in res.handedness]
            hands = build_hands(res.hand_landmarks, labels, scores, w, h, smoother, now)

            cv2.imshow("Hand Looks v4", engine.step(raw, hands, now))
            engine.handle_key(cv2.waitKey(1) & 0xFF)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
