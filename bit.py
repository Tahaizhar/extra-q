"""
Hand Motion Tracker
===================
Features:
  - SNAP gesture  → red lightning rays burst from fingertips
  - FLIP gesture  → controls camera exposure/brightness
      • Knuckles facing cam  → negative/dark exposure
      • Palm facing cam      → normal/bright exposure
      • In-between          → smooth interpolation

Dependencies:
    pip install opencv-python mediapipe numpy
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
from collections import deque

# ── MediaPipe setup ──────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

# ── Constants ────────────────────────────────────────────────────────────────
SNAP_COOLDOWN      = 0.6     # seconds between snaps
RAY_DURATION       = 0.45    # seconds rays stay visible
RAY_FADE_START     = 0.20    # start fading after this many seconds
NUM_RAYS           = 18      # rays per snap
RAY_MAX_LEN        = 340
EXPOSURE_SMOOTH    = 0.07    # lerp factor (lower = smoother)

# ── Helpers ──────────────────────────────────────────────────────────────────

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def lm_xy(lm, w, h):
    return int(lm.x * w), int(lm.y * h)


def lerp(a, b, t):
    return a + (b - a) * t


# ── Snap detection ───────────────────────────────────────────────────────────
class SnapDetector:
    """
    Detects a snap by watching the distance between thumb tip and middle finger tip.
    A snap fires when that distance collapses below threshold quickly.
    """
    def __init__(self, threshold=38, velocity_thresh=18):
        self.threshold       = threshold
        self.velocity_thresh = velocity_thresh
        self._prev_dist      = None
        self._last_snap_t    = 0.0

    def check(self, lms, w, h):
        thumb  = lm_xy(lms[4],  w, h)
        middle = lm_xy(lms[12], w, h)
        d = dist(thumb, middle)

        fired = False
        now   = time.time()
        if self._prev_dist is not None:
            delta = self._prev_dist - d          # positive = closing
            if (d < self.threshold and
                    delta > self.velocity_thresh and
                    now - self._last_snap_t > SNAP_COOLDOWN):
                fired = True
                self._last_snap_t = now

        self._prev_dist = d
        return fired


# ── Flip / orientation ───────────────────────────────────────────────────────

def palm_facing_ratio(lms, handedness_label, w, h):
    """
    Returns 0.0 (knuckles) … 1.0 (palm) based on the hand's z-depth spread.
    Works for the front (selfie-style) camera.
    """
    wrist      = lms[0]
    index_knuc = lms[5]
    pinky_knuc = lms[17]

    # Cross product of two vectors in the hand plane gives normal direction.
    # MediaPipe z increases toward the camera.
    v1 = np.array([index_knuc.x - wrist.x,
                   index_knuc.y - wrist.y,
                   index_knuc.z - wrist.z])
    v2 = np.array([pinky_knuc.x - wrist.x,
                   pinky_knuc.y - wrist.y,
                   pinky_knuc.z - wrist.z])
    normal = np.cross(v1, v2)

    # For a Right hand in mirrored (selfie) view:
    #   normal.z > 0  → palm facing camera
    #   normal.z < 0  → knuckles facing camera
    # Left hand is mirrored, so flip sign.
    z = normal[2]
    if handedness_label == "Left":   # MediaPipe labels are pre-mirrored
        z = -z

    # Map z to [0, 1]; clamp.
    ratio = float(np.clip((z + 0.04) / 0.08, 0.0, 1.0))
    return ratio


# ── Ray effect ───────────────────────────────────────────────────────────────
class RayBurst:
    def __init__(self, origin, birth_time):
        self.origin    = origin
        self.birth     = birth_time
        angles = np.linspace(0, 2 * math.pi, NUM_RAYS, endpoint=False)
        # Randomise each ray slightly
        rng = np.random.default_rng()
        self.angles    = angles + rng.uniform(-0.18, 0.18, NUM_RAYS)
        self.lengths   = rng.uniform(0.55, 1.0, NUM_RAYS) * RAY_MAX_LEN
        self.widths    = rng.integers(1, 4, NUM_RAYS)
        self.forks     = rng.random(NUM_RAYS) > 0.55   # fork some rays

    def draw(self, frame, now):
        elapsed = now - self.birth
        if elapsed > RAY_DURATION:
            return False                          # dead

        # Alpha based on fade schedule
        if elapsed < RAY_FADE_START:
            alpha = 1.0
        else:
            alpha = 1.0 - (elapsed - RAY_FADE_START) / (RAY_DURATION - RAY_FADE_START)

        ox, oy = self.origin
        overlay = frame.copy()

        for i, angle in enumerate(self.angles):
            length = self.lengths[i] * min(elapsed / 0.06, 1.0)   # grow-in
            ex = int(ox + math.cos(angle) * length)
            ey = int(oy + math.sin(angle) * length)

            # Core ray – bright red / orange
            color_core = (30, 60, 255)
            cv2.line(overlay, (ox, oy), (ex, ey),
                     color_core, self.widths[i] + 2, cv2.LINE_AA)
            # Inner white-hot line
            cv2.line(overlay, (ox, oy), (ex, ey),
                     (200, 220, 255), max(1, self.widths[i] - 1), cv2.LINE_AA)

            # Optional fork
            if self.forks[i]:
                fork_frac = np.random.uniform(0.4, 0.75)
                fx = int(ox + math.cos(angle) * length * fork_frac)
                fy = int(oy + math.sin(angle) * length * fork_frac)
                fork_angle = angle + np.random.uniform(-0.5, 0.5)
                fork_len   = length * np.random.uniform(0.2, 0.45)
                fe_x = int(fx + math.cos(fork_angle) * fork_len)
                fe_y = int(fy + math.sin(fork_angle) * fork_len)
                cv2.line(overlay, (fx, fy), (fe_x, fe_y),
                         (0, 80, 255), 1, cv2.LINE_AA)

        # Glowing centre circle
        radius = int(12 * min(elapsed / 0.05, 1.0))
        cv2.circle(overlay, (ox, oy), radius + 6,
                   (0, 20, 180), -1, cv2.LINE_AA)
        cv2.circle(overlay, (ox, oy), radius,
                   (180, 200, 255), -1, cv2.LINE_AA)

        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        return True   # still alive


# ── Exposure / brightness via LUT ────────────────────────────────────────────

def build_lut(exposure_val):
    """
    exposure_val: -1.0 (very dark / inverted) … 0.0 (normal) … +1.0 (bright)
    Returns a uint8 LUT of shape (256,).
    """
    x = np.arange(256, dtype=np.float32)

    if exposure_val >= 0.0:
        # Brighten: gamma < 1
        gamma = 1.0 - exposure_val * 0.7   # 1.0 → 0.3
        lut = np.clip((x / 255.0) ** gamma * 255, 0, 255).astype(np.uint8)
    else:
        # Darken & invert toward negative
        t = -exposure_val                   # 0 … 1
        # Simple darkening
        dark  = np.clip(x * (1.0 - t * 0.85), 0, 255)
        # Full negative
        neg   = 255 - x
        # Blend
        lut   = np.clip(lerp(dark, neg, t * 0.9), 0, 255).astype(np.uint8)

    return lut.astype(np.uint8)


def apply_exposure(frame, exposure_val):
    lut   = build_lut(exposure_val)
    # Apply LUT to each channel
    b, g, r = cv2.split(frame)
    return cv2.merge([cv2.LUT(b, lut),
                      cv2.LUT(g, lut),
                      cv2.LUT(r, lut)])


# ── HUD overlay ──────────────────────────────────────────────────────────────

def draw_hud(frame, exposure_val, palm_ratio, snap_count):
    h, w = frame.shape[:2]

    # Exposure bar
    bar_x, bar_y, bar_w, bar_h = 20, h - 60, 220, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (40, 40, 40), -1)
    # Map -1…1 → 0…bar_w
    fill = int((exposure_val + 1) / 2.0 * bar_w)
    colour = (80, 200, 80) if exposure_val >= 0 else (80, 80, 220)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h),
                  colour, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (120, 120, 120), 1)
    cv2.putText(frame, f"Exposure: {exposure_val:+.2f}",
                (bar_x, bar_y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (220, 220, 220), 1, cv2.LINE_AA)

    # Palm ratio mini-bar
    pr_x = bar_x + bar_w + 20
    cv2.rectangle(frame, (pr_x, bar_y), (pr_x + 100, bar_y + bar_h),
                  (40, 40, 40), -1)
    cv2.rectangle(frame, (pr_x, bar_y),
                  (pr_x + int(palm_ratio * 100), bar_y + bar_h),
                  (200, 160, 40), -1)
    cv2.rectangle(frame, (pr_x, bar_y), (pr_x + 100, bar_y + bar_h),
                  (120, 120, 120), 1)
    cv2.putText(frame, f"Palm: {palm_ratio:.2f}",
                (pr_x, bar_y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (220, 220, 220), 1, cv2.LINE_AA)

    # Snap counter
    cv2.putText(frame, f"Snaps: {snap_count}",
                (w - 140, 36), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 90, 255), 2, cv2.LINE_AA)

    # Legend
    cv2.putText(frame, "SNAP = rays  |  FLIP hand = exposure",
                (20, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (160, 160, 160), 1, cv2.LINE_AA)


# ── Main loop ────────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    snap_detector  = SnapDetector()
    ray_bursts     = []
    snap_count     = 0
    exposure_val   = 0.0          # current smoothed exposure
    target_exposure = 0.0
    palm_ratio_smooth = 0.5

    with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6) as hands:

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)    # mirror for natural interaction
            h, w  = frame.shape[:2]
            now   = time.time()

            # ── Hand detection ──────────────────────────────────────────────
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            palm_ratio = 0.5   # default when no hand visible

            if result.multi_hand_landmarks:
                for hand_lms, hand_info in zip(
                        result.multi_hand_landmarks,
                        result.multi_handedness):

                    label = hand_info.classification[0].label  # "Left"/"Right"
                    lms   = hand_lms.landmark

                    # Draw skeleton lightly
                    mp_draw.draw_landmarks(
                        frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                        mp_draw.DrawingSpec((80, 80, 80), 1, 2),
                        mp_draw.DrawingSpec((60, 60, 60), 1))

                    # ── Snap check ──────────────────────────────────────────
                    if snap_detector.check(lms, w, h):
                        # Origin = midpoint between thumb & middle fingertip
                        tx, ty = lm_xy(lms[4],  w, h)
                        mx, my = lm_xy(lms[12], w, h)
                        origin = ((tx + mx) // 2, (ty + my) // 2)
                        ray_bursts.append(RayBurst(origin, now))
                        snap_count += 1

                    # ── Flip / exposure ─────────────────────────────────────
                    palm_ratio = palm_facing_ratio(lms, label, w, h)

            # Smooth palm ratio
            palm_ratio_smooth = lerp(palm_ratio_smooth, palm_ratio, 0.12)

            # Map palm ratio → target exposure
            # 0 (knuckles) → -1.0   |   1 (palm) → 0.0
            target_exposure = lerp(-1.0, 0.0, palm_ratio_smooth)

            # Smooth exposure
            exposure_val = lerp(exposure_val, target_exposure, EXPOSURE_SMOOTH)

            # ── Apply exposure to frame ─────────────────────────────────────
            frame = apply_exposure(frame, exposure_val)

            # ── Draw active rays ────────────────────────────────────────────
            ray_bursts = [rb for rb in ray_bursts if rb.draw(frame, now)]

            # ── HUD ─────────────────────────────────────────────────────────
            draw_hud(frame, exposure_val, palm_ratio_smooth, snap_count)

            cv2.imshow("Hand Motion Tracker  |  Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
