import os
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"

import cv2
import mediapipe as mp
import numpy as np
import math
import time

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

SNAP_COOLDOWN  = 0.6
RAY_DURATION   = 0.45
RAY_FADE_START = 0.20
NUM_RAYS       = 18
RAY_MAX_LEN    = 340
SMOOTH         = 0.07

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def lm_xy(lm, w, h):
    return int(lm.x*w), int(lm.y*h)

def lerp(a, b, t):
    return a + (b-a)*t

class SnapDetector:
    def __init__(self):
        self._prev_dist    = None
        self._last_snap_t  = 0.0

    def check(self, lms, w, h):
        thumb  = lm_xy(lms[4],  w, h)
        middle = lm_xy(lms[12], w, h)
        d = dist(thumb, middle)
        fired = False
        now = time.time()
        if self._prev_dist is not None:
            delta = self._prev_dist - d
            if d < 38 and delta > 18 and now - self._last_snap_t > SNAP_COOLDOWN:
                fired = True
                self._last_snap_t = now
        self._prev_dist = d
        return fired

def palm_facing_ratio(lms, label):
    wrist = lms[0]
    idx   = lms[5]
    pink  = lms[17]
    v1 = np.array([idx.x-wrist.x,  idx.y-wrist.y,  idx.z-wrist.z])
    v2 = np.array([pink.x-wrist.x, pink.y-wrist.y, pink.z-wrist.z])
    normal = np.cross(v1, v2)
    z = normal[2]
    if label == "Left":
        z = -z
    return float(np.clip((z+0.04)/0.08, 0.0, 1.0))

class RayBurst:
    def __init__(self, origin, birth):
        self.origin = origin
        self.birth  = birth
        rng = np.random.default_rng()
        self.angles  = np.linspace(0, 2*math.pi, NUM_RAYS, endpoint=False) + rng.uniform(-0.18, 0.18, NUM_RAYS)
        self.lengths = rng.uniform(0.55, 1.0, NUM_RAYS) * RAY_MAX_LEN
        self.widths  = rng.integers(1, 4, NUM_RAYS)
        self.forks   = rng.random(NUM_RAYS) > 0.55

    def draw(self, frame, now):
        elapsed = now - self.birth
        if elapsed > RAY_DURATION:
            return False
        alpha = 1.0 if elapsed < RAY_FADE_START else 1.0-(elapsed-RAY_FADE_START)/(RAY_DURATION-RAY_FADE_START)
        ox, oy = self.origin
        overlay = frame.copy()
        for i, angle in enumerate(self.angles):
            length = self.lengths[i] * min(elapsed/0.06, 1.0)
            ex = int(ox + math.cos(angle)*length)
            ey = int(oy + math.sin(angle)*length)
            cv2.line(overlay, (ox,oy), (ex,ey), (30,60,255), self.widths[i]+2, cv2.LINE_AA)
            cv2.line(overlay, (ox,oy), (ex,ey), (200,220,255), max(1,self.widths[i]-1), cv2.LINE_AA)
            if self.forks[i]:
                ff = np.random.uniform(0.4, 0.75)
                fx = int(ox + math.cos(angle)*length*ff)
                fy = int(oy + math.sin(angle)*length*ff)
                fa = angle + np.random.uniform(-0.5, 0.5)
                fl = length * np.random.uniform(0.2, 0.45)
                cv2.line(overlay, (fx,fy), (int(fx+math.cos(fa)*fl), int(fy+math.sin(fa)*fl)), (0,80,255), 1, cv2.LINE_AA)
        r = int(12*min(elapsed/0.05,1.0))
        cv2.circle(overlay, (ox,oy), r+6, (0,20,180),   -1, cv2.LINE_AA)
        cv2.circle(overlay, (ox,oy), r,   (180,200,255), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)
        return True

def build_lut(val):
    x = np.arange(256, dtype=np.float32)
    if val >= 0:
        gamma = 1.0 - val*0.7
        lut = np.clip((x/255.0)**gamma*255, 0, 255)
    else:
        t   = -val
        dark = np.clip(x*(1.0-t*0.85), 0, 255)
        neg  = 255 - x
        lut  = np.clip(lerp(dark, neg, t*0.9), 0, 255)
    return lut.astype(np.uint8)

def apply_exposure(frame, val):
    lut = build_lut(val)
    b, g, r = cv2.split(frame)
    return cv2.merge([cv2.LUT(b,lut), cv2.LUT(g,lut), cv2.LUT(r,lut)])

def draw_hud(frame, exposure, palm_ratio, snaps):
    h, w = frame.shape[:2]
    bx, by, bw, bh = 20, h-60, 220, 18
    cv2.rectangle(frame, (bx,by), (bx+bw,by+bh), (40,40,40), -1)
    fill   = int((exposure+1)/2.0*bw)
    colour = (80,200,80) if exposure >= 0 else (80,80,220)
    cv2.rectangle(frame, (bx,by), (bx+fill,by+bh), colour, -1)
    cv2.rectangle(frame, (bx,by), (bx+bw,by+bh), (120,120,120), 1)
    cv2.putText(frame, f"Exposure: {exposure:+.2f}", (bx,by-6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220,220,220), 1, cv2.LINE_AA)
    px = bx+bw+20
    cv2.rectangle(frame, (px,by), (px+100,by+bh), (40,40,40), -1)
    cv2.rectangle(frame, (px,by), (px+int(palm_ratio*100),by+bh), (200,160,40), -1)
    cv2.rectangle(frame, (px,by), (px+100,by+bh), (120,120,120), 1)
    cv2.putText(frame, f"Palm: {palm_ratio:.2f}", (px,by-6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220,220,220), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Snaps: {snaps}", (w-140,36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,90,255), 2, cv2.LINE_AA)
    cv2.putText(frame, "SNAP = rays  |  FLIP hand = exposure", (20,28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160,160,160), 1, cv2.LINE_AA)

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    snap_detector     = SnapDetector()
    ray_bursts        = []
    snap_count        = 0
    exposure_val      = 0.0
    target_exposure   = 0.0
    palm_ratio_smooth = 0.5

    with mp_hands.Hands(max_num_hands=1,
                        min_detection_confidence=0.7,
                        min_tracking_confidence=0.6) as hands:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            now   = time.time()

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            palm_ratio = 0.5

            if result.multi_hand_landmarks:
                for hand_lms, hand_info in zip(result.multi_hand_landmarks, result.multi_handedness):
                    label = hand_info.classification[0].label
                    lms   = hand_lms.landmark

                    mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                        mp_draw.DrawingSpec((80,80,80), 1, 2),
                        mp_draw.DrawingSpec((60,60,60), 1))

                    if snap_detector.check(lms, w, h):
                        tx, ty = lm_xy(lms[4],  w, h)
                        mx, my = lm_xy(lms[12], w, h)
                        ray_bursts.append(RayBurst(((tx+mx)//2, (ty+my)//2), now))
                        snap_count += 1

                    palm_ratio = palm_facing_ratio(lms, label)

            palm_ratio_smooth = lerp(palm_ratio_smooth, palm_ratio, 0.12)
            target_exposure   = lerp(-1.0, 0.0, palm_ratio_smooth)
            exposure_val      = lerp(exposure_val, target_exposure, SMOOTH)

            frame      = apply_exposure(frame, exposure_val)
            ray_bursts = [rb for rb in ray_bursts if rb.draw(frame, now)]

            draw_hud(frame, exposure_val, palm_ratio_smooth, snap_count)

            cv2.imshow("Hand Tracker  |  Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()