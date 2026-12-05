#!/usr/bin/env python3
"""
VOXEL ARCHITECT v4.1 - bangun balok (voxel) 3D dengan gerakan tangan lewat webcam.

Install : pip install opencv-python mediapipe numpy
Jalankan: python voxel_architect.py        (tekan Q / ESC untuk keluar)
Model hand_landmarker.task diunduh otomatis saat pertama kali dijalankan.

GESTURE
  Pinch (jempol+telunjuk), tahan   : pasang voxel di posisi kursor
                                     (maju/mundurkan tangan = ganti kedalaman)
  Kepalan 1 tangan                 : GRASP, geser seluruh bangunan
  2 kepalan, tahan                 : HARD RESET
  2 telapak terbuka, tahan         : mode ROTATE (gerakkan kedua tangan)
  Jempol kiri ke bawah / ke atas   : UNDO / REDO
  Peace kiri                       : ganti warna voxel
  Peace kanan                      : mode DISCO (telapak kanan = stop)

Keyboard cadangan: R reset | Z undo | Y redo | C warna | S screenshot
"""
import colorsys
import itertools
import math
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = "hand_landmarker.task"
CAM_INDEX = 1
SWAP_HANDS = False    # ubah ke True jika tangan kiri/kanan terbaca terbalik
HOLD_TIME = 1.0       # detik menahan untuk reset / rotate
BUILD_HOLD = 0.35     # detik menahan pinch sebelum voxel pertama dipasang
COOLDOWN = 0.9        # jeda antar gesture undo/redo/warna/disco
PINCH_RATIO = 0.25    # jarak jempol-telunjuk / ukuran tangan; naikkan jika pinch sulit terdeteksi

# BGR untuk HUD
CYAN, WHITE = (255, 255, 0), (255, 255, 255)
RED, PURPLE, GREEN = (90, 90, 255), (255, 100, 180), (60, 255, 60)
PALETTE = [(57, 255, 20), (255, 230, 0), (0, 229, 255),
           (255, 64, 200), (255, 140, 0), (150, 110, 255)]  # RGB
FONT = cv2.FONT_HERSHEY_SIMPLEX

LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
         (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
         (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
TIPS = (4, 8, 12, 16, 20)

# kubus: 8 sudut, 6 sisi (indeks sudut, normal, kecerahan). Y positif = ke bawah.
CUBE = np.array(list(itertools.product((-.5, .5), repeat=3)), np.float32)
FACES = [((0, 1, 3, 2), (-1, 0, 0), .75), ((4, 5, 7, 6), (1, 0, 0), .85),
         ((0, 1, 5, 4), (0, -1, 0), 1.0), ((2, 3, 7, 6), (0, 1, 0), .6),
         ((0, 2, 6, 4), (0, 0, -1), .95), ((1, 3, 7, 5), (0, 0, 1), .5)]


# ------------------------------------------------------------------ tangan
class Hand:
    def __init__(self, label, lms, w, h):
        self.label = label
        self.p = np.array([[l.x * w, l.y * h] for l in lms], np.float32)
        self.size = self.d(0, 9) + 1e-6
        # jari terbuka bila ujungnya lebih jauh dari pergelangan daripada sendi PIP
        self.ext = [self.d(t, 0) > self.d(t - 2, 0) * 1.1 for t in (8, 12, 16, 20)]
        self.center = self.p[9]
        self.pinch_pt = (self.p[4] + self.p[8]) / 2

    def d(self, a, b):
        return float(np.linalg.norm(self.p[a] - self.p[b]))

    def gesture(self):
        n, s = sum(self.ext), self.size
        if self.d(4, 8) < PINCH_RATIO * s and self.d(4, 9) > .5 * s:
            return "PINCH"
        if n == 0:                                     # jari lain mengepal
            dx, dy = self.p[4] - self.p[2]             # arah jempol (MCP -> ujung)
            if abs(dy) > 1.3 * abs(dx) and abs(dy) > .4 * s:
                return "THUMB_UP" if dy < 0 else "THUMB_DOWN"
        if self.ext[0] and self.ext[1] and not (self.ext[2] or self.ext[3]):
            return "VICTORY"
        if n == 4:
            return "PALM"
        return "FIST" if n == 0 else "OTHER"


class HandTracker:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            print("Mengunduh model hand_landmarker.task ...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=.6, min_hand_presence_confidence=.6,
            min_tracking_confidence=.5)
        self.lm = vision.HandLandmarker.create_from_options(opts)
        self.t0, self.last = time.time(), -1

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ts = max(int((time.time() - self.t0) * 1000), self.last + 1)
        self.last = ts
        res = self.lm.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        h, w = frame.shape[:2]
        hands = [Hand(hd[0].category_name, lms, w, h)
                 for lms, hd in zip(res.hand_landmarks, res.handedness)]
        return assign_labels(hands)


def assign_labels(hands):
    if SWAP_HANDS:
        for x in hands:
            x.label = "Left" if x.label == "Right" else "Right"
    if len(hands) == 2 and hands[0].label == hands[1].label:
        a, b = sorted(hands, key=lambda x: x.p[0][0])  # frame di-mirror: kiri layar = tangan kiri
        a.label, b.label = "Left", "Right"
    return hands


class Hold:
    """Timer 'tahan gesture' dengan toleransi kedip 0.3 detik."""
    def __init__(self, need):
        self.need, self.v, self.miss, self.done = need, 0.0, 0.0, False

    def update(self, active, dt):
        if active:
            self.miss = 0.0
            if not self.done:
                self.v = min(1.0, self.v + dt / self.need)
                if self.v >= 1.0:
                    self.done = True
                    return True
        else:
            self.miss += dt
            if self.miss > .3:
                self.v, self.done = 0.0, False
        return False


# ------------------------------------------------------------------ render 3D
def rotation(yaw, pitch):
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    return rx @ ry


def cube_polys(center, R, cell, anchor):
    """Poligon layar tiap sisi yang menghadap kamera."""
    xy = ((CUBE * cell) @ R.T + center)[:, :2] + anchor
    xy = xy.astype(np.int32)
    return [(xy[list(idx)], sh) for idx, n, sh in FACES if (R @ np.array(n, np.float32))[2] < 0]


def draw_voxels(frame, voxels, R, anchor, cell):
    if not voxels:
        return
    cam = np.array([v[0] for v in voxels], np.float32) @ R.T * cell
    overlay, edges = frame.copy(), []
    for i in np.argsort(-cam[:, 2]):                   # painter: jauh dulu
        bgr = voxels[i][1][::-1]
        for poly, sh in cube_polys(cam[i], R, cell, anchor):
            cv2.fillPoly(overlay, [poly], tuple(int(c * sh) for c in bgr))
            edges.append((poly, bgr))
    cv2.addWeighted(overlay, .4, frame, .6, 0, frame)
    for poly, bgr in edges:
        cv2.polylines(frame, [poly], True, bgr, 1, cv2.LINE_AA)


def draw_hand(frame, hd):
    pts = hd.p.astype(int)
    for a, b in LINKS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (220, 230, 0), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        if i in TIPS:
            cv2.rectangle(frame, (x - 5, y - 5), (x + 5, y + 5), (255, 255, 0), 2)
        else:
            cv2.circle(frame, (x, y), 2, (255, 255, 255), -1)


# ------------------------------------------------------------------ aplikasi
class App:
    def __init__(self):
        self.world, self.undo, self.redo = {}, [], []
        self.color_i, self.disco = 0, False
        self.yaw, self.pitch = .35, -.25
        self.offset = np.zeros(2, np.float32)
        self.t, self.cool, self.flash_txt, self.flash_until = 0.0, {}, "", 0.0
        self.hold = {"reset": Hold(HOLD_TIME), "rotate": Hold(HOLD_TIME), "build": Hold(BUILD_HOLD)}
        self.rotating, self.rot_miss, self.rot_prev = False, 0.0, None
        self.grasp_prev, self.last_cell, self.base_size = None, None, None
        self.state, self.ring, self.ghost = "BIO_LINK: SCANNING", None, None
        self.cell, self.anchor, self.R = 40, np.zeros(2, np.float32), rotation(0, 0)

    # --- operasi dunia voxel
    def place(self, c):
        if c not in self.world:
            self.world[c] = PALETTE[self.color_i % len(PALETTE)]
            self.undo.append(c)
            self.redo.clear()

    def do_undo(self):
        if self.undo:
            c = self.undo.pop()
            self.redo.append((c, self.world.pop(c)))

    def do_redo(self):
        if self.redo:
            c, col = self.redo.pop()
            self.world[c] = col
            self.undo.append(c)

    def reset(self):
        self.world.clear(); self.undo.clear(); self.redo.clear()
        self.offset[:] = 0
        self.yaw, self.pitch = .35, -.25

    def flash(self, txt, secs=1.2):
        self.flash_txt, self.flash_until = txt, self.t + secs

    def ready(self, name):
        if self.t - self.cool.get(name, -9) < COOLDOWN:
            return False
        self.cool[name] = self.t
        return True

    def pick(self, pt, gz):
        """Titik layar -> sel grid pada bidang z=gz (memperhitungkan rotasi)."""
        Rt, d = self.R.T, np.asarray(pt, np.float32) - self.anchor
        t = 0.0
        if abs(Rt[2, 2]) > .25:
            t = (gz * self.cell - Rt[2, 0] * d[0] - Rt[2, 1] * d[1]) / Rt[2, 2]
        g = Rt @ np.array([d[0], d[1], t], np.float32) / self.cell
        return tuple(int(round(v)) for v in g)

    # --- logika per frame
    def update(self, hands, dt, size):
        w, h = size
        self.t += dt
        self.cell = max(20, int(min(w, h) / 15))
        self.anchor = np.array([w * .5, h * .55], np.float32) + self.offset
        self.R = rotation(self.yaw, self.pitch)
        self.ring = self.ghost = None
        gs = [(x, x.gesture()) for x in hands]
        both = lambda g: len(gs) == 2 and all(k == g for _, k in gs)
        mid = np.mean([x.center for x in hands], axis=0) if hands else None
        state = "BIO_LINK: NAVIGATING" if hands else "BIO_LINK: SCANNING"

        fire_reset = self.hold["reset"].update(both("FIST"), dt)
        fire_rot = self.hold["rotate"].update(both("PALM") and not self.rotating, dt)

        if fire_reset:
            self.reset(); self.flash("SYSTEM: HARD_RESET COMPLETE", 2.0)
        if fire_rot:
            self.rotating, self.rot_miss, self.rot_prev = True, 0.0, None

        if self.rotating:
            state = "SYSTEM: GLOBAL_ROTATE ACTIVE"
            if both("PALM"):
                self.rot_miss = 0.0
                if self.rot_prev is not None:
                    dx, dy = mid - self.rot_prev
                    self.yaw -= dx / w * 5
                    self.pitch = float(np.clip(self.pitch + dy / h * 5, -1.4, 1.4))
                self.rot_prev = mid
            else:
                self.rot_prev = None
                self.rot_miss += dt
                self.rotating = self.rot_miss <= .5
        elif both("FIST"):
            state = "SYSTEM: HOLD TO RESET..."
            self.ring = (mid, self.hold["reset"].v)
        elif both("PALM"):
            state = "SYSTEM: HOLD TO ENABLE ROTATION..."
            self.ring = (mid, self.hold["rotate"].v)
        else:
            state = self.single_hand(gs, dt, state)

        self.state = self.flash_txt if self.t < self.flash_until else state

    def single_hand(self, gs, dt, state):
        for hd, g in gs:
            left = hd.label == "Left"
            if left and g == "THUMB_UP" and self.ready("redo"):
                self.do_redo(); self.flash("SYSTEM: REDO")
            elif left and g == "THUMB_DOWN" and self.ready("undo"):
                self.do_undo(); self.flash("SYSTEM: UNDO")
            elif left and g == "VICTORY" and self.ready("color"):
                self.color_i += 1; self.flash("SYSTEM: COLOR_SHIFT")
            elif not left and g == "VICTORY" and not self.disco and self.ready("disco"):
                self.disco = True; self.flash("SYSTEM: DISCO_MODE ON")
            elif not left and g == "PALM" and self.disco:
                self.disco = False; self.flash("SYSTEM: DISCO_MODE OFF")

        pinchers = [x for x, g in gs if g == "PINCH"]
        fists = [x for x, g in gs if g == "FIST"]
        b = self.hold["build"]
        if pinchers:
            hd = max(pinchers, key=lambda x: x.label == "Right")
            if self.base_size is None:
                self.base_size = hd.size
            # tangan mendekat kamera (lebih besar) = z lebih kecil (ke arah penonton)
            gz = int(np.clip(-round((hd.size / self.base_size - 1) * 6), -4, 4))
            cell = self.pick(hd.pinch_pt, gz)
            self.ghost = cell
            fired = b.update(True, dt)
            if fired or (b.done and cell != self.last_cell):
                self.place(cell); self.last_cell = cell
            if b.done:
                return "INTENT: BUILD"
            self.ring = (hd.pinch_pt, b.v)
            return "INTENT: BUILD_SYNCING..."
        b.update(False, dt)
        self.base_size = self.last_cell = None
        if len(fists) == 1:
            c = fists[0].center
            if self.grasp_prev is not None:
                self.offset += c - self.grasp_prev
            self.grasp_prev = c
            return "BIO_LINK: GRASPED"
        self.grasp_prev = None
        return state

    # --- gambar
    def draw(self, frame, hands):
        vox = []
        for i, (c, rgb) in enumerate(self.world.items()):
            if self.disco:
                rgb = tuple(int(255 * v) for v in
                            colorsys.hsv_to_rgb((self.t * .35 + i * .06) % 1, .45, 1.0))
            vox.append((c, rgb))
        draw_voxels(frame, vox, self.R, self.anchor, self.cell)
        if self.ghost:
            ctr = (np.array(self.ghost, np.float32) @ self.R.T) * self.cell
            for poly, _ in cube_polys(ctr, self.R, self.cell, self.anchor):
                cv2.polylines(frame, [poly], True, WHITE, 2, cv2.LINE_AA)
        for hd in hands:
            draw_hand(frame, hd)
        if self.ring:
            (x, y), v = self.ring
            r = int(self.cell * .45)
            cv2.circle(frame, (int(x), int(y)), r, (90, 90, 0), 1, cv2.LINE_AA)
            cv2.ellipse(frame, (int(x), int(y)), (r, r), 0, -90, -90 + 360 * v, CYAN, 3, cv2.LINE_AA)
        self.hud(frame)

    def hud(self, frame):
        fs = .42 + .00012 * frame.shape[1]
        lh = int(40 * fs)
        rows = [[("BIO_SYNC: ARCHITECT_OS_v4.1", CYAN)],
                [("STATE: ", CYAN), (self.state, WHITE)],
                [("VOXELS: ", CYAN), (str(len(self.world)), WHITE)],
                [("2 FISTS: HOLD TO RESET | 2 PALMS: HOLD TO ROTATE", RED)],
                [("L-THUMB DOWN: UNDO | L-THUMB UP: REDO", PURPLE)],
                [("L-VICTORY: VOXEL COLOR | R-VICTORY: DISCO (PALM TO STOP)", GREEN)]]
        width = max(sum(cv2.getTextSize(t, FONT, fs, 1)[0][0] for t, _ in r) for r in rows) + 24
        ov = frame.copy()
        cv2.rectangle(ov, (8, 8), (8 + width, 16 + lh * len(rows)), (0, 0, 0), -1)
        cv2.addWeighted(ov, .75, frame, .25, 0, frame)
        for i, row in enumerate(rows):
            x, y = 20, 8 + lh * (i + 1)
            for txt, col in row:
                cv2.putText(frame, txt, (x, y), FONT, fs, col, 1, cv2.LINE_AA)
                x += cv2.getTextSize(txt, FONT, fs, 1)[0][0]
        sw = PALETTE[self.color_i % len(PALETTE)][::-1]
        cv2.rectangle(frame, (width - 20, 8 + lh * 2 + 2), (width - 4, 8 + lh * 2 + 2 + lh // 2), sw, -1)


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise SystemExit("Webcam tidak bisa dibuka. Ubah CAM_INDEX di bagian atas file.")
    tracker, app, last = HandTracker(), App(), time.time()
    win = "Voxel Architect v4.1"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                       # mirror seperti cermin
        hands = tracker.detect(frame)
        now = time.time()
        app.update(hands, min(max(now - last, .001), .1), (frame.shape[1], frame.shape[0]))
        last = now
        app.draw(frame, hands)
        cv2.imshow(win, frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        elif k == ord("r"): app.reset()
        elif k == ord("z"): app.do_undo()
        elif k == ord("y"): app.do_redo()
        elif k == ord("c"): app.color_i += 1
        elif k == ord("s"): cv2.imwrite(f"voxel_{int(now)}.png", frame)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()