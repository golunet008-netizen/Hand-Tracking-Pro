"""
╔══════════════════════════════════════════════════════════╗
║     HAND TRACKING PRO  —  Advanced Gesture Control       ║
║     Features: Air Canvas, Gesture Commands, Smart UI     ║
╚══════════════════════════════════════════════════════════╝

REQUIREMENTS:
    pip install pygame opencv-python mediapipe numpy

CONTROLS:
    ESC / Q     → Quit
    C           → Toggle camera
    SPACE       → Clear canvas
    1-4         → Switch color (Red / Green / Blue / Yellow)
    S           → Save canvas screenshot
    TAB         → Cycle UI mode (Dashboard / Canvas / Fullscreen)
"""

import pygame
import sys
import cv2
import numpy as np
import mediapipe as mp
from pygame.locals import *
from collections import deque
import time
import math
import os
import urllib.request

# ─────────────────────────────────────────────
#  MEDIAPIPE SETUP
#  Uses the Tasks API (mediapipe >= 0.10)
#  Auto-downloads hand_landmarker.task on first run
# ─────────────────────────────────────────────

MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

def _ensure_model():
    """Download the model file if not present next to the script."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, MODEL_FILENAME)
    if not os.path.exists(path):
        print(f"[MediaPipe] Downloading model (~8 MB) → {path}")
        try:
            urllib.request.urlretrieve(MODEL_URL, path)
            print("[MediaPipe] Download complete.")
        except Exception as exc:
            print(f"\n[ERROR] Could not download model: {exc}")
            print("Please download it manually from:\n  " + MODEL_URL)
            print(f"and save it as:\n  {path}\n")
            sys.exit(1)
    return path


# Simple point class so the rest of the code is API-agnostic
class LMPoint:
    __slots__ = ("x", "y", "z")
    def __init__(self, x, y, z=0.0):
        self.x = x; self.y = y; self.z = z

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
WINDOW_W, WINDOW_H = 1280, 720
FPS_TARGET = 30
CAM_W, CAM_H = 640, 480

# Gesture hold time (seconds) to confirm a command
GESTURE_CONFIRM_TIME = 0.6

# Drawing smoothing: higher = smoother but more lag
SMOOTH_FACTOR = 0.6

# ─────────────────────────────────────────────
#  COLOUR PALETTE  (dark cyberpunk theme)
# ─────────────────────────────────────────────
C = {
    "bg":           (8,   12,  20),
    "panel":        (14,  20,  32),
    "panel_light":  (20,  28,  44),
    "border":       (35,  50,  75),
    "border_glow":  (0,   200, 180),
    "accent":       (0,   220, 190),
    "accent2":      (100, 80,  255),
    "accent3":      (255, 80,  120),
    "white":        (230, 240, 255),
    "gray":         (90,  110, 140),
    "gray_light":   (140, 160, 190),
    "success":      (60,  220, 120),
    "warning":      (255, 190, 60),
    "danger":       (220, 70,  60),
    "draw_red":     (255, 80,  80),
    "draw_green":   (80,  255, 140),
    "draw_blue":    (80,  160, 255),
    "draw_yellow":  (255, 220, 60),
}

DRAW_COLORS = [C["draw_red"], C["draw_green"], C["draw_blue"], C["draw_yellow"]]
DRAW_COLOR_NAMES = ["Red", "Green", "Blue", "Yellow"]

# ─────────────────────────────────────────────
#  LANDMARK INDICES
# ─────────────────────────────────────────────
FINGER_TIPS  = [4, 8, 12, 16, 20]
FINGER_PIPS  = [3, 6, 10, 14, 18]   # used for thumb vs others

# ─────────────────────────────────────────────
#  GESTURE DEFINITIONS
# ─────────────────────────────────────────────
GESTURES = {
    "✊ Fist":       {"desc": "Clear canvas",       "fingers": [0,0,0,0,0]},
    "🖐 Open Palm":  {"desc": "Pause drawing",      "fingers": [1,1,1,1,1]},
    "☝ Pointing":   {"desc": "Draw mode",          "fingers": [0,1,0,0,0]},
    "✌ Peace":      {"desc": "Erase mode",         "fingers": [0,1,1,0,0]},
    "🤙 Call Me":   {"desc": "Save screenshot",    "fingers": [1,1,0,0,1]},
    "👍 Thumbs Up":  {"desc": "Next color",         "fingers": [1,0,0,0,0]},
    "🤘 Rock":       {"desc": "Undo last stroke",   "fingers": [0,1,0,0,1]},
    "🤏 Pinch":      {"desc": "Adjust brush size",  "fingers": "pinch"},
}

# ─────────────────────────────────────────────
#  APP STATE
# ─────────────────────────────────────────────
class AppState:
    def __init__(self):
        # Camera
        self.camera_on = True
        self.frame = None

        # Tracking
        self.hand_count = 0
        self.landmarks  = []       # list of (x,y,z) normalized for hand 0
        self.raw_lm     = None     # raw mediapipe result

        # Gesture
        self.gesture_name  = "—"
        self.gesture_desc  = ""
        self.confidence    = 0.0
        self.gesture_hold_start = 0.0
        self.pending_gesture    = ""
        self.last_confirmed     = ""

        # Drawing
        self.draw_mode      = False
        self.erase_mode     = False
        self.draw_color_idx = 0
        self.brush_size     = 6
        self.strokes        = []          # list of stroke dicts
        self.current_stroke = []
        self.undo_stack     = []

        # Finger tip position (smoothed, screen coords on canvas)
        self.finger_tip     = None
        self.prev_tip       = None
        self.smooth_tip     = None

        # Pinch
        self.pinch_dist_base = None

        # FPS
        self.fps          = 0
        self._fps_frames  = 0
        self._fps_time    = time.time()

        # UI
        self.ui_mode      = 0   # 0=dashboard, 1=canvas focus
        self.status_msgs  = deque(maxlen=5)
        self.saved        = False
        self.save_flash   = 0

        # Stats
        self.total_strokes   = 0
        self.gestures_seen   = {}

    def tick_fps(self):
        self._fps_frames += 1
        now = time.time()
        if now - self._fps_time >= 1.0:
            self.fps = self._fps_frames
            self._fps_frames = 0
            self._fps_time = now

    def log(self, msg, color=None):
        self.status_msgs.appendleft({"text": msg, "t": time.time(), "color": color or C["accent"]})

    @property
    def draw_color(self):
        return DRAW_COLORS[self.draw_color_idx]


# ─────────────────────────────────────────────
#  GESTURE RECOGNISER
# ─────────────────────────────────────────────
def fingers_up(lm):
    """Return list of 5 booleans (thumb, index, middle, ring, pinky)."""
    if not lm:
        return [False]*5
    up = []
    # Thumb: compare tip x vs IP joint (mirrored feed)
    up.append(lm[4][0] < lm[3][0])
    # Other fingers: tip y < PIP y  (smaller y = higher on screen)
    for tip, pip in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
        up.append(lm[tip][1] < lm[pip][1])
    return up

def pinch_distance(lm):
    if not lm:
        return None
    t = lm[4][:2]
    i = lm[8][:2]
    return math.hypot(t[0]-i[0], t[1]-i[1])

def recognize(lm):
    if not lm:
        return "—", "", 0.0

    up = fingers_up(lm)
    up_int = [int(b) for b in up]
    pd = pinch_distance(lm)

    # Pinch check first
    if pd is not None and pd < 0.07:
        return "🤏 Pinch", "Adjust brush size", 0.90

    for name, info in GESTURES.items():
        if info["fingers"] == "pinch":
            continue
        if info["fingers"] == up_int:
            return name, info["desc"], 0.93

    # Partial match scoring
    best, best_score = "—", 0
    for name, info in GESTURES.items():
        if info["fingers"] == "pinch":
            continue
        score = sum(a==b for a,b in zip(info["fingers"], up_int)) / 5
        if score > best_score:
            best, best_score = name, score

    return best, GESTURES.get(best, {}).get("desc", ""), round(best_score, 2)


# ─────────────────────────────────────────────
#  DRAWING HELPERS
# ─────────────────────────────────────────────
def lerp2(a, b, t):
    if a is None: return b
    return (a[0] + (b[0]-a[0])*t, a[1] + (b[1]-a[1])*t)

def draw_rounded_rect(surf, color, rect, radius=12, alpha=255, border=0, border_color=None):
    x, y, w, h = rect
    shape = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(shape, (*color, alpha), (0, 0, w, h), border_radius=radius)
    if border and border_color:
        pygame.draw.rect(shape, (*border_color, alpha), (0, 0, w, h), border, border_radius=radius)
    surf.blit(shape, (x, y))

def draw_text(surf, text, pos, font, color, anchor="topleft", alpha=255):
    s = font.render(text, True, color)
    if alpha < 255:
        s.set_alpha(alpha)
    r = s.get_rect(**{anchor: pos})
    surf.blit(s, r)
    return r

def glow_circle(surf, color, pos, radius, layers=4):
    for i in range(layers, 0, -1):
        alpha = int(60 * (i / layers))
        r = radius + i * 3
        gsurf = pygame.Surface((r*2+2, r*2+2), pygame.SRCALPHA)
        pygame.draw.circle(gsurf, (*color, alpha), (r+1, r+1), r)
        surf.blit(gsurf, (pos[0]-r-1, pos[1]-r-1))
    pygame.draw.circle(surf, color, pos, radius)

def pill(surf, text, pos, font, bg, fg, padding=(10, 5)):
    ts = font.render(text, True, fg)
    w = ts.get_width() + padding[0]*2
    h = ts.get_height() + padding[1]*2
    draw_rounded_rect(surf, bg, (pos[0], pos[1], w, h), radius=h//2)
    surf.blit(ts, (pos[0]+padding[0], pos[1]+padding[1]))
    return w


# ─────────────────────────────────────────────
#  PANEL RENDERERS
# ─────────────────────────────────────────────
def render_camera_panel(surf, state, cam_rect, fonts):
    px, py, pw, ph = cam_rect
    # Border glow when hand detected
    border_col = C["border_glow"] if state.hand_count else C["border"]
    draw_rounded_rect(surf, C["panel"], cam_rect, radius=14, border=2, border_color=border_col)

    if state.frame is not None:
        # Scale and blit webcam frame
        frame_surf = pygame.surfarray.make_surface(np.rot90(state.frame))
        scaled = pygame.transform.scale(frame_surf, (pw-4, ph-4))
        surf.blit(scaled, (px+2, py+2))
        # Rounded mask overlay (just redraw border on top)
        draw_rounded_rect(surf, (0,0,0), cam_rect, radius=14, alpha=0, border=2, border_color=border_col)

    # Draw/Erase mode overlay badge
    if state.draw_mode:
        pill(surf, "● DRAW", (px+10, py+10), fonts["xs"], C["accent"], C["bg"], (8,4))
    elif state.erase_mode:
        pill(surf, "◌ ERASE", (px+10, py+10), fonts["xs"], C["danger"], C["bg"], (8,4))

    # FPS badge top right
    fps_text = f"{state.fps} FPS"
    draw_text(surf, fps_text, (px+pw-10, py+10), fonts["xs"], C["gray"], anchor="topright")


def render_gesture_panel(surf, state, rect, fonts):
    px, py, pw, ph = rect
    draw_rounded_rect(surf, C["panel"], rect, radius=14, border=1, border_color=C["border"])

    # Title
    draw_text(surf, "GESTURE", (px+18, py+14), fonts["label"], C["gray"])

    # Big gesture emoji + name
    name = state.gesture_name
    conf = state.confidence
    emoji = name.split()[0] if name != "—" else "—"
    label = " ".join(name.split()[1:]) if len(name.split()) > 1 else name

    color = C["accent"] if conf > 0.85 else (C["warning"] if conf > 0.6 else C["gray"])
    draw_text(surf, emoji, (px + pw//2, py + 62), fonts["big"], color, anchor="center")
    draw_text(surf, label.upper(), (px + pw//2, py + 110), fonts["medium"], color, anchor="center")

    # Description
    if state.gesture_desc:
        draw_text(surf, state.gesture_desc, (px + pw//2, py + 134), fonts["small"], C["gray_light"], anchor="center")

    # Confidence bar
    bar_x, bar_y = px+18, py+158
    bar_w = pw - 36
    pygame.draw.rect(surf, C["panel_light"], (bar_x, bar_y, bar_w, 6), border_radius=3)
    fill = int(bar_w * conf)
    if fill > 0:
        pygame.draw.rect(surf, color, (bar_x, bar_y, fill, 6), border_radius=3)
    draw_text(surf, f"{int(conf*100)}%", (px+pw-18, bar_y-2), fonts["xs"], C["gray"], anchor="topright")

    # Hold progress arc (confirm gesture)
    if state.pending_gesture and state.gesture_hold_start:
        elapsed = time.time() - state.gesture_hold_start
        progress = min(elapsed / GESTURE_CONFIRM_TIME, 1.0)
        cx, cy = px + pw - 28, py + 14
        r = 10
        pygame.draw.circle(surf, C["panel_light"], (cx, cy), r, 2)
        if progress > 0:
            arc_rect = pygame.Rect(cx-r, cy-r, r*2, r*2)
            end_angle = -math.pi/2 + 2*math.pi * progress
            pygame.draw.arc(surf, C["accent"], arc_rect, -math.pi/2, end_angle, 2)


def render_canvas_panel(surf, state, rect, fonts):
    px, py, pw, ph = rect
    draw_rounded_rect(surf, C["panel"], rect, radius=14, border=1, border_color=C["border"])
    draw_text(surf, "AIR CANVAS", (px+18, py+14), fonts["label"], C["gray"])

    # Clip drawing to canvas area
    canvas_area = pygame.Rect(px+2, py+36, pw-4, ph-38)
    old_clip = surf.get_clip()
    surf.set_clip(canvas_area)

    # Draw all completed strokes
    for stroke in state.strokes:
        pts = stroke["pts"]
        col = stroke["color"]
        size = stroke["size"]
        if len(pts) >= 2:
            pygame.draw.lines(surf, col, False, [(int(p[0]), int(p[1])) for p in pts], size)
        elif len(pts) == 1:
            pygame.draw.circle(surf, col, (int(pts[0][0]), int(pts[0][1])), size//2)

    # Draw active stroke
    if state.current_stroke:
        pts = state.current_stroke
        col = state.draw_color
        size = state.brush_size
        if len(pts) >= 2:
            pygame.draw.lines(surf, col, False, [(int(p[0]), int(p[1])) for p in pts], size)

    # Draw finger cursor
    if state.smooth_tip:
        tip = (int(state.smooth_tip[0]), int(state.smooth_tip[1]))
        if state.draw_mode:
            glow_circle(surf, state.draw_color, tip, state.brush_size//2 + 3)
        elif state.erase_mode:
            pygame.draw.circle(surf, C["danger"], tip, 14, 2)
        else:
            pygame.draw.circle(surf, C["accent"], tip, 6, 2)
            pygame.draw.circle(surf, C["white"], tip, 2)

    surf.set_clip(old_clip)


def render_controls_panel(surf, state, rect, fonts):
    px, py, pw, ph = rect
    draw_rounded_rect(surf, C["panel"], rect, radius=14, border=1, border_color=C["border"])
    draw_text(surf, "CONTROLS", (px+18, py+14), fonts["label"], C["gray"])

    rows = [
        ("☝", "Point", "Draw"),
        ("✌", "Peace", "Erase"),
        ("✊", "Fist", "Clear"),
        ("👍", "Thumb", "Next color"),
        ("🤘", "Rock", "Undo"),
        ("🤏", "Pinch", "Brush size"),
    ]
    for i, (icon, g, action) in enumerate(rows):
        ry = py + 42 + i * 30
        draw_text(surf, icon, (px+18, ry), fonts["small"], C["white"])
        draw_text(surf, g, (px+48, ry), fonts["small"], C["gray_light"])
        draw_text(surf, action, (px+pw-18, ry), fonts["small"], C["accent"], anchor="topright")


def render_palette_panel(surf, state, rect, fonts):
    px, py, pw, ph = rect
    draw_rounded_rect(surf, C["panel"], rect, radius=14, border=1, border_color=C["border"])
    draw_text(surf, "COLOR", (px+18, py+10), fonts["label"], C["gray"])

    swatch_size = 22
    spacing = (pw - 36) // len(DRAW_COLORS)
    for i, col in enumerate(DRAW_COLORS):
        sx = px + 18 + i * spacing
        sy = py + 34
        if i == state.draw_color_idx:
            # Glow ring
            pygame.draw.circle(surf, col, (sx+11, sy+11), 14, 2)
        pygame.draw.circle(surf, col, (sx+11, sy+11), 10)

    # Brush size indicator
    bx = px + pw//2
    by = py + 76
    pygame.draw.circle(surf, state.draw_color, (bx, by), max(2, state.brush_size//2))
    draw_text(surf, f"Size: {state.brush_size}", (bx+16, by-8), fonts["xs"], C["gray"])


def render_stats_panel(surf, state, rect, fonts):
    px, py, pw, ph = rect
    draw_rounded_rect(surf, C["panel"], rect, radius=14, border=1, border_color=C["border"])

    stats = [
        ("STROKES", str(state.total_strokes)),
        ("HANDS",   str(state.hand_count)),
        ("FPS",     str(state.fps)),
    ]
    col_w = pw // len(stats)
    for i, (label, val) in enumerate(stats):
        cx = px + i * col_w + col_w // 2
        cy = py + ph // 2
        draw_text(surf, val, (cx, cy - 10), fonts["medium"], C["accent"], anchor="center")
        draw_text(surf, label, (cx, cy + 14), fonts["xs"], C["gray"], anchor="center")
        if i > 0:
            pygame.draw.line(surf, C["border"], (px + i*col_w, py+10), (px + i*col_w, py+ph-10))


def render_status_log(surf, state, pos, fonts):
    x, y = pos
    for i, msg in enumerate(list(state.status_msgs)[:4]):
        age = time.time() - msg["t"]
        alpha = max(0, int(255 * (1 - age / 4.0)))
        if alpha <= 0:
            continue
        draw_text(surf, msg["text"], (x, y + i*22), fonts["xs"], msg["color"], alpha=alpha)


def render_save_flash(surf, state, fonts):
    if state.save_flash > 0:
        alpha = min(255, int(state.save_flash * 3))
        s = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        s.fill((255, 255, 255, min(80, alpha)))
        surf.blit(s, (0, 0))
        draw_text(surf, "💾  Canvas Saved!", (WINDOW_W//2, WINDOW_H//2),
                  fonts["medium"], C["accent"], anchor="center")
        state.save_flash -= 3


def render_landmark_overlay(surf, state, cam_rect, fonts):
    """Draw skeleton overlay on camera feed."""
    px, py, pw, ph = cam_rect
    lm = state.landmarks
    if not lm:
        return

    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17),
    ]

    def to_screen(n):
        return (int(px + n[0] * (pw-4) + 2),
                int(py + n[1] * (ph-4) + 2))

    # Connections
    for a, b in connections:
        if a < len(lm) and b < len(lm):
            pa = to_screen(lm[a])
            pb = to_screen(lm[b])
            pygame.draw.line(surf, (*C["accent"], 160), pa, pb, 1)

    # Joints
    for i, n in enumerate(lm):
        pos = to_screen(n)
        col = C["accent3"] if i in FINGER_TIPS else C["accent"]
        pygame.draw.circle(surf, col, pos, 3 if i in FINGER_TIPS else 2)


# ─────────────────────────────────────────────
#  COORDINATE MAPPING
# ─────────────────────────────────────────────
def lm_to_canvas_pos(lm_pt, canvas_rect):
    """Map normalized landmark to canvas pixel position."""
    px, py, pw, ph = canvas_rect
    x = px + 2 + lm_pt[0] * (pw - 4)
    y = py + 36 + lm_pt[1] * (ph - 38)
    return (x, y)


# ─────────────────────────────────────────────
#  GESTURE ACTION HANDLER
# ─────────────────────────────────────────────
def apply_gesture(state, gesture):
    if gesture == "✊ Fist":
        state.strokes.clear()
        state.current_stroke.clear()
        state.total_strokes = 0
        state.draw_mode = False
        state.log("Canvas cleared  ✊", C["danger"])

    elif gesture == "🖐 Open Palm":
        state.draw_mode = False
        state.erase_mode = False
        state.log("Drawing paused  🖐", C["gray_light"])

    elif gesture == "☝ Pointing":
        state.draw_mode = True
        state.erase_mode = False
        state.log("Draw mode ON  ☝", C["accent"])

    elif gesture == "✌ Peace":
        state.erase_mode = True
        state.draw_mode = False
        state.log("Erase mode ON  ✌", C["warning"])

    elif gesture == "👍 Thumbs Up":
        state.draw_color_idx = (state.draw_color_idx + 1) % len(DRAW_COLORS)
        state.log(f"Color: {DRAW_COLOR_NAMES[state.draw_color_idx]}  👍", DRAW_COLORS[state.draw_color_idx])

    elif gesture == "🤘 Rock":
        if state.strokes:
            state.undo_stack.append(state.strokes.pop())
            state.total_strokes = max(0, state.total_strokes-1)
            state.log("Undo  🤘", C["accent2"])

    elif gesture == "🤙 Call Me":
        save_canvas(state)

    state.last_confirmed = gesture
    state.gestures_seen[gesture] = state.gestures_seen.get(gesture, 0) + 1


def save_canvas(state):
    fname = f"canvas_{int(time.time())}.png"
    pygame.image.save(pygame.display.get_surface(), fname)
    state.log(f"Saved: {fname}  💾", C["success"])
    state.save_flash = 90


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H), pygame.RESIZABLE)
    pygame.display.set_caption("Hand Tracking Pro  •  Air Canvas")
    clock = pygame.time.Clock()

    # Fonts
    fonts = {
        "big":    pygame.font.SysFont("Segoe UI Emoji", 36),
        "medium": pygame.font.SysFont("Arial", 22, bold=True),
        "small":  pygame.font.SysFont("Arial", 16),
        "xs":     pygame.font.SysFont("Arial", 13),
        "label":  pygame.font.SysFont("Arial", 11, bold=True),
    }

    state = AppState()

    # ── MediaPipe Tasks API setup (mediapipe >= 0.10) ──
    model_path = _ensure_model()

    from mediapipe.tasks import python as _mp_python
    from mediapipe.tasks.python import vision as _mp_vision

    _options = _mp_vision.HandLandmarkerOptions(
        base_options=_mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=_mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.70,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.60,
    )
    _detector = _mp_vision.HandLandmarker.create_from_options(_options)
    _frame_ts = 0  # running millisecond counter for VIDEO mode

    def process_frame(rgb_frame):
        """Process one RGB frame → list of hands, each hand is list of LMPoint."""
        nonlocal _frame_ts
        _frame_ts += int(1000 / FPS_TARGET)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = _detector.detect_for_video(mp_img, _frame_ts)
        out = []
        if result.hand_landmarks:
            for hand in result.hand_landmarks:
                out.append([LMPoint(lm.x, lm.y, lm.z) for lm in hand])
        return out

    # ── Webcam ──
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    state.log("Hand Tracking Pro started!", C["accent"])
    state.log("Point ☝ to start drawing", C["gray_light"])

    running = True
    while running:
        dt = clock.tick(FPS_TARGET)
        state.tick_fps()
        now = time.time()

        # ── EVENTS ──────────────────────────────
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == KEYDOWN:
                if event.key in (K_ESCAPE, K_q):
                    running = False
                elif event.key == K_c:
                    state.camera_on = not state.camera_on
                    state.log("Camera " + ("ON" if state.camera_on else "OFF"), C["accent"])
                elif event.key == K_SPACE:
                    state.strokes.clear()
                    state.current_stroke.clear()
                    state.total_strokes = 0
                    state.log("Canvas cleared  [SPACE]", C["danger"])
                elif event.key == K_s:
                    save_canvas(state)
                elif event.key == K_TAB:
                    state.ui_mode = (state.ui_mode + 1) % 2
                elif event.key == K_z:
                    if state.strokes:
                        state.undo_stack.append(state.strokes.pop())
                        state.total_strokes = max(0, state.total_strokes-1)
                elif event.key in (K_1, K_2, K_3, K_4):
                    idx = event.key - K_1
                    if idx < len(DRAW_COLORS):
                        state.draw_color_idx = idx
                        state.log(f"Color: {DRAW_COLOR_NAMES[idx]}", DRAW_COLORS[idx])

        # ── CAMERA PROCESSING ──────────────────
        if state.camera_on:
            ret, frame = cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                all_hands = process_frame(rgb)   # unified API call

                state.hand_count = 0
                state.landmarks  = []
                state.raw_lm     = None

                if all_hands:
                    state.hand_count = len(all_hands)
                    hl = all_hands[0]             # use first hand
                    state.raw_lm = hl
                    state.landmarks = [(lm.x, lm.y, lm.z) for lm in hl]

                    # ── Gesture recognition ──
                    g_name, g_desc, g_conf = recognize(state.landmarks)
                    state.gesture_name = g_name
                    state.gesture_desc = g_desc
                    state.confidence   = g_conf

                    # ── Gesture hold-to-confirm ──
                    if g_name != state.pending_gesture:
                        state.pending_gesture  = g_name
                        state.gesture_hold_start = now
                    elif (now - state.gesture_hold_start) >= GESTURE_CONFIRM_TIME:
                        if g_name != state.last_confirmed and g_name != "—":
                            apply_gesture(state, g_name)
                        state.gesture_hold_start = now  # reset so it won't re-fire

                    # ── Finger tip tracking ──
                    tip_raw = state.landmarks[8]   # index fingertip
                    canvas_rect_for_tip = (660, 40, 600, 640)   # matches layout below
                    raw_pos = lm_to_canvas_pos(tip_raw, canvas_rect_for_tip)
                    state.smooth_tip = lerp2(state.smooth_tip, raw_pos, 1-SMOOTH_FACTOR)

                    # ── Drawing / Erasing logic ──
                    tip = state.smooth_tip
                    if tip:
                        cr = pygame.Rect(662, 76, 596, 602)  # actual drawing area
                        in_canvas = cr.collidepoint(int(tip[0]), int(tip[1]))

                        if state.draw_mode and in_canvas:
                            state.current_stroke.append(tip)
                        else:
                            if state.current_stroke:
                                state.strokes.append({
                                    "pts":   list(state.current_stroke),
                                    "color": state.draw_color,
                                    "size":  state.brush_size,
                                })
                                state.total_strokes += 1
                                state.current_stroke = []

                        if state.erase_mode and in_canvas:
                            # Remove points within erase radius
                            erase_r = 20
                            for stroke in state.strokes:
                                stroke["pts"] = [
                                    p for p in stroke["pts"]
                                    if math.hypot(p[0]-tip[0], p[1]-tip[1]) > erase_r
                                ]
                            state.strokes = [s for s in state.strokes if s["pts"]]

                        # ── Pinch brush size ──
                        if "🤏 Pinch" in state.gesture_name:
                            pd = pinch_distance(state.landmarks)
                            if pd:
                                if state.pinch_dist_base is None:
                                    state.pinch_dist_base = pd
                                delta = (pd - state.pinch_dist_base) * 80
                                state.brush_size = max(2, min(30, int(6 + delta)))
                        else:
                            state.pinch_dist_base = None

                else:
                    state.gesture_name = "—"
                    state.gesture_desc = ""
                    state.confidence   = 0.0
                    state.pending_gesture = ""
                    state.last_confirmed  = ""
                    state.smooth_tip = None
                    if state.current_stroke:
                        state.strokes.append({
                            "pts":   list(state.current_stroke),
                            "color": state.draw_color,
                            "size":  state.brush_size,
                        })
                        state.total_strokes += 1
                        state.current_stroke = []

                state.frame = rgb

        # ── LAYOUT ──────────────────────────────
        # Dashboard mode (default)
        # ┌─────────────────────────────────────────────────┐
        # │  HEADER                                         │
        # │  [CAM 600x480]  [CANVAS 600x640]               │
        # │                 [gesture][palette][stats][ctrl] │
        # └─────────────────────────────────────────────────┘

        screen.fill(C["bg"])

        # Subtle grid background
        grid_surf = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
        for gx in range(0, WINDOW_W, 40):
            pygame.draw.line(grid_surf, (255,255,255,8), (gx,0), (gx,WINDOW_H))
        for gy in range(0, WINDOW_H, 40):
            pygame.draw.line(grid_surf, (255,255,255,8), (0,gy), (WINDOW_W,gy))
        screen.blit(grid_surf, (0,0))

        # ── Header bar ──
        draw_rounded_rect(screen, C["panel"], (0, 0, WINDOW_W, 36), radius=0)
        pygame.draw.line(screen, C["border"], (0, 36), (WINDOW_W, 36), 1)
        draw_text(screen, "✋  HAND TRACKING PRO", (20, 10), fonts["small"], C["accent"])
        mode_text = "DRAW MODE" if state.draw_mode else ("ERASE" if state.erase_mode else "IDLE")
        mode_col  = C["accent"] if state.draw_mode else (C["danger"] if state.erase_mode else C["gray"])
        pill(screen, mode_text, (WINDOW_W//2 - 50, 8), fonts["xs"], mode_col, C["bg"])
        draw_text(screen, "ESC quit  |  SPACE clear  |  S save  |  Z undo  |  1-4 color",
                  (WINDOW_W - 20, 10), fonts["xs"], C["gray"], anchor="topright")

        # ── Panel rects ──
        cam_rect     = (20,  46, 600, 450)
        canvas_rect  = (640, 46, 620, 640)
        gesture_rect = (20,  506, 180, 180)
        palette_rect = (210, 506, 180, 180)
        stats_rect   = (400, 506, 230, 86)
        ctrl_rect    = (400, 602, 230, 84)

        # Render panels
        render_camera_panel  (screen, state, cam_rect,     fonts)
        render_gesture_panel (screen, state, gesture_rect, fonts)
        render_palette_panel (screen, state, palette_rect, fonts)
        render_stats_panel   (screen, state, stats_rect,   fonts)
        render_controls_panel(screen, state, ctrl_rect,    fonts)
        render_canvas_panel  (screen, state, canvas_rect,  fonts)

        # Landmark overlay on camera feed
        if state.landmarks:
            render_landmark_overlay(screen, state, cam_rect, fonts)

        # Status log
        render_status_log(screen, state, (20, WINDOW_H - 110), fonts)

        # Save flash
        if state.save_flash > 0:
            render_save_flash(screen, state, fonts)

        # ── Accent line at bottom ──
        pygame.draw.line(screen, C["border"], (0, WINDOW_H-2), (WINDOW_W, WINDOW_H-2), 2)

        pygame.display.flip()

    # ── Cleanup ──
    cap.release()
    _detector.close()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()