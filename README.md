# ✋ Hand Tracking Pro — Air Canvas

> A real-time hand gesture control system with an Air Canvas for drawing using just your finger.

---

## 🚀 Features

| Feature | Original | Pro Version |
|---|---|---|
| Gestures | 5 basic | 7 + pinch |
| Drawing | None | Air Canvas with smoothing |
| Undo / Erase | None | ✅ Gesture-triggered |
| Brush control | None | Pinch to resize |
| Color switching | None | Gesture or keyboard |
| Save canvas | None | Gesture + keyboard |
| UI | Basic boxes | Cyberpunk dashboard |
| Architecture | Linear | OOP + state machine |

---

## 📦 Install

```bash
pip install pygame opencv-python mediapipe numpy
```

## ▶️ Run

```bash
python hand_tracking_pro.py
```

---

## 🎮 Gesture Controls

| Gesture | Action |
|---|---|
| ☝ Point (index finger) | Draw mode ON |
| ✌ Peace (2 fingers) | Erase mode ON |
| ✊ Fist | Clear canvas |
| 👍 Thumbs Up | Next color |
| 🤘 Rock (index + pinky) | Undo last stroke |
| 🤏 Pinch (thumb + index close) | Adjust brush size |
| 🤙 Call Me | Save screenshot |
| 🖐 Open Palm | Pause drawing |

> Gestures require a **0.6s hold** to confirm — prevents accidental triggers.

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `SPACE` | Clear canvas |
| `S` | Save canvas as PNG |
| `Z` | Undo last stroke |
| `1-4` | Switch color |
| `C` | Toggle camera |
| `ESC` / `Q` | Quit |

---

## 🏗 Architecture

```
AppState          — Central application state (OOP)
recognize()       — Gesture classifier (landmark geometry)
apply_gesture()   — State machine: maps gesture → action
lerp2()           — Exponential smoothing for finger tracking
render_*()        — Modular UI panel renderers
```

### Key Design Decisions

1. **Hold-to-confirm gestures** — 0.6s hold prevents false triggers mid-draw
2. **Exponential smoothing** — `SMOOTH_FACTOR = 0.6` balances responsiveness vs jitter
3. **Stroke-based canvas** — Each stroke stored as list of points; enables per-stroke undo
4. **Modular renderers** — Each panel is an independent function; easy to extend

---

## 💡 Interview Talking Points

- **MediaPipe** provides 21 3D landmarks per hand at ~30ms inference on CPU
- **Gesture logic** uses finger joint y-coordinate comparisons (no ML training needed)
- **Smoothing** via lerp prevents shaky lines without adding input lag
- **State machine** (`draw_mode`, `erase_mode`) cleanly separates intent from rendering
- **Extensible**: add new gestures by adding one entry to the `GESTURES` dict
