import cv2
from vision.gesture import GestureType

# Gesture label colors (BGR)
GESTURE_COLORS = {
    GestureType.NONE: (100, 100, 100),
    GestureType.CURSOR: (0, 255, 0),
    GestureType.CLICK: (0, 200, 255),
    GestureType.SCROLL: (255, 200, 0),
    GestureType.RIGHT_CLICK: (0, 100, 255),
    GestureType.PAUSE: (0, 0, 255),
    GestureType.THUMB_UP: (100, 255, 100),
}

GESTURE_LABELS = {
    GestureType.NONE: "---",
    GestureType.CURSOR: "CURSOR",
    GestureType.CLICK: "CLICK",
    GestureType.SCROLL: "SCROLL",
    GestureType.RIGHT_CLICK: "RIGHT CLICK",
    GestureType.PAUSE: "FIST",
    GestureType.THUMB_UP: "ASL TOGGLE",
}


def draw(frame, gesture: GestureType, paused: bool,
         asl_mode=False, asl_letter=None, asl_conf=0.0,
         asl_buffer="", asl_hold_progress=0.0, asl_ready=True,
         thumb_up_progress=0.0):
    h, w = frame.shape[:2]

    # Status bar background
    cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)

    # Title
    cv2.putText(frame, "JARVIS", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)

    if asl_mode:
        _draw_asl_hud(frame, w, h, asl_letter, asl_conf,
                      asl_buffer, asl_hold_progress, asl_ready)
    else:
        _draw_gesture_hud(frame, w, h, gesture, thumb_up_progress)

    # Paused overlay
    if paused:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 50), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.putText(frame, "TRACKING PAUSED", (w // 2 - 180, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    return frame


def _draw_gesture_hud(frame, w, h, gesture, thumb_up_progress=0.0):
    label = GESTURE_LABELS.get(gesture, "---")
    color = GESTURE_COLORS.get(gesture, (200, 200, 200))
    cv2.putText(frame, label, (120, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

    # Thumb-up hold progress bar
    if thumb_up_progress > 0:
        bar_w = w - 20
        fill = int(bar_w * thumb_up_progress)
        cv2.rectangle(frame, (10, 52), (10 + bar_w, 62), (40, 40, 40), -1)
        cv2.rectangle(frame, (10, 52), (10 + fill, 62), (100, 255, 100), -1)
        cv2.putText(frame, "Hold for ASL mode...", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1)

    guide = [
        "Index up: CURSOR",
        "Pinch: CLICK",
        "2 fingers: SCROLL",
        "Pinky only: RIGHT CLICK",
        "Both fists: PAUSE",
        "Thumb+index+pinky (hold): ASL",
    ]
    for i, line in enumerate(guide):
        y = h - 20 - (len(guide) - 1 - i) * 22
        cv2.putText(frame, line, (11, y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def _draw_asl_hud(frame, w, h, letter, conf, buffer, hold_progress, ready):
    # "ASL MODE" label in header
    cv2.putText(frame, "ASL MODE", (120, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 200), 2)

    if not ready:
        cv2.putText(frame, "No model found — run tools/collect_asl_data.py",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 255), 1)
        return

    # Current letter + confidence
    letter_str = letter if letter else "?"
    conf_pct = int(conf * 100)
    cv2.rectangle(frame, (0, 55), (w, 105), (30, 30, 30), -1)
    cv2.putText(frame, f"Sign: {letter_str}  ({conf_pct}%)", (10, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2)

    # Hold progress bar (fills as user holds the sign)
    bar_x, bar_y, bar_h_px = 10, 108, 10
    bar_w = w - 20
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h_px), (60, 60, 60), -1)
    fill = int(bar_w * hold_progress)
    if fill > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h_px), (0, 220, 100), -1)

    # Buffer text box
    buf_display = buffer[-38:] if len(buffer) > 38 else buffer  # last 38 chars
    buf_display = buf_display + "|"  # cursor
    cv2.rectangle(frame, (0, h - 90), (w, h - 55), (30, 30, 30), -1)
    cv2.putText(frame, buf_display, (10, h - 63),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Controls hint
    controls = [
        "Hold sign ~0.8s → letter types instantly",
        "Thumb+index+pinky (hold): exit ASL | BKSP: delete | C: clear",
    ]
    for i, line in enumerate(controls):
        y = h - 15 - (len(controls) - 1 - i) * 20
        cv2.putText(frame, line, (11, y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
