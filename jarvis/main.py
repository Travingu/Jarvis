import sys
import os
import cv2
import threading
import time

# Allow imports from project root
sys.path.insert(0, os.path.dirname(__file__))

from vision.hand_tracker import HandTracker
from vision.gesture import GestureType, classify
from vision.asl_recognizer import ASLRecognizer
from control.mouse import MouseController
from control import keyboard as ctrl_keyboard
from voice.listener import VoiceListener
from voice.claude_agent import ClaudeAgent
import hud
import config
import pyautogui


class CameraStream:
    """Reads camera frames on a background thread.
    Uses DirectShow on Windows, AVFoundation on macOS.
    """

    def __init__(self, index=0):
        if config.IS_WINDOWS:
            self._cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            self._cap = cv2.VideoCapture(index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame = None
        self._lock = threading.Lock()
        self._running = False

    def start(self):
        # macOS AVFoundation needs a moment to initialize; Windows does not
        if config.IS_MAC:
            time.sleep(1.0)
        self._running = True
        threading.Thread(target=self._reader, daemon=True).start()
        # Wait until first frame arrives
        for _ in range(100):
            time.sleep(0.05)
            with self._lock:
                if self._frame is not None:
                    return True
        return False

    def _reader(self):
        while self._running:
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._frame = frame

    def read(self):
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def release(self):
        self._running = False
        self._cap.release()


def main():
    print("=" * 50)
    print("  JARVIS — Hands-Free Computer Control")
    print("=" * 50)
    print("Gestures:")
    print("  Index finger up  → Move cursor")
    print("  Pinch            → Left click")
    print("  Two fingers up   → Scroll")
    print("  Open palm        → Right click")
    print("  Fist             → Pause/resume")
    print("  Thumb+index+pinky (hold) → Toggle ASL typing mode")
    print("Voice: Say 'Jarvis <command>'")
    print("Keys (OpenCV window): A = ASL mode | BKSP = delete last | C = clear buffer")
    print("Press Q to quit.")
    print("=" * 50)

    print("[Jarvis] Loading hand tracker...")
    asl_recognizer = ASLRecognizer()
    if asl_recognizer.is_ready:
        print("[Jarvis] ASL model loaded — press A to enter ASL mode.")
    else:
        print("[Jarvis] No ASL model found. Run tools/collect_asl_data.py then tools/train_asl_model.py.")
    tracker = HandTracker(
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )
    mouse = MouseController()

    print("[Jarvis] Opening camera...")
    cam = CameraStream(config.CAM_INDEX)
    ready = cam.start()
    if not ready:
        print("[ERROR] Camera opened but no frames received.")
        print("        Go to System Settings → Privacy & Security → Camera")
        print("        and make sure Terminal.app is toggled on.")
        cam.release()
        return

    print("[Jarvis] Camera ready.")

    # Start voice layer
    voice_listener = VoiceListener()
    claude_agent = ClaudeAgent()
    voice_listener.start()

    paused = False
    asl_mode = False
    prev_both_fists = False
    prev_gesture = GestureType.NONE
    thumb_up_start = None
    asl_typed_len = 0  # chars of buffer already typed in real-time

    while True:
        frame = cam.read()
        if frame is None:
            continue

        # Flip frame horizontally for mirror view
        frame = cv2.flip(frame, 1)

        # Detect hand landmarks (up to 2 hands)
        all_landmarks, frame = tracker.process(frame)

        # Primary hand drives cursor/gestures
        landmarks = all_landmarks[0] if all_landmarks else None
        gesture = classify(landmarks)

        # --- Both fists simultaneously → toggle pause ---
        both_fists = (
            len(all_landmarks) == 2 and
            classify(all_landmarks[0]) == GestureType.PAUSE and
            classify(all_landmarks[1]) == GestureType.PAUSE
        )
        if both_fists and not prev_both_fists:
            paused = not paused
            print(f"[Jarvis] Tracking {'paused' if paused else 'resumed'}")
        prev_both_fists = both_fists

        # --- THUMB_UP gesture: hold to toggle ASL mode (works even when browser is focused) ---
        if not paused:
            if gesture == GestureType.THUMB_UP:
                if thumb_up_start is None:
                    thumb_up_start = time.time()
                elif time.time() - thumb_up_start >= config.ASL_THUMB_UP_HOLD:
                    asl_mode = not asl_mode
                    asl_recognizer.clear()
                    asl_typed_len = 0
                    thumb_up_start = None
                    print(f"[Jarvis] ASL mode {'ON' if asl_mode else 'OFF'}")
            else:
                thumb_up_start = None

        thumb_up_progress = 0.0
        if thumb_up_start is not None:
            thumb_up_progress = min(1.0, (time.time() - thumb_up_start) / config.ASL_THUMB_UP_HOLD)

        # --- ASL mode: classify sign language, skip mouse control ---
        asl_letter, asl_conf, asl_hold_progress = None, 0.0, 0.0
        if asl_mode and not paused and gesture != GestureType.THUMB_UP:
            asl_letter, asl_conf, _ = asl_recognizer.update(
                landmarks,
                hold_duration=config.ASL_HOLD_DURATION,
                space_timeout=config.ASL_SPACE_TIMEOUT,
                min_confidence=config.ASL_MIN_CONFIDENCE,
            )
            asl_hold_progress = asl_recognizer.hold_progress

            # Real-time typing: paste new chars as they appear in the buffer
            new_chars = asl_recognizer.buffer[asl_typed_len:]
            if new_chars:
                ctrl_keyboard.paste_text(new_chars)
                asl_typed_len = len(asl_recognizer.buffer)

        # --- Gesture mouse control (skipped while in ASL mode) ---
        if not asl_mode and not paused and landmarks is not None:
            index_tip = landmarks[8]  # INDEX_TIP

            if gesture == GestureType.CURSOR:
                mouse.move(index_tip[0], index_tip[1])
                mouse.release_click()
                mouse.release_right_click()
                mouse.reset_scroll()

            elif gesture == GestureType.CLICK:
                mouse.move(index_tip[0], index_tip[1])
                mouse.click()
                mouse.reset_scroll()

            elif gesture == GestureType.SCROLL:
                mouse.scroll(index_tip[1])
                mouse.release_click()
                mouse.reset_scroll()

            elif gesture == GestureType.RIGHT_CLICK:
                mouse.right_click()
                mouse.reset_scroll()

            else:
                mouse.release_click()
                mouse.release_right_click()
                mouse.reset_scroll()

        elif not asl_mode and not paused:
            mouse.release_click()
            mouse.release_right_click()
            mouse.reset_scroll()

        prev_gesture = gesture

        # --- Voice commands ---
        while not voice_listener.command_queue.empty():
            command = voice_listener.command_queue.get_nowait()
            print(f"[Jarvis] Executing: {command}")
            # Run in thread so vision loop stays responsive
            threading.Thread(
                target=claude_agent.handle_command,
                args=(command,),
                daemon=True,
            ).start()

        # --- HUD ---
        if config.SHOW_HUD:
            frame = hud.draw(
                frame, gesture, paused,
                asl_mode=asl_mode,
                asl_letter=asl_letter,
                asl_conf=asl_conf,
                asl_buffer=asl_recognizer.buffer,
                asl_hold_progress=asl_hold_progress,
                asl_ready=asl_recognizer.is_ready,
                thumb_up_progress=thumb_up_progress,
            )

        cv2.imshow("JARVIS", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("a"):
            asl_mode = not asl_mode
            asl_recognizer.clear()
            asl_typed_len = 0
            print(f"[Jarvis] ASL mode {'ON' if asl_mode else 'OFF'}")
        elif asl_mode:
            if key == 8:  # Backspace: delete from buffer and send backspace to focused window
                asl_recognizer.delete_last()
                asl_typed_len = min(asl_typed_len, len(asl_recognizer.buffer))
                ctrl_keyboard.press("backspace")
            elif key == ord("c"):
                asl_recognizer.clear()
                asl_typed_len = 0

    voice_listener.stop()
    tracker.close()
    cam.release()
    cv2.destroyAllWindows()
    print("[Jarvis] Shutdown complete.")


if __name__ == "__main__":
    main()
