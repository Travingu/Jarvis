#!/usr/bin/env python3
"""
ASL data collection — run from the project root:
    python tools/collect_asl_data.py

For each letter: position your hand, press SPACE to start a 3-second countdown,
then hold the sign for ~7 seconds while frames are captured.
Press ESC to skip a letter. Data is saved (and merged with prior runs) in
models/asl_data.npz.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import cv2
import numpy as np
import time

from vision.hand_tracker import HandTracker
from vision.asl_recognizer import STATIC_LETTERS, _extract_features
import config

RECORD_DURATION = 7.0  # seconds to record per letter
DATA_PATH = os.path.join("models", "asl_data.npz")


def main():
    os.makedirs("models", exist_ok=True)

    existing_features, existing_labels = [], []
    if os.path.exists(DATA_PATH):
        saved = np.load(DATA_PATH, allow_pickle=True)
        existing_features = list(saved["features"])
        existing_labels = list(saved["labels"])
        print(f"[collect] Loaded {len(existing_labels)} existing samples.")

    tracker = HandTracker()
    backend = cv2.CAP_DSHOW if config.IS_WINDOWS else 0
    cap = cv2.VideoCapture(config.CAM_INDEX, backend) if config.IS_WINDOWS else cv2.VideoCapture(config.CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    all_features = list(existing_features)
    all_labels = list(existing_labels)

    print(f"Letters to collect: {' '.join(STATIC_LETTERS)}")
    print("Controls: SPACE = start recording | ESC = skip letter | Q = quit early\n")

    for letter_idx, letter in enumerate(STATIC_LETTERS):
        letter_features = []
        state = "waiting"
        countdown_start = record_start = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            all_lms, frame = tracker.process(frame)
            landmarks = all_lms[0] if all_lms else None
            h, w = frame.shape[:2]

            # Dark header bar
            cv2.rectangle(frame, (0, 0), (w, 55), (20, 20, 20), -1)
            progress_str = f"{letter_idx + 1}/{len(STATIC_LETTERS)}"
            cv2.putText(frame, f"Letter: {letter}  [{progress_str}]", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 2)

            if state == "waiting":
                cv2.putText(frame, "Show the sign and press SPACE to record",
                            (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(frame, "ESC = skip  |  Q = quit",
                            (10, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

            elif state == "countdown":
                elapsed = time.time() - countdown_start
                remaining = max(0, 3 - int(elapsed))
                cv2.putText(frame, f"Get ready... {remaining}", (w // 2 - 120, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 200, 255), 3)
                if elapsed >= 3.0:
                    state = "recording"
                    record_start = time.time()

            elif state == "recording":
                elapsed = time.time() - record_start
                remaining = max(0.0, RECORD_DURATION - elapsed)
                n = len(letter_features)

                cv2.rectangle(frame, (0, 55), (w, 100), (40, 0, 0), -1)
                cv2.putText(frame, f"RECORDING — {n} samples  ({remaining:.1f}s left)",
                            (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 255), 2)

                bar_w = int(w * elapsed / RECORD_DURATION)
                cv2.rectangle(frame, (0, 100), (bar_w, 108), (0, 80, 255), -1)

                if landmarks is not None:
                    feats = _extract_features(landmarks)
                    if feats is not None:
                        letter_features.append(feats)

                if elapsed >= RECORD_DURATION:
                    state = "done"

            elif state == "done":
                cv2.putText(frame, f"Done! {len(letter_features)} samples captured.",
                            (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.putText(frame, "Moving to next letter...",
                            (10, h // 2 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

            cv2.imshow("ASL Data Collection - JARVIS", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("[collect] Quit early.")
                goto_save = True
                break
            elif key == 27 and state in ("waiting", "done"):  # ESC
                print(f"[collect] Skipped {letter}")
                goto_save = False
                break
            elif key == ord(" ") and state == "waiting":
                state = "countdown"
                countdown_start = time.time()
            elif state == "done":
                time.sleep(0.8)
                goto_save = False
                break

        if letter_features:
            all_features.extend(letter_features)
            all_labels.extend([letter] * len(letter_features))
            print(f"  {letter}: {len(letter_features)} samples")

        if "goto_save" in dir() and goto_save:
            break

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()

    if all_features:
        np.savez(DATA_PATH,
                 features=np.array(all_features, dtype=np.float32),
                 labels=np.array(all_labels))
        print(f"\n[collect] Saved {len(all_labels)} total samples to {DATA_PATH}")
        print("[collect] Next step: python tools/train_asl_model.py")
    else:
        print("[collect] No data collected.")


if __name__ == "__main__":
    main()
