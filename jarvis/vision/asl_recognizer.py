import math
import time
import os
import pickle


# J and Z require motion so they're excluded from static classification
STATIC_LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")

_WRIST = 0
_MIDDLE_MCP = 9


def _extract_features(landmarks):
    """Normalize 21 landmarks to wrist origin, scale by hand size, return 63-d vector."""
    wx, wy, wz = landmarks[_WRIST]
    pts = [(x - wx, y - wy, z - wz) for x, y, z in landmarks]
    mx, my, mz = pts[_MIDDLE_MCP]
    hand_size = math.sqrt(mx * mx + my * my + mz * mz)
    if hand_size < 1e-6:
        return None
    pts = [(x / hand_size, y / hand_size, z / hand_size) for x, y, z in pts]
    return [c for pt in pts for c in pt]


class ASLRecognizer:
    _IDLE = "idle"
    _TRACKING = "tracking"
    _COOLDOWN = "cooldown"  # Letter was committed; wait for pose change before re-firing

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), "models", "asl_model.pkl"
            )
        self._model = None
        self._labels = None
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                saved = pickle.load(f)
            self._model = saved["model"]
            self._labels = saved["labels"]

        self.buffer = ""
        self._state = self._IDLE
        self._tracked_letter = None
        self._track_start = 0.0
        self._last_hand_time = time.time()
        self._hold_duration = 0.8

    @property
    def is_ready(self):
        return self._model is not None

    def predict(self, landmarks):
        """Return (letter, confidence) or (None, 0.0)."""
        if self._model is None or landmarks is None:
            return None, 0.0
        feats = _extract_features(landmarks)
        if feats is None:
            return None, 0.0
        proba = self._model.predict_proba([feats])[0]
        idx = int(proba.argmax())
        return self._labels[idx], float(proba[idx])

    def update(self, landmarks, hold_duration, space_timeout, min_confidence):
        self._hold_duration = hold_duration
        now = time.time()
        letter, conf = self.predict(landmarks)

        if landmarks is None or letter is None or conf < min_confidence:
            if landmarks is None:
                gap = now - self._last_hand_time
                if gap > space_timeout and self.buffer and not self.buffer.endswith(" "):
                    self.buffer += " "
            self._state = self._IDLE
            self._tracked_letter = None
            return letter, conf, False

        self._last_hand_time = now

        if self._state == self._COOLDOWN:
            if letter != self._tracked_letter:
                self._state = self._IDLE
            else:
                return letter, conf, False

        if self._state == self._IDLE:
            self._tracked_letter = letter
            self._track_start = now
            self._state = self._TRACKING
            return letter, conf, False

        if self._state == self._TRACKING:
            if letter != self._tracked_letter:
                self._tracked_letter = letter
                self._track_start = now
                return letter, conf, False
            if (now - self._track_start) >= hold_duration:
                self.buffer += letter
                self._state = self._COOLDOWN
                return letter, conf, True

        return letter, conf, False

    @property
    def hold_progress(self):
        """Fraction 0.0-1.0 of hold duration elapsed for the current tracked letter."""
        if self._state != self._TRACKING or self._hold_duration <= 0:
            return 0.0
        elapsed = time.time() - self._track_start
        return min(1.0, elapsed / self._hold_duration)

    def delete_last(self):
        if self.buffer:
            self.buffer = self.buffer[:-1]

    def clear(self):
        self.buffer = ""
