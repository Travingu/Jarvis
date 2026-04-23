#!/usr/bin/env python3
"""
Train the ASL classifier from collected landmark data.
Run from the project root:
    python tools/train_asl_model.py

Reads models/asl_data.npz, trains an SVM with RBF kernel, prints test accuracy,
and writes models/asl_model.pkl.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("models", "asl_data.npz")
MODEL_PATH = os.path.join("models", "asl_model.pkl")


def main():
    if not os.path.exists(DATA_PATH):
        print(f"[train] No data found at {DATA_PATH}")
        print("[train] Run: python tools/collect_asl_data.py")
        return

    print("[train] Loading data...")
    data = np.load(DATA_PATH, allow_pickle=True)
    X = np.array(data["features"], dtype=np.float32)
    y_raw = data["labels"]

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    unique, counts = np.unique(y_raw, return_counts=True)
    print(f"[train] {len(X)} samples across {len(unique)} letters:")
    for ltr, cnt in zip(unique, counts):
        print(f"         {ltr}: {cnt}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("[train] Training SVM (RBF kernel, C=10)...")
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=10, gamma="scale", probability=True)),
    ])
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print(f"[train] Test accuracy: {acc * 100:.1f}%")

    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "labels": le.classes_}, f)
    print(f"[train] Model saved to {MODEL_PATH}")
    print("[train] Start Jarvis and press A to enter ASL mode.")


if __name__ == "__main__":
    main()
