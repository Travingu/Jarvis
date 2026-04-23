#!/usr/bin/env python3
"""
Train the ASL classifier from collected landmark data.
Run from the project root:
    python tools/train_asl_model.py

Tries a tuned SVM and a Random Forest, keeps whichever scores higher.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pickle
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RandomizedSearchCV

DATA_PATH = os.path.join("models", "asl_data.npz")
MODEL_PATH = os.path.join("models", "asl_model.pkl")


def _augment(X, y, copies=3, noise=0.01):
    """Add jittered copies of each sample to improve robustness."""
    rng = np.random.default_rng(42)
    X_aug = [X]
    y_aug = [y]
    for _ in range(copies):
        X_aug.append(X + rng.normal(0, noise, X.shape).astype(np.float32))
        y_aug.append(y)
    return np.concatenate(X_aug), np.concatenate(y_aug)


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

    # Augment training data only
    X_train, y_train = _augment(X_train, y_train, copies=3, noise=0.01)
    print(f"[train] Training set after augmentation: {len(X_train)} samples")

    results = {}

    # --- SVM with randomized hyperparameter search ---
    print("\n[train] Tuning SVM...")
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", probability=True)),
    ])
    svm_grid = {
        "svc__C":     [0.1, 1, 10, 50, 100, 500],
        "svc__gamma": ["scale", "auto", 0.001, 0.005, 0.01, 0.05],
    }
    svm_search = RandomizedSearchCV(
        svm_pipe, svm_grid, n_iter=20, cv=5,
        scoring="accuracy", random_state=42, n_jobs=-1, verbose=0,
    )
    svm_search.fit(X_train, y_train)
    svm_acc = svm_search.score(X_test, y_test)
    print(f"         Best params : {svm_search.best_params_}")
    print(f"         Test accuracy: {svm_acc * 100:.1f}%")
    results["SVM"] = (svm_acc, svm_search.best_estimator_)

    # --- Random Forest ---
    print("\n[train] Training Random Forest...")
    rf = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=500, max_depth=None,
            min_samples_split=2, random_state=42, n_jobs=-1,
        )),
    ])
    rf.fit(X_train, y_train)
    rf_acc = rf.score(X_test, y_test)
    print(f"         Test accuracy: {rf_acc * 100:.1f}%")
    results["RandomForest"] = (rf_acc, rf)

    # --- Pick winner ---
    best_name = max(results, key=lambda k: results[k][0])
    best_acc, best_model = results[best_name]
    print(f"\n[train] Winner: {best_name}  ({best_acc * 100:.1f}%)")

    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": best_model, "labels": le.classes_}, f)
    print(f"[train] Model saved to {MODEL_PATH}")
    print("[train] Start Jarvis and press A to enter ASL mode.")


if __name__ == "__main__":
    main()
