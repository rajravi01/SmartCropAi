"""
SmartCrop AI — Agronomic Crop Recommendation Dataset Generator & Validator
Generates a realistic 2,200-sample, 22-crop dataset across 7 soil & climate features:
N (kg/ha), P (kg/ha), K (kg/ha), temperature (°C), humidity (%), ph, rainfall (mm).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

# Feature validation ranges (min, max, unit)
FEATURE_SPECS = {
    "N": (0.0, 150.0, "kg/ha"),
    "P": (0.0, 150.0, "kg/ha"),
    "K": (0.0, 210.0, "kg/ha"),
    "temperature": (5.0, 48.0, "°C"),
    "humidity": (10.0, 100.0, "%"),
    "ph": (3.5, 9.5, "pH"),
    "rainfall": (15.0, 320.0, "mm"),
}

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Realistic agronomic centroids (mean, std) per crop across 22 Indian/global crops
CROP_PROFILES: Dict[str, List[Tuple[float, float]]] = {
    "Rice":        [(80, 12), (48, 8),  (40, 6),  (24, 2.2), (82, 4.5), (6.4, 0.5), (235, 30)],
    "Maize":       [(78, 12), (48, 8),  (20, 4),  (22, 2.5), (65, 5.5), (6.2, 0.4), (85, 16)],
    "Chickpea":    [(40, 10), (68, 8),  (80, 6),  (19, 2.0), (17, 3.0), (7.3, 0.5), (80, 12)],
    "Kidneybeans": [(21, 8),  (68, 8),  (20, 4),  (20, 2.2), (22, 3.0), (5.7, 0.3), (105, 20)],
    "Pigeonpeas":  [(21, 8),  (68, 8),  (20, 4),  (28, 3.5), (48, 8.0), (5.8, 0.6), (149, 26)],
    "Mothbeans":   [(21, 8),  (48, 8),  (20, 4),  (28, 2.8), (53, 7.0), (6.8, 0.9), (51, 12)],
    "Mungbean":    [(21, 8),  (47, 8),  (20, 4),  (28, 1.8), (85, 3.5), (6.7, 0.3), (48, 8)],
    "Blackgram":   [(40, 10), (67, 8),  (19, 4),  (30, 2.2), (65, 4.0), (7.1, 0.4), (68, 8)],
    "Lentil":      [(19, 8),  (68, 8),  (19, 4),  (24, 3.0), (65, 4.0), (6.9, 0.5), (46, 8)],
    "Pomegranate": [(19, 8),  (19, 6),  (40, 5),  (22, 2.2), (90, 3.0), (6.4, 0.4), (108, 10)],
    "Banana":      [(100, 12),(82, 8),  (50, 5),  (27, 1.8), (80, 3.5), (6.0, 0.3), (105, 12)],
    "Mango":       [(20, 8),  (27, 6),  (30, 4),  (31, 2.5), (50, 4.0), (5.8, 0.6), (95, 10)],
    "Grapes":      [(23, 8),  (132, 9), (200, 8), (24, 5.0), (82, 3.0), (6.0, 0.3), (70, 8)],
    "Watermelon":  [(99, 12), (17, 6),  (50, 5),  (26, 1.5), (85, 3.0), (6.5, 0.3), (51, 8)],
    "Muskmelon":   [(100, 12),(18, 6),  (50, 5),  (29, 1.5), (92, 2.5), (6.4, 0.3), (25, 5)],
    "Apple":       [(21, 8),  (134, 9), (200, 8), (22, 1.8), (92, 2.5), (5.9, 0.3), (112, 10)],
    "Orange":      [(20, 8),  (17, 6),  (10, 3),  (23, 4.0), (92, 2.5), (7.0, 0.5), (110, 10)],
    "Papaya":      [(50, 10), (59, 8),  (50, 5),  (34, 4.5), (92, 2.5), (6.7, 0.3), (143, 35)],
    "Coconut":     [(22, 8),  (17, 6),  (31, 4),  (27, 1.8), (95, 2.5), (6.0, 0.3), (175, 25)],
    "Cotton":      [(118, 12),(46, 8),  (20, 4),  (24, 1.8), (80, 3.5), (6.9, 0.5), (80, 12)],
    "Jute":        [(78, 12), (47, 8),  (40, 5),  (25, 1.8), (80, 4.5), (6.7, 0.4), (175, 22)],
    "Coffee":      [(101, 12),(29, 6),  (30, 4),  (26, 1.8), (59, 5.0), (6.8, 0.4), (158, 22)],
}

CROPS = sorted(CROP_PROFILES.keys())


def generate_crop_dataset(samples_per_crop: int = 100, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []
    for cls_idx, crop in enumerate(CROPS):
        prof = CROP_PROFILES[crop]
        cols = []
        for fi, (mu, sigma) in enumerate(prof):
            lo, hi, _ = FEATURE_SPECS[FEATURE_COLS[fi]]
            vals = np.clip(rng.normal(mu, sigma * 1.15, size=samples_per_crop), lo, hi)
            cols.append(vals)
        X_list.append(np.column_stack(cols))
        y_list.append(np.full(samples_per_crop, cls_idx, dtype=int))
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    perm = rng.permutation(len(y))
    return X[perm], y[perm], CROPS


def save_dataset_csv(path: str | Path, samples_per_crop: int = 100, seed: int = 42) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    X, y, crops = generate_crop_dataset(samples_per_crop=samples_per_crop, seed=seed)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FEATURE_COLS + ["label"])
        for row, yi in zip(X, y):
            w.writerow([round(float(v), 2) for v in row] + [crops[yi]])
    return path


def validate_inputs(values: Dict[str, float]) -> List[str]:
    warnings: List[str] = []
    for col in FEATURE_COLS:
        if col not in values or values[col] is None:
            warnings.append(f"Missing required input: {col}")
            continue
        v = float(values[col])
        lo, hi, unit = FEATURE_SPECS[col]
        if v < lo or v > hi:
            warnings.append(f"{col}={v} {unit} is outside sensible dataset range ({lo}–{hi} {unit}).")
    return warnings
