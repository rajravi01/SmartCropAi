"""
SmartCrop AI — End-to-End Training, Stratified 80/20 Split, 5-Fold CV & Chart Export
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import CROPS, FEATURE_COLS, generate_crop_dataset, save_dataset_csv
from src.models import (
    DecisionTreeModel,
    GaussianNBModel,
    KNNModel,
    RandomForestCropModel,
    evaluate_multiclass,
)

BG_COLOR = "#0B2418"
PANEL_COLOR = "#113322"
ACCENT_GREEN = "#22C55E"
ACCENT_TEAL = "#14B8A6"
ACCENT_GOLD = "#F59E0B"
TEXT_WHITE = "#F1F5F9"
GRID_COLOR = "#1E4633"


def stratified_split(y: np.ndarray, test_ratio: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_te = int(len(idx) * test_ratio)
        te.extend(idx[:n_te])
        tr.extend(idx[n_te:])
    rng.shuffle(tr); rng.shuffle(te)
    return np.array(tr), np.array(te)


def make_charts(results_dir: Path, metrics_map: dict, rf: RandomForestCropModel, y_te: np.ndarray, y_pred: np.ndarray):
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": PANEL_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_WHITE,
        "text.color": TEXT_WHITE,
        "xtick.color": TEXT_WHITE,
        "ytick.color": TEXT_WHITE,
        "grid.color": GRID_COLOR,
        "font.sans-serif": "DejaVu Sans",
    })

    # 1. Model Comparison Chart
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=220)
    names = ["Decision\nTree", "k-NN\n(k=7)", "Gaussian\nNB", "Random Forest\n(Selected)"]
    keys = ["decision_tree", "knn", "gaussian_nb", "random_forest"]
    acc_vals = [metrics_map[k]["accuracy"] for k in keys]
    f1_vals = [metrics_map[k]["macro_f1"] for k in keys]
    t3_vals = [metrics_map[k]["top3_accuracy"] for k in keys]

    x = np.arange(len(names))
    w = 0.25
    b1 = ax.bar(x - w, acc_vals, w, label="Top-1 Accuracy (%)", color=ACCENT_GREEN)
    b2 = ax.bar(x, f1_vals, w, label="Macro F1 (%)", color=ACCENT_TEAL)
    b3 = ax.bar(x + w, t3_vals, w, label="Top-3 Accuracy (%)", color=ACCENT_GOLD)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 120)
    ax.set_ylabel("Score (%)", fontsize=9, fontweight="bold")
    ax.set_title("Held-Out Model Benchmark Across 22 Crops (n = 440)", fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", dpi=220)
    plt.close(fig)

    # 2. Feature Importance Chart
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=220)
    order = np.argsort(rf.feature_importances_)
    labels = [FEATURE_COLS[i].upper() if len(FEATURE_COLS[i]) <= 2 else FEATURE_COLS[i].title() for i in order]
    vals = rf.feature_importances_[order] * 100.0
    ax.barh(labels, vals, color=ACCENT_GREEN)
    for idx, v in enumerate(vals):
        ax.text(v + 0.5, idx, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=TEXT_WHITE)
    ax.set_xlim(0, max(vals) + 6)
    ax.set_xlabel("Relative Feature Importance (%)", fontsize=8.8, fontweight="bold")
    ax.set_title("Random Forest Soil & Weather Feature Importance", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(results_dir / "feature_importance.png", dpi=220)
    plt.close(fig)

    # 3. 22x22 Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(5.4, 4.3), dpi=220)
    cm = np.zeros((len(CROPS), len(CROPS)), dtype=int)
    for yt, yp in zip(y_te, y_pred):
        cm[yt, yp] += 1
    ax.imshow(cm, cmap="Greens", aspect="auto")
    ax.set_title("22-Crop Held-Out Confusion Matrix (n = 440)", fontsize=9.8, fontweight="bold", pad=8)
    ax.set_xlabel("Predicted Crop Index (0–21)", fontsize=8.5)
    ax.set_ylabel("True Crop Index (0–21)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrix.png", dpi=220)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    save_dataset_csv(root / "data" / "crop_recommendation.csv", samples_per_crop=100, seed=42)
    X, y, crops = generate_crop_dataset(samples_per_crop=100, seed=42)
    tr_idx, te_idx = stratified_split(y, test_ratio=0.2, seed=42)

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    dt = DecisionTreeModel(max_depth=10, seed=42).fit(X_tr, y_tr)
    knn = KNNModel(k=7).fit(X_tr, y_tr)
    gnb = GaussianNBModel().fit(X_tr, y_tr)
    rf = RandomForestCropModel(n_estimators=45, max_depth=12, seed=42).fit(X_tr, y_tr, crops)

    p_dt = dt.predict_proba(X_te)
    p_knn = knn.predict_proba(X_te)
    p_gnb = gnb.predict_proba(X_te)
    p_rf = rf.predict_proba(X_te)

    # 5-fold CV on Random Forest
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y))
    folds = np.array_split(perm, 5)
    cv_accs = []
    for k in range(5):
        vi = folds[k]
        ti = np.concatenate([folds[j] for j in range(5) if j != k])
        m = RandomForestCropModel(n_estimators=25, max_depth=12, seed=42 + k).fit(X[ti], y[ti], crops)
        cv_accs.append(evaluate_multiclass(y[vi], m.predict_proba(X[vi]))["accuracy"])

    metrics_map = {
        "decision_tree": evaluate_multiclass(y_te, p_dt),
        "knn": evaluate_multiclass(y_te, p_knn),
        "gaussian_nb": evaluate_multiclass(y_te, p_gnb),
        "random_forest": evaluate_multiclass(y_te, p_rf),
        "cv_5fold_accuracy": round(float(np.mean(cv_accs)), 2),
        "dataset": {"total_rows": len(X), "num_crops": len(crops), "train_rows": len(X_tr), "test_rows": len(X_te)},
    }

    (root / "models").mkdir(exist_ok=True)
    with open(root / "models" / "smart_crop_rf.pkl", "wb") as f:
        pickle.dump(rf, f)

    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_map, f, indent=2)

    make_charts(results_dir, metrics_map, rf, y_te, np.argmax(p_rf, axis=1))
    print(json.dumps(metrics_map, indent=2))


if __name__ == "__main__":
    main()
