"""
SmartCrop AI — Pure NumPy/SciPy Tabular ML Pipeline & Model Comparison
Implements:
  1. Gaussian Naive Bayes (Baseline)
  2. Weighted k-Nearest Neighbours (k-NN, k=7)
  3. CART Decision Tree Classifier
  4. Random Forest Ensemble (45 bagged trees with random feature subsampling)
Saves scaler + fitted model + agronomic centroids together as a single pipeline.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from src.dataset import FEATURE_COLS, validate_inputs


class StandardScalerNP:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray) -> "StandardScalerNP":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class GaussianNBModel:
    def __init__(self):
        self.means_ = None
        self.vars_ = None
        self.priors_ = None
        self.n_classes_ = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNBModel":
        self.n_classes_ = int(y.max()) + 1
        self.means_ = np.zeros((self.n_classes_, X.shape[1]))
        self.vars_ = np.zeros((self.n_classes_, X.shape[1]))
        self.priors_ = np.zeros(self.n_classes_)
        for c in range(self.n_classes_):
            Xc = X[y == c]
            self.means_[c] = Xc.mean(axis=0)
            self.vars_[c] = Xc.var(axis=0) + 1e-4
            self.priors_[c] = len(Xc) / len(X)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_probs = np.zeros((len(X), self.n_classes_))
        for c in range(self.n_classes_):
            ll = -0.5 * np.sum(np.log(2 * np.pi * self.vars_[c]) + ((X - self.means_[c]) ** 2) / self.vars_[c], axis=1)
            log_probs[:, c] = np.log(self.priors_[c] + 1e-9) + ll
        log_probs -= log_probs.max(axis=1, keepdims=True)
        p = np.exp(log_probs)
        return p / p.sum(axis=1, keepdims=True)


class KNNModel:
    def __init__(self, k: int = 7):
        self.k = k
        self.scaler = StandardScalerNP()
        self.X_tr_ = None
        self.y_tr_ = None
        self.n_classes_ = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNModel":
        self.X_tr_ = self.scaler.fit_transform(X)
        self.y_tr_ = y.copy()
        self.n_classes_ = int(y.max()) + 1
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        dists = np.sqrt(np.maximum(0.0, np.sum((Xs[:, None, :] - self.X_tr_[None, :, :]) ** 2, axis=2)))
        idx = np.argpartition(dists, self.k, axis=1)[:, : self.k]
        probs = np.zeros((len(X), self.n_classes_))
        for i in range(len(X)):
            nbr_d = dists[i, idx[i]]
            nbr_y = self.y_tr_[idx[i]]
            w = 1.0 / (nbr_d + 1e-5)
            for cls, wi in zip(nbr_y, w):
                probs[i, cls] += wi
            probs[i] /= probs[i].sum()
        return probs


class _TreeNode:
    __slots__ = ("feat", "thresh", "left", "right", "probs")

    def __init__(self, feat=None, thresh=None, left=None, right=None, probs=None):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.probs = probs


class DecisionTreeModel:
    def __init__(self, max_depth: int = 12, min_samples_split: int = 4, max_features: int | None = None, seed: int = 42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.seed = seed
        self.n_classes_ = 0
        self.root_ = None
        self.feature_importances_ = None

    def _gini(self, counts: np.ndarray, total: int) -> float:
        if total == 0:
            return 0.0
        p = counts / total
        return 1.0 - float(np.sum(p * p))

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.Generator, imp: np.ndarray) -> _TreeNode:
        counts = np.bincount(y, minlength=self.n_classes_)
        probs = counts / max(len(y), 1)
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.count_nonzero(counts) <= 1:
            return _TreeNode(probs=probs)

        n_samples, n_feats = X.shape
        parent_gini = self._gini(counts, n_samples)
        feat_pool = np.arange(n_feats)
        if self.max_features and self.max_features < n_feats:
            feat_pool = rng.choice(feat_pool, size=self.max_features, replace=False)

        best_gain, best_f, best_t = 0.0, None, None
        for f in feat_pool:
            vals = X[:, f]
            qs = np.unique(np.percentile(vals, np.linspace(10, 90, 9)))
            for t in qs:
                left_m = vals <= t
                n_l = int(np.sum(left_m))
                n_r = n_samples - n_l
                if n_l < 2 or n_r < 2:
                    continue
                g_l = self._gini(np.bincount(y[left_m], minlength=self.n_classes_), n_l)
                g_r = self._gini(np.bincount(y[~left_m], minlength=self.n_classes_), n_r)
                gain = parent_gini - (n_l / n_samples) * g_l - (n_r / n_samples) * g_r
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, int(f), float(t)

        if best_f is None:
            return _TreeNode(probs=probs)

        imp[best_f] += best_gain * n_samples
        left_m = X[:, best_f] <= best_t
        return _TreeNode(
            feat=best_f,
            thresh=best_t,
            left=self._build(X[left_m], y[left_m], depth + 1, rng, imp),
            right=self._build(X[~left_m], y[~left_m], depth + 1, rng, imp),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeModel":
        self.n_classes_ = int(y.max()) + 1
        rng = np.random.default_rng(self.seed)
        imp = np.zeros(X.shape[1], dtype=np.float64)
        self.root_ = self._build(X, y, 0, rng, imp)
        self.feature_importances_ = imp / max(imp.sum(), 1e-9)
        return self

    def _pred_one(self, x: np.ndarray) -> np.ndarray:
        node = self.root_
        while node.probs is None:
            node = node.left if x[node.feat] <= node.thresh else node.right
        return node.probs

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.vstack([self._pred_one(x) for x in X])


class RandomForestCropModel:
    """Bagged Random Forest Ensemble with feature subsampling and agronomic explainability."""

    def __init__(self, n_estimators: int = 45, max_depth: int = 12, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.seed = seed
        self.trees_: List[DecisionTreeModel] = []
        self.crops_: List[str] = []
        self.crop_means_: Dict[str, np.ndarray] = {}
        self.feature_importances_: np.ndarray = np.zeros(len(FEATURE_COLS))

    def fit(self, X: np.ndarray, y: np.ndarray, crops: List[str]) -> "RandomForestCropModel":
        self.crops_ = list(crops)
        rng = np.random.default_rng(self.seed)
        n = len(X)
        self.trees_ = []
        imp_sum = np.zeros(X.shape[1], dtype=np.float64)
        for i in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree = DecisionTreeModel(max_depth=self.max_depth, max_features=3, seed=self.seed + i)
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
            imp_sum += tree.feature_importances_
        self.feature_importances_ = imp_sum / max(imp_sum.sum(), 1e-9)
        for c_idx, cname in enumerate(self.crops_):
            self.crop_means_[cname] = X[y == c_idx].mean(axis=0)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = sum(t.predict_proba(X) for t in self.trees_) / len(self.trees_)
        return probs

    def recommend(self, inputs: Dict[str, float]) -> Dict[str, object]:
        warnings = validate_inputs(inputs)
        x = np.array([[float(inputs[c]) for c in FEATURE_COLS]], dtype=np.float64)
        probs = self.predict_proba(x)[0]
        top3_idx = np.argsort(-probs)[:3]
        top3 = [
            {"crop": self.crops_[int(i)], "model_score": round(float(probs[int(i)]) * 100, 1)}
            for i in top3_idx
        ]
        best_crop = top3[0]["crop"]
        centroid = self.crop_means_[best_crop]

        # Build concise agronomic explanation comparing user inputs to ideal crop centroid
        diffs = []
        for fi, col in enumerate(FEATURE_COLS):
            uval = float(inputs[col])
            cval = float(centroid[fi])
            rel = abs(uval - cval) / max(abs(cval), 1.0)
            diffs.append((rel, col, uval, cval))
        diffs.sort(key=lambda t: t[0])
        matched = [f"{col}={uval:.1f} (typical ~{cval:.1f})" for _, col, uval, cval in diffs[:3]]

        return {
            "recommended_crop": best_crop,
            "top_3": top3,
            "validation_warnings": warnings,
            "key_matching_inputs": matched,
            "responsible_use_note": (
                "Prototype decision-support score only — not a guaranteed probability or yield forecast. "
                "Consult local agricultural extension officers and lab soil tests before planting."
            ),
        }


def evaluate_multiclass(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = np.argmax(y_prob, axis=1)
    acc = float(np.mean(y_true == y_pred))
    top3 = np.argsort(-y_prob, axis=1)[:, :3]
    top3_acc = float(np.mean([y_true[i] in top3[i] for i in range(len(y_true))]))

    n_cls = y_prob.shape[1]
    precs, recs, f1s = [], [], []
    for c in range(n_cls):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        precs.append(p); recs.append(r); f1s.append(f1)

    return {
        "accuracy": round(acc * 100, 2),
        "top3_accuracy": round(top3_acc * 100, 2),
        "macro_precision": round(float(np.mean(precs)) * 100, 2),
        "macro_recall": round(float(np.mean(recs)) * 100, 2),
        "macro_f1": round(float(np.mean(f1s)) * 100, 2),
    }
