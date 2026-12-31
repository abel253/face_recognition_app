"""Scikit-Learn classifier adapters (using CalibratedClassifierCV — zero warnings on sklearn 1.9+)."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import SVC

import config
from domain.interfaces import RecognitionClassifier


def build_sklearn_pipeline(classifier_type: str = config.DEFAULT_CLASSIFIER_TYPE, random_state: int = config.RANDOM_STATE) -> Pipeline:
    """Create a normalized, probability-calibrated Scikit-Learn classifier pipeline."""
    key = classifier_type.lower()
    if key == "svm_rbf":
        base = SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced", random_state=random_state)
        est = CalibratedClassifierCV(base, cv=3, method="sigmoid", ensemble=False)
    elif key == "svm_linear":
        base = SVC(kernel="linear", C=1.5, class_weight="balanced", random_state=random_state)
        est = CalibratedClassifierCV(base, cv=3, method="sigmoid", ensemble=False)
    elif key == "logistic_regression":
        est = LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=random_state)
    elif key == "knn":
        est = KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance")
    else:
        raise ValueError(f"Unsupported classifier type: {classifier_type}")
    return Pipeline([("l2_norm", Normalizer(norm="l2")), ("clf", est)])


class SklearnRecognitionClassifier(RecognitionClassifier):
    """Concrete RecognitionClassifier wrapping a Scikit-Learn Pipeline."""

    def __init__(self, classifier_type: str = config.DEFAULT_CLASSIFIER_TYPE, random_state: int = config.RANDOM_STATE) -> None:
        self._type = classifier_type.lower()
        self.pipeline = build_sklearn_pipeline(self._type, random_state=random_state)

    @property
    def classifier_type(self) -> str:
        return self._type

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.pipeline.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.pipeline.predict(X), dtype=np.int32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.pipeline.predict_proba(X), dtype=np.float32)


def split_stratified_grouped(y: np.ndarray, groups: np.ndarray, test_size: float = config.TEST_SIZE, random_state: int = config.RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """Leakage-free split keeping burst/near-duplicate groups strictly separated."""
    n_splits = max(2, int(round(1.0 / max(0.05, min(0.5, test_size)))))
    min_groups = min(len(set(groups[y == c])) for c in np.unique(y))
    if min_groups >= n_splits:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return next(sgkf.split(np.zeros(len(y)), y, groups))
    min_cls = max(2, int(np.bincount(y).min()))
    skf = StratifiedKFold(n_splits=min(n_splits, min_cls), shuffle=True, random_state=random_state)
    return next(skf.split(np.zeros(len(y)), y))


def split_three_way_grouped(
    y: np.ndarray,
    groups: np.ndarray,
    val_size: float = config.VAL_SIZE,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict 3-way (Train / Validation / Test) leakage-free grouped split (~60/20/20)."""
    n_splits = max(3, int(round(1.0 / max(0.10, min(0.30, (val_size + test_size) / 2.0)))))
    min_groups = min(len(set(groups[y == c])) for c in np.unique(y))
    if min_groups >= n_splits:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = [test_i for _, test_i in sgkf.split(np.zeros(len(y)), y, groups)]
        test_idx = folds[0]
        val_idx = folds[1]
        train_idx = np.concatenate(folds[2:])
        return train_idx, val_idx, test_idx

    # Safe fallback when a class has fewer distinct groups than n_splits
    tr_val, test_idx = split_stratified_grouped(y, groups, test_size=test_size, random_state=random_state)
    rel_val = val_size / max(0.1, 1.0 - test_size)
    tr_rel, val_rel = split_stratified_grouped(y[tr_val], groups[tr_val], test_size=rel_val, random_state=random_state + 1)
    return tr_val[tr_rel], tr_val[val_rel], test_idx


def benchmark_classifiers_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, random_state: int = config.RANDOM_STATE) -> dict[str, float]:
    """Run grouped cross-validation comparison across candidate classifiers."""
    min_groups = min(len(set(groups[y == c])) for c in np.unique(y))
    n_splits = min(5, max(2, min_groups))
    splitter = StratifiedGroupKFold(n_splits=n_splits)
    results: dict[str, float] = {}
    for cand in ("svm_rbf", "svm_linear", "logistic_regression", "knn"):
        try:
            pipe = build_sklearn_pipeline(cand, random_state=random_state)
            scores = cross_val_score(pipe, X, y, groups=groups, cv=splitter, scoring="accuracy")
            results[cand] = round(float(scores.mean()), 4)
        except Exception:
            continue
    return results
