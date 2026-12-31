"""Model evaluation, leakage-free verification metrics, and publication-quality plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config
from utils.helpers import save_json


def compute_verification_pair_stats(
    embeddings: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray | None = None,
    threshold_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute genuine vs impostor cosine similarity stats on held-out embeddings.

    Used to empirically justify the unknown-face rejection similarity threshold.
    """
    n = len(embeddings)
    if n < 2:
        return {}

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / np.clip(norms, 1e-8, None)
    sim_matrix = normed @ normed.T

    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            if groups is not None and groups[i] == groups[j]:
                continue  # ignore same-burst pair
            if labels[i] == labels[j]:
                genuine_scores.append(float(sim_matrix[i, j]))
            else:
                impostor_scores.append(float(sim_matrix[i, j]))

    gen = np.asarray(genuine_scores, dtype=np.float32)
    imp = np.asarray(impostor_scores, dtype=np.float32)
    if gen.size == 0 or imp.size == 0:
        return {}

    if threshold_grid is None:
        threshold_grid = np.linspace(0.15, 0.80, 131)

    best_thr = config.DEFAULT_SIMILARITY_THRESHOLD
    best_eer_diff = 999.0
    eer = 0.0
    tar_at_far_1pct = 0.0
    far_values = []
    frr_values = []

    for thr in threshold_grid:
        far = float((imp >= thr).mean())
        frr = float((gen < thr).mean())
        far_values.append(far)
        frr_values.append(frr)
        diff = abs(far - frr)
        if diff < best_eer_diff:
            best_eer_diff = diff
            best_thr = float(thr)
            eer = (far + frr) / 2.0
        if far <= 0.01:
            tar_at_far_1pct = max(tar_at_far_1pct, 1.0 - frr)

    return {
        "genuine_count": int(gen.size),
        "impostor_count": int(imp.size),
        "genuine_mean": round(float(gen.mean()), 4),
        "genuine_std": round(float(gen.std()), 4),
        "impostor_mean": round(float(imp.mean()), 4),
        "impostor_std": round(float(imp.std()), 4),
        "eer": round(float(eer), 4),
        "eer_threshold": round(float(best_thr), 3),
        "tar_at_1pct_far": round(float(tar_at_far_1pct), 4),
        "recommended_threshold": round(float(max(0.35, min(0.60, best_thr + 0.06))), 2),
        "genuine_scores_sample": np.random.default_rng(42).choice(gen, size=min(4000, gen.size), replace=False).tolist(),
        "impostor_scores_sample": np.random.default_rng(42).choice(imp, size=min(4000, imp.size), replace=False).tolist(),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    test_embeddings: np.ndarray | None = None,
    test_groups: np.ndarray | None = None,
    y_pred_with_unknown: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute comprehensive multi-class evaluation metrics and confusion matrix."""
    label_indices = list(range(len(class_names)))
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    metrics: dict[str, Any] = {
        "class_names": class_names,
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }

    if y_pred_with_unknown is not None:
        unknown_rate = float((y_pred_with_unknown == -1).mean())
        correct_known = float((y_pred_with_unknown == y_true).mean())
        metrics["dual_gate_test_accepted_correct_rate"] = round(correct_known, 4)
        metrics["dual_gate_test_false_reject_rate"] = round(unknown_rate, 4)

    if test_embeddings is not None:
        pair_stats = compute_verification_pair_stats(test_embeddings, y_true, test_groups)
        if pair_stats:
            metrics["verification_stats"] = pair_stats

    return metrics


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: list[str],
    normalize: bool = False,
    dark_mode: bool = True,
) -> plt.Figure:
    """Create a polished Seaborn confusion matrix figure."""
    arr = np.asarray(cm, dtype=np.float32)
    if normalize:
        row_sums = arr.sum(axis=1, keepdims=True)
        disp = np.divide(arr, np.where(row_sums == 0, 1.0, row_sums))
        fmt = ".2f"
        title = "Normalized Confusion Matrix (Test Set)"
    else:
        disp = arr
        fmt = ".0f"
        title = "Confusion Matrix (Test Set)"

    bg = "#151F32" if dark_mode else "#FFFFFF"
    fg = "#F1F5F9" if dark_mode else "#0F172A"
    cmap = "Blues"

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    sns.heatmap(
        disp,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        square=True,
        linewidths=0.6,
        linecolor="#334155" if dark_mode else "#E2E8F0",
        ax=ax,
    )
    ax.set_title(title, color=fg, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Identity", color=fg, fontsize=11, labelpad=8)
    ax.set_ylabel("Actual Identity", color=fg, fontsize=11, labelpad=8)
    ax.tick_params(colors=fg, labelsize=10)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    cbar = ax.collections[0].colorbar
    if cbar:
        cbar.ax.yaxis.set_tick_params(color=fg)
        plt.setp(cbar.ax.get_yticklabels(), color=fg)
    fig.tight_layout()
    return fig


def plot_similarity_distribution(
    verification_stats: dict[str, Any],
    active_threshold: float = config.DEFAULT_SIMILARITY_THRESHOLD,
    dark_mode: bool = True,
) -> plt.Figure:
    """Plot genuine vs impostor ArcFace cosine similarity distributions."""
    gen = np.asarray(verification_stats.get("genuine_scores_sample", []), dtype=np.float32)
    imp = np.asarray(verification_stats.get("impostor_scores_sample", []), dtype=np.float32)
    bg = "#151F32" if dark_mode else "#FFFFFF"
    fg = "#F1F5F9" if dark_mode else "#0F172A"

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    if imp.size > 0:
        ax.hist(imp, bins=40, density=True, alpha=0.58, color="#EF4444", label="Different People (Impostor)")
    if gen.size > 0:
        ax.hist(gen, bins=40, density=True, alpha=0.58, color="#22C55E", label="Same Person (Genuine)")

    ax.axvline(
        active_threshold,
        color="#38BDF8",
        linestyle="--",
        linewidth=2.0,
        label=f"Similarity Threshold ({active_threshold:.2f})",
    )
    ax.set_title("ArcFace Cosine Similarity Distribution (Held-Out Test Pairs)", color=fg, fontsize=12, fontweight="bold")
    ax.set_xlabel("Cosine Similarity", color=fg, fontsize=10)
    ax.set_ylabel("Density", color=fg, fontsize=10)
    ax.tick_params(colors=fg)
    ax.grid(alpha=0.22)
    for spine in ax.spines.values():
        spine.set_color("#334155" if dark_mode else "#CBD5E1")
    leg = ax.legend(facecolor=bg, edgecolor="#334155" if dark_mode else "#CBD5E1")
    for text in leg.get_texts():
        text.set_color(fg)
    fig.tight_layout()
    return fig


def save_evaluation_artifacts(metrics: dict[str, Any]) -> None:
    """Save metrics JSON, classification report CSV, and PNG charts to reports/."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(config.EVALUATION_METRICS_PATH, metrics)

    report_dict = metrics.get("classification_report", {})
    if report_dict:
        df = pd.DataFrame(report_dict).T
        df.index.name = "class_or_avg"
        df.to_csv(config.CLASSIFICATION_REPORT_CSV, encoding="utf-8")

    class_names = metrics.get("class_names", [])
    cm = metrics.get("confusion_matrix")
    if cm is not None and class_names:
        fig_cm = plot_confusion_matrix(cm, class_names, normalize=False, dark_mode=False)
        fig_cm.savefig(config.CONFUSION_MATRIX_PATH, dpi=150, bbox_inches="tight")
        plt.close(fig_cm)

    vstats = metrics.get("verification_stats")
    if vstats:
        rec_thr = float(vstats.get("recommended_threshold", config.DEFAULT_SIMILARITY_THRESHOLD))
        fig_sim = plot_similarity_distribution(vstats, active_threshold=rec_thr, dark_mode=False)
        fig_sim.savefig(config.ROC_SIMILARITY_PATH, dpi=150, bbox_inches="tight")
        plt.close(fig_sim)
