"""Genuine closed-set + open-set evaluation (FAR/FRR/EER/LORO unknown), charts, CSV, and PDF report."""

from __future__ import annotations

import json
from io import BytesIO
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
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


def compute_open_set_verification_stats(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    test_labels: np.ndarray,
    class_names: list[str],
    test_groups: Optional[np.ndarray] = None,
    similarity_threshold: float = config.DEFAULT_SIMILARITY_THRESHOLD,
    top_k: int = config.TOP_K_SIMILARITY,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute genuine vs impostor distributions, FAR/FRR/EER, AND LORO open-set unknown rejection."""
    # Pairwise verification on held-out test embeddings (burst-group disjoint)
    n = len(test_embeddings)
    norms = np.linalg.norm(test_embeddings, axis=1, keepdims=True)
    te_norm = test_embeddings / np.clip(norms, 1e-8, None)
    tr_norms = np.linalg.norm(train_embeddings, axis=1, keepdims=True)
    tr_norm = train_embeddings / np.clip(tr_norms, 1e-8, None)

    sim_mat = te_norm @ te_norm.T
    gen_list: list[float] = []
    imp_list: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            if test_groups is not None and test_groups[i] == test_groups[j]:
                continue
            if test_labels[i] == test_labels[j]:
                gen_list.append(float(sim_mat[i, j]))
            else:
                imp_list.append(float(sim_mat[i, j]))

    gen = np.asarray(gen_list, dtype=np.float32)
    imp = np.asarray(imp_list, dtype=np.float32)
    verification_stats: dict[str, Any] = {}
    if gen.size > 0 and imp.size > 0:
        grid = np.linspace(0.15, 0.80, 131)
        best_thr = similarity_threshold
        best_diff = 999.0
        eer = 0.0
        tar_1pct = 0.0
        far_curve, frr_curve, thr_list = [], [], []
        for thr in grid:
            far = float((imp >= thr).mean())
            frr = float((gen < thr).mean())
            far_curve.append(round(far, 5))
            frr_curve.append(round(frr, 5))
            thr_list.append(round(float(thr), 3))
            if abs(far - frr) < best_diff:
                best_diff = abs(far - frr)
                best_thr = float(thr)
                eer = (far + frr) / 2.0
            if far <= 0.01:
                tar_1pct = max(tar_1pct, 1.0 - frr)

        rng = np.random.default_rng(42)
        verification_stats = {
            "genuine_count": int(gen.size),
            "impostor_count": int(imp.size),
            "genuine_mean": round(float(gen.mean()), 4),
            "genuine_std": round(float(gen.std()), 4),
            "impostor_mean": round(float(imp.mean()), 4),
            "impostor_std": round(float(imp.std()), 4),
            "far_at_threshold": round(float((imp >= similarity_threshold).mean()), 5),
            "frr_at_threshold": round(float((gen < similarity_threshold).mean()), 5),
            "eer": round(float(eer), 5),
            "eer_threshold": round(float(best_thr), 3),
            "tar_at_1pct_far": round(float(tar_1pct), 4),
            "recommended_threshold": round(float(max(0.35, min(0.60, best_thr + 0.06))), 2),
            "genuine_scores_sample": rng.choice(gen, size=min(4000, gen.size), replace=False).tolist(),
            "impostor_scores_sample": rng.choice(imp, size=min(4000, imp.size), replace=False).tolist(),
            "threshold_grid": thr_list,
            "far_curve": far_curve,
            "frr_curve": frr_curve,
        }

    # Leave-One-Identity-Out (LORO) open-set unknown rejection test across ALL classes
    class_refs = [tr_norm[train_labels == c] for c in range(len(class_names))]
    gen_topk_scores: list[float] = []
    loro_impostor_max_topk: list[float] = []
    per_class_loro: dict[str, dict[str, float]] = {}

    for c, cname in enumerate(class_names):
        c_test = te_norm[test_labels == c]
        if len(c_test) == 0:
            continue
        c_rej = 0
        c_acc = 0
        for q in c_test:
            # Genuine top-k against own identity
            own_ref = class_refs[c]
            if len(own_ref) > 0:
                s_own = own_ref @ q
                k_own = min(top_k, len(s_own))
                own_topk = float(np.mean(np.sort(s_own)[-k_own:]))
                gen_topk_scores.append(own_topk)
                if own_topk >= similarity_threshold:
                    c_acc += 1
            # Impostor top-k pretending this identity is UNKNOWN (compare against all other N-1 identities)
            max_other = -1.0
            for oc in range(len(class_names)):
                if oc == c or len(class_refs[oc]) == 0:
                    continue
                s_oth = class_refs[oc] @ q
                k_oth = min(top_k, len(s_oth))
                oth_topk = float(np.mean(np.sort(s_oth)[-k_oth:]))
                if oth_topk > max_other:
                    max_other = oth_topk
            loro_impostor_max_topk.append(max_other)
            if max_other < similarity_threshold:
                c_rej += 1
        per_class_loro[cname] = {
            "test_count": int(len(c_test)),
            "unknown_rejected": int(c_rej),
            "unknown_rejection_rate": round(c_rej / len(c_test), 4),
            "genuine_accept_rate": round(c_acc / len(c_test), 4),
        }

    open_set_metrics = {
        "threshold_evaluated": round(float(similarity_threshold), 3),
        "loro_queries": int(len(loro_impostor_max_topk)),
        "unknown_rejected_count": int(sum(1 for s in loro_impostor_max_topk if s < similarity_threshold)),
        "unknown_rejection_rate": round(float(np.mean([s < similarity_threshold for s in loro_impostor_max_topk])), 4) if loro_impostor_max_topk else 0.0,
        "false_accept_rate_loro": round(float(np.mean([s >= similarity_threshold for s in loro_impostor_max_topk])), 4) if loro_impostor_max_topk else 0.0,
        "genuine_accept_rate": round(float(np.mean([s >= similarity_threshold for s in gen_topk_scores])), 4) if gen_topk_scores else 0.0,
        "false_reject_rate": round(float(np.mean([s < similarity_threshold for s in gen_topk_scores])), 4) if gen_topk_scores else 0.0,
        "recognition_coverage": round(float(np.mean([s >= similarity_threshold for s in gen_topk_scores])), 4) if gen_topk_scores else 0.0,
        "per_identity_loro": per_class_loro,
    }
    return verification_stats, open_set_metrics


def evaluate_full_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    test_groups: Optional[np.ndarray] = None,
    y_pred_open_set: Optional[np.ndarray] = None,
    similarity_threshold: float = config.DEFAULT_SIMILARITY_THRESHOLD,
    top_k: int = config.TOP_K_SIMILARITY,
    member_threshold: float = config.DEFAULT_MEMBER_THRESHOLD,
    near_match_threshold: float = config.DEFAULT_NEAR_MATCH_THRESHOLD,
    val_metrics: Optional[dict[str, Any]] = None,
    three_tier_test_summary: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compute complete closed-set classification and open-set verification metrics."""
    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    vstats, open_set = compute_open_set_verification_stats(
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        test_embeddings=test_embeddings,
        test_labels=y_true,
        class_names=class_names,
        test_groups=test_groups,
        similarity_threshold=similarity_threshold,
        top_k=top_k,
    )

    metrics: dict[str, Any] = {
        "class_names": class_names,
        "num_classes": len(class_names),
        "test_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision_weighted": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "verification_stats": vstats,
        "open_set_metrics": open_set,
    }
    if y_pred_open_set is not None:
        metrics["dual_gate_test_accepted_correct_rate"] = round(float((y_pred_open_set == y_true).mean()), 4)
        metrics["dual_gate_test_false_reject_rate"] = round(float((y_pred_open_set == -1).mean()), 4)
    if val_metrics is not None:
        metrics["validation_metrics"] = val_metrics
    if three_tier_test_summary is not None:
        metrics["three_tier_test_summary"] = three_tier_test_summary
    return metrics


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: list[str],
    normalize: bool = False,
    dark_mode: bool = True,
) -> plt.Figure:
    arr = np.asarray(cm, dtype=np.float32)
    if normalize:
        rs = arr.sum(axis=1, keepdims=True)
        disp = np.divide(arr, np.where(rs == 0, 1.0, rs))
        fmt, title = ".2f", f"Normalized Confusion Matrix ({len(class_names)} Identities)"
    else:
        disp, fmt, title = arr, ".0f", f"Confusion Matrix ({len(class_names)} Identities)"

    bg = "#0F172A" if dark_mode else "#FFFFFF"
    fg = "#F1F5F9" if dark_mode else "#0F172A"
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    sns.heatmap(
        disp,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        linewidths=0.6,
        linecolor="#334155" if dark_mode else "#E2E8F0",
        ax=ax,
    )
    ax.set_title(title, color=fg, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Identity", color=fg, fontsize=11, labelpad=8)
    ax.set_ylabel("Actual Identity", color=fg, fontsize=11, labelpad=8)
    ax.tick_params(colors=fg, labelsize=9.5)
    plt.setp(ax.get_xticklabels(), rotation=28, ha="right")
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
    gen = np.asarray(verification_stats.get("genuine_scores_sample", []), dtype=np.float32)
    imp = np.asarray(verification_stats.get("impostor_scores_sample", []), dtype=np.float32)
    bg = "#0F172A" if dark_mode else "#FFFFFF"
    fg = "#F1F5F9" if dark_mode else "#0F172A"
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    if imp.size > 0:
        ax.hist(imp, bins=40, density=True, alpha=0.58, color="#F97316", label="Impostor (Different People)")
    if gen.size > 0:
        ax.hist(gen, bins=40, density=True, alpha=0.58, color="#22C55E", label="Genuine (Same Person)")
    ax.axvline(active_threshold, color="#38BDF8", linestyle="--", linewidth=2.2, label=f"Threshold ({active_threshold:.2f})")
    ax.set_title("ArcFace Cosine Similarity Distribution (Held-Out Pairs)", color=fg, fontsize=12, fontweight="bold")
    ax.set_xlabel("Cosine Similarity", color=fg)
    ax.set_ylabel("Density", color=fg)
    ax.tick_params(colors=fg)
    ax.grid(alpha=0.22)
    for sp in ax.spines.values():
        sp.set_color("#334155" if dark_mode else "#CBD5E1")
    leg = ax.legend(facecolor=bg, edgecolor="#334155" if dark_mode else "#CBD5E1")
    for t in leg.get_texts():
        t.set_color(fg)
    fig.tight_layout()
    return fig


def plot_far_frr_curve(
    verification_stats: dict[str, Any],
    active_threshold: float = config.DEFAULT_SIMILARITY_THRESHOLD,
    dark_mode: bool = True,
) -> plt.Figure:
    thr = verification_stats.get("threshold_grid", [])
    far = verification_stats.get("far_curve", [])
    frr = verification_stats.get("frr_curve", [])
    bg = "#0F172A" if dark_mode else "#FFFFFF"
    fg = "#F1F5F9" if dark_mode else "#0F172A"
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    if thr:
        ax.plot(thr, [v * 100 for v in far], color="#F97316", linewidth=2.2, label="FAR (False Accept Rate %)")
        ax.plot(thr, [v * 100 for v in frr], color="#38BDF8", linewidth=2.2, label="FRR (False Reject Rate %)")
        ax.axvline(active_threshold, color="#A855F7", linestyle="--", linewidth=1.8, label=f"Active Thr ({active_threshold:.2f})")
    ax.set_title("Open-Set FAR vs FRR Curve", color=fg, fontsize=12, fontweight="bold")
    ax.set_xlabel("Cosine Similarity Threshold", color=fg)
    ax.set_ylabel("Error Rate (%)", color=fg)
    ax.tick_params(colors=fg)
    ax.grid(alpha=0.22)
    for sp in ax.spines.values():
        sp.set_color("#334155" if dark_mode else "#CBD5E1")
    leg = ax.legend(facecolor=bg, edgecolor="#334155" if dark_mode else "#CBD5E1")
    for t in leg.get_texts():
        t.set_color(fg)
    fig.tight_layout()
    return fig


def generate_pdf_report(metadata_dict: dict[str, Any], metrics: dict[str, Any]) -> bytes:
    """Generate a crisp multi-page university evaluation report PDF."""
    buf = BytesIO()
    class_names = metrics.get("class_names", [])
    vstats = metrics.get("verification_stats", {})
    os_m = metrics.get("open_set_metrics", {})

    with PdfPages(buf) as pdf:
        # Page 1: Executive Summary
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.07, 0.05, 0.86, 0.90])
        ax.axis("off")

        y = 0.96
        ax.text(0.0, y, "AI-BASED FACE RECOGNITION SYSTEM", fontsize=18, fontweight="bold", color="#0F172A")
        y -= 0.035
        ax.text(0.0, y, "Computer Vision & Image Processing — Model Evaluation Report", fontsize=12, color="#2563EB")
        y -= 0.025
        ax.plot([0, 1], [y, y], color="#CBD5E1", lw=1.2)
        y -= 0.045

        lines = [
            ("Model Version:", metadata_dict.get("model_version", "—")),
            ("Trained At:", metadata_dict.get("trained_at", "—")),
            ("Embedding Model:", f"{metadata_dict.get('embedding_model', 'buffalo_l')} ({metadata_dict.get('embedding_dim', 512)}-D ArcFace)"),
            ("Classifier:", metadata_dict.get("classifier_type", "—")),
            ("Registered Identities:", f"{len(class_names)}: {', '.join(class_names)}"),
            ("Total Dataset Images:", str(metadata_dict.get("total_dataset_images", "—"))),
            ("Clean Face Embeddings:", str(metadata_dict.get("total_clean_embeddings", "—"))),
            ("Leak-Free Split:", f"{metadata_dict.get('train_samples', 0)} train ({metadata_dict.get('train_groups', 0)} grp) / {metadata_dict.get('test_samples', 0)} test ({metadata_dict.get('test_groups', 0)} grp)"),
        ]
        for k, v in lines:
            ax.text(0.0, y, k, fontsize=10.5, fontweight="bold", color="#334155")
            ax.text(0.32, y, str(v), fontsize=10.5, color="#0F172A")
            y -= 0.032

        y -= 0.03
        ax.text(0.0, y, "Closed-Set Classification Metrics (Leakage-Free Test Split)", fontsize=13, fontweight="bold", color="#0F172A")
        y -= 0.035
        cs_lines = [
            f"Accuracy: {metrics.get('accuracy', 0)*100:.2f}%",
            f"Precision (Macro): {metrics.get('precision_macro', 0)*100:.2f}%   |   Recall (Macro): {metrics.get('recall_macro', 0)*100:.2f}%   |   F1 (Macro): {metrics.get('f1_macro', 0)*100:.2f}%",
            f"Weighted F1: {metrics.get('f1_weighted', 0)*100:.2f}%   |   Test Samples: {metrics.get('test_samples', 0)}",
        ]
        for ln in cs_lines:
            ax.text(0.02, y, ln, fontsize=10.5, color="#1E293B")
            y -= 0.03

        y -= 0.025
        ax.text(0.0, y, "Open-Set Verification & Unknown Rejection Performance", fontsize=13, fontweight="bold", color="#0F172A")
        y -= 0.035
        os_lines = [
            f"Threshold Evaluated: {os_m.get('threshold_evaluated', metadata_dict.get('recommended_similarity_threshold', 0.40)):.2f}",
            f"LORO Unknown Rejection Rate: {os_m.get('unknown_rejection_rate', 0)*100:.2f}% ({os_m.get('unknown_rejected_count', 0)}/{os_m.get('loro_queries', 0)})",
            f"LORO False Accept Rate (FAR): {os_m.get('false_accept_rate_loro', 0)*100:.2f}%   |   False Reject Rate (FRR): {os_m.get('false_reject_rate', 0)*100:.2f}%",
            f"Recognition Coverage: {os_m.get('recognition_coverage', 0)*100:.2f}%   |   Pairwise EER: {vstats.get('eer', 0)*100:.3f}% (at {vstats.get('eer_threshold', 0):.2f})",
            f"Genuine Mean Cosine Sim: {vstats.get('genuine_mean', 0):.4f} (±{vstats.get('genuine_std', 0):.4f}) over {vstats.get('genuine_count', 0):,} pairs",
            f"Impostor Mean Cosine Sim: {vstats.get('impostor_mean', 0):.4f} (±{vstats.get('impostor_std', 0):.4f}) over {vstats.get('impostor_count', 0):,} pairs",
        ]
        for ln in os_lines:
            ax.text(0.02, y, ln, fontsize=10, color="#1E293B")
            y -= 0.029

        y -= 0.03
        ax.text(0.0, y, "Per-Identity Classification Summary", fontsize=13, fontweight="bold", color="#0F172A")
        y -= 0.032
        ax.text(0.02, y, f"{'Identity':<16}{'Prec':>10}{'Recall':>10}{'F1':>10}{'Support':>10}{'LORO Rej':>12}", fontsize=9.5, family="monospace", fontweight="bold", color="#334155")
        y -= 0.022
        rep = metrics.get("classification_report", {})
        per_loro = os_m.get("per_identity_loro", {})
        for cname in class_names:
            r = rep.get(cname, {})
            lr = per_loro.get(cname, {})
            ax.text(
                0.02,
                y,
                f"{cname:<16}{r.get('precision',0):>10.4f}{r.get('recall',0):>10.4f}{r.get('f1-score',0):>10.4f}{int(r.get('support',0)):>10}{lr.get('unknown_rejection_rate',0)*100:>11.1f}%",
                fontsize=9.5,
                family="monospace",
                color="#0F172A",
            )
            y -= 0.024

        ax.text(
            0.0,
            0.02,
            "Note: Closed-set classification accuracy measures identity selection among registered people only. "
            "Open-set metrics measure rejection of unregistered identities using cosine similarity thresholds.",
            fontsize=8.2,
            color="#64748B",
            style="italic",
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Confusion Matrix + Similarity Distribution
        if metrics.get("confusion_matrix") and class_names:
            f_cm = plot_confusion_matrix(metrics["confusion_matrix"], class_names, normalize=False, dark_mode=False)
            pdf.savefig(f_cm, bbox_inches="tight")
            plt.close(f_cm)

        if vstats:
            thr = float(vstats.get("recommended_threshold", config.DEFAULT_SIMILARITY_THRESHOLD))
            f_sim = plot_similarity_distribution(vstats, active_threshold=thr, dark_mode=False)
            pdf.savefig(f_sim, bbox_inches="tight")
            plt.close(f_sim)
            f_far = plot_far_frr_curve(vstats, active_threshold=thr, dark_mode=False)
            pdf.savefig(f_far, bbox_inches="tight")
            plt.close(f_far)

    return buf.getvalue()


def save_evaluation_reports(metadata_dict: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Persist JSON, CSV, PNG plots, and multi-page PDF evaluation report to reports/."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.EVALUATION_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    rep = metrics.get("classification_report", {})
    if rep:
        df = pd.DataFrame(rep).T
        df.index.name = "class_or_avg"
        df.to_csv(config.CLASSIFICATION_REPORT_CSV, encoding="utf-8")

    cnames = metrics.get("class_names", [])
    if metrics.get("confusion_matrix") and cnames:
        fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], cnames, normalize=False, dark_mode=False)
        fig_cm.savefig(config.CONFUSION_MATRIX_PATH, dpi=150, bbox_inches="tight")
        plt.close(fig_cm)

    vstats = metrics.get("verification_stats", {})
    if vstats:
        thr = float(vstats.get("recommended_threshold", config.DEFAULT_SIMILARITY_THRESHOLD))
        fig_sim = plot_similarity_distribution(vstats, active_threshold=thr, dark_mode=False)
        fig_sim.savefig(config.ROC_SIMILARITY_PATH, dpi=150, bbox_inches="tight")
        plt.close(fig_sim)

    try:
        pdf_bytes = generate_pdf_report(metadata_dict, metrics)
        config.EVALUATION_PDF_PATH.write_bytes(pdf_bytes)
    except Exception:
        pass
