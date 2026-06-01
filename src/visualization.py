from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay


def _save(fig_path: Path):
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300)
    if fig_path.suffix.lower() == ".png":
        plt.savefig(fig_path.with_suffix(".svg"))
    plt.close()


def plot_framework_architecture(figure_dir: Path):
    plt.figure(figsize=(12, 3))
    steps = ["Raw OULAD", "Temporal Segmentation", "Competency States", "Prediction", "Clustering", "Uncertainty/Error", "XAI", "Adaptive Decision"]
    for i, s in enumerate(steps):
        plt.text(i, 0.5, s, ha="center", va="center", bbox=dict(boxstyle="round", fc="#d9edf7", ec="#31708f"), fontsize=10)
        if i < len(steps) - 1:
            plt.arrow(i + 0.35, 0.5, 0.3, 0, head_width=0.03, length_includes_head=True, color="black")
    plt.axis("off")
    _save(figure_dir / "framework_architecture.png")


def plot_temporal_windows(figure_dir: Path):
    plt.figure(figsize=(10, 2.5))
    vals = [25, 50, 75, 100]
    labels = ["T1", "T2", "T3", "T4"]
    plt.hlines(1, 0, 100, colors="grey", linewidth=3)
    for v, l in zip(vals, labels):
        plt.vlines(v, 0.8, 1.2)
        plt.text(v, 1.25, f"{l} ({v}%)", ha="center")
    plt.xlim(0, 100)
    plt.ylim(0.6, 1.5)
    plt.title("Temporal Windows for Learner State Construction")
    plt.xlabel("Course Progress (%)")
    plt.yticks([])
    _save(figure_dir / "temporal_windows_diagram.png")


def plot_target_distribution(df: pd.DataFrame, figure_dir: Path):
    plt.figure(figsize=(8, 4))
    df["target_multiclass"].value_counts().plot(kind="bar")
    plt.title("Target Distribution: Final Result")
    plt.xlabel("Class")
    plt.ylabel("Count")
    _save(figure_dir / "target_distribution.png")


def plot_model_comparison_binary(metrics: pd.DataFrame, figure_dir: Path):
    m = metrics[["model", "f1", "roc_auc"]].set_index("model")
    m.plot(kind="bar", figsize=(8, 4))
    plt.title("Binary Model Comparison")
    plt.ylabel("Score")
    _save(figure_dir / "model_comparison_binary.png")


def plot_ablation(ablation_df: pd.DataFrame, figure_dir: Path):
    plt.figure(figsize=(8, 4))
    plt.plot(ablation_df["setting"], ablation_df["best_f1"], marker="o", label="F1")
    plt.plot(ablation_df["setting"], ablation_df["best_roc_auc"], marker="s", label="ROC-AUC")
    plt.title("Ablation Study Results")
    plt.xlabel("Setting")
    plt.ylabel("Score")
    plt.legend()
    _save(figure_dir / "ablation_results.png")


def plot_early_prediction(early_df: pd.DataFrame, figure_dir: Path):
    plt.figure(figsize=(8, 4))
    plt.plot(early_df["window_setup"], early_df["best_f1"], marker="o", label="F1")
    plt.plot(early_df["window_setup"], early_df["best_roc_auc"], marker="s", label="ROC-AUC")
    plt.title("Early Prediction Performance")
    plt.xlabel("Windows")
    plt.ylabel("Score")
    plt.legend()
    _save(figure_dir / "early_prediction_results.png")


def plot_cluster_projection(df: pd.DataFrame, feature_cols: list[str], figure_dir: Path):
    X = df[feature_cols].fillna(0).values
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    plt.figure(figsize=(6, 5))
    plt.scatter(X2[:, 0], X2[:, 1], c=df["cluster_id"], s=10, cmap="tab10")
    plt.title("Cluster Projection (PCA)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    _save(figure_dir / "cluster_projection_pca.png")

    plt.figure(figsize=(6, 5))
    plt.scatter(X2[:, 0], X2[:, 1], c=df["target_binary_risk"], s=10, cmap="coolwarm")
    plt.title("Risk Projection (PCA)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    _save(figure_dir / "cluster_projection_risk.png")


def plot_uncertainty_error(unc_df: pd.DataFrame, err_df: pd.DataFrame, figure_dir: Path):
    plt.figure(figsize=(7, 4))
    plt.bar(unc_df["cluster_id"].astype(str), unc_df["mean_uncertainty"])
    plt.title("Uncertainty by Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Mean Uncertainty")
    _save(figure_dir / "uncertainty_by_cluster.png")

    plt.figure(figsize=(7, 4))
    plt.bar(err_df["cluster_id"].astype(str), err_df["error_rate"])
    plt.title("Error Rate by Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Error Rate")
    _save(figure_dir / "error_rate_by_cluster.png")


def plot_confusion_roc_pr(y_true, y_pred, y_prob, figure_dir: Path):
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title("Confusion Matrix (Best Binary Model)")
    _save(figure_dir / "confusion_matrix_best_model.png")

    RocCurveDisplay.from_predictions(y_true, y_prob)
    plt.title("ROC Curve (Best Binary Model)")
    _save(figure_dir / "roc_curve_best_model.png")

    PrecisionRecallDisplay.from_predictions(y_true, y_prob)
    plt.title("Precision-Recall Curve (Best Binary Model)")
    _save(figure_dir / "precision_recall_curve_best_model.png")


def plot_adaptive_distribution(decisions: pd.DataFrame, figure_dir: Path):
    plt.figure(figsize=(8, 4))
    decisions["adaptive_label"].value_counts().plot(kind="bar")
    plt.title("Adaptive Decision Distribution")
    plt.xlabel("Adaptive Label")
    plt.ylabel("Count")
    _save(figure_dir / "adaptive_decision_distribution.png")
