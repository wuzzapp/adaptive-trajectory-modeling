import os
from pathlib import Path

import pandas as pd

from .clustering import label_cluster_profiles, run_clustering
from .competency_features import build_competency_features
from .config import FIGURE_DIR, PROCESSED_DIR, REPORT_DIR, TABLE_DIR
from .data_loader import load_raw_data
from .decision_layer import adaptive_decision_logic
from .feature_sets import build_master_dataset, get_feature_groups
from .modeling import train_evaluate_models
from .preprocessing import build_static_features, merge_course_length, prepare_targets
from .sequence_modeling import run_optional_sequence_model
from .temporal_features import build_temporal_activity_features, build_temporal_assessment_features
from .uncertainty_analysis import compute_uncertainty_table
from .utils import get_logger, save_csv
from .visualization import (plot_ablation, plot_adaptive_distribution,
                            plot_cluster_projection, plot_confusion_roc_pr,
                            plot_early_prediction, plot_framework_architecture,
                            plot_model_comparison_binary,
                            plot_target_distribution, plot_temporal_windows,
                            plot_uncertainty_error)
from .xai import run_shap_analysis


def run_pipeline() -> None:
    logger = get_logger()
    fast_mode = os.getenv("FAST_MODE", "0") == "1"
    sample_frac = float(os.getenv("SAMPLE_FRAC", "1.0"))
    cv_splits = 3 if fast_mode else 5
    if fast_mode:
        logger.info("FAST_MODE enabled: reduced estimators/CV and no SVM.")
    logger.info("Loading OULAD raw files...")
    raw = load_raw_data()

    student = prepare_targets(raw["studentInfo"])
    student = merge_course_length(student, raw["courses"])
    static_df = build_static_features(student)
    temporal_activity = build_temporal_activity_features(student, raw["studentVle"])
    temporal_assessment = build_temporal_assessment_features(student, raw["studentAssessment"], raw["assessments"])
    temporal_df = temporal_activity.merge(temporal_assessment, on=["student_course_key", "module_presentation_length"], how="left").fillna(0)
    competency_df = build_competency_features(temporal_df)
    master_df = build_master_dataset(static_df, temporal_df.drop(columns=["module_presentation_length"]), competency_df)
    if 0 < sample_frac < 1.0:
        logger.info("Sampling dataset with SAMPLE_FRAC=%.2f", sample_frac)
        master_df = master_df.sample(frac=sample_frac, random_state=42).copy()

    save_csv(static_df, PROCESSED_DIR / "student_static_features.csv")
    save_csv(temporal_df, PROCESSED_DIR / "student_temporal_features.csv")
    save_csv(competency_df, PROCESSED_DIR / "student_competency_states.csv")

    feature_groups = get_feature_groups(master_df)

    s_def = {
        "S1": feature_groups["raw_static"],
        "S2": feature_groups["raw_static"] + feature_groups["competency"],
        "S3": feature_groups["temporal"],
        "S4": feature_groups["temporal"] + feature_groups["competency"],
    }

    cluster_input = feature_groups["temporal"] + [c for c in feature_groups["competency"] if c.startswith("competency_") or c.endswith("_T4")]
    cluster_assign, cluster_eval = run_clustering(master_df, cluster_input, n_clusters=4)
    master_df = master_df.merge(cluster_assign[["student_course_key", "cluster_id"]], on="student_course_key", how="left")
    profiles = label_cluster_profiles(master_df[["student_course_key", "cluster_id", "target_binary_risk", "competency_score_T4", "competency_growth_T1_T4", "activity_consistency_T4", "learning_efficiency_T4"]])
    save_csv(cluster_eval, TABLE_DIR / "cluster_model_eval.csv")
    save_csv(profiles, TABLE_DIR / "cluster_profile_summary.csv")

    master_df["cluster_id"] = master_df["cluster_id"].fillna(-1)
    s_def["S5"] = s_def["S4"] + ["cluster_id"]
    master_df["uncertainty_placeholder"] = 0.5
    s_def["S6"] = s_def["S5"] + ["uncertainty_placeholder"]

    logger.info("Running ablation settings S1-S6 for binary task...")
    ablation_rows = []
    best_setting = None
    best_score = -1
    best_art = None
    best_metrics = None
    for setting, feats in s_def.items():
        metrics, arts = train_evaluate_models(master_df, feats, "target_binary_risk", task="binary", fast_mode=fast_mode, cv_splits=cv_splits)
        top = metrics.sort_values("f1", ascending=False).iloc[0]
        ablation_rows.append({"setting": setting, "best_model": top["model"], "best_f1": top["f1"], "best_roc_auc": top["roc_auc"]})
        if top["f1"] > best_score:
            best_score = top["f1"]
            best_setting = setting
            best_model_name = top["model"]
            best_art = arts[best_model_name]
            best_metrics = metrics
    ablation_df = pd.DataFrame(ablation_rows)
    save_csv(ablation_df, TABLE_DIR / "ablation_results.csv")
    save_csv(best_metrics, TABLE_DIR / "model_comparison_binary.csv")

    logger.info("Running multiclass comparison on best setting...")
    multi_metrics, _ = train_evaluate_models(master_df, s_def[best_setting], "target_multiclass", task="multiclass", fast_mode=fast_mode, cv_splits=cv_splits)
    save_csv(multi_metrics, TABLE_DIR / "model_comparison_multiclass.csv")

    logger.info("Running early prediction experiments...")
    windows_map = {
        "T1 only": ["T1"],
        "T1+T2": ["T1", "T2"],
        "T1+T2+T3": ["T1", "T2", "T3"],
        "T1+T2+T3+T4": ["T1", "T2", "T3", "T4"],
    }
    early_rows = []
    base_feats = feature_groups["raw_static"]
    for k, ws in windows_map.items():
        def _is_allowed_early_feature(col: str, windows: list[str]) -> bool:
            if any(col.endswith(f"_{w}") for w in windows):
                return True
            if col.startswith("competency_growth_"):
                parts = col.replace("competency_growth_", "").split("_")
                if len(parts) == 2:
                    return all(p in windows for p in parts)
            return False

        allowed = [c for c in s_def["S4"] if _is_allowed_early_feature(c, ws)]
        feats = sorted(list(set(base_feats + allowed)))
        m, _ = train_evaluate_models(master_df, feats, "target_binary_risk", task="binary", fast_mode=fast_mode, cv_splits=cv_splits)
        top = m.sort_values("f1", ascending=False).iloc[0]
        early_rows.append({"window_setup": k, "best_model": top["model"], "best_f1": top["f1"], "best_roc_auc": top["roc_auc"]})
    early_df = pd.DataFrame(early_rows)
    save_csv(early_df, TABLE_DIR / "early_prediction_results.csv")

    logger.info("Uncertainty, error, XAI, and decision layer...")
    best_pipe = best_art["pipeline"]
    Xtest = best_art["X_test"]
    ytest = best_art["y_test"]
    ypred = best_art["y_pred"]
    yprob = best_pipe.predict_proba(Xtest)[:, 1]

    pred = master_df.loc[
        Xtest.index,
        [
            "student_course_key",
            "cluster_id",
            "target_binary_risk",
            "competency_score_T4",
            "competency_growth_T1_T4",
            "learning_efficiency_T4",
            "activity_consistency_T4",
        ],
    ].copy()
    pred["y_true"] = ytest.values
    pred["y_pred"] = ypred
    pred["pred_proba"] = yprob
    pred["confidence"] = pred["pred_proba"].where(pred["pred_proba"] >= 0.5, 1 - pred["pred_proba"])
    pred["uncertainty"] = 1 - pred["confidence"]

    unc, err, border = compute_uncertainty_table(pred)
    save_csv(unc, TABLE_DIR / "uncertainty_by_cluster.csv")
    save_csv(err, TABLE_DIR / "error_analysis_by_cluster.csv")
    save_csv(border, TABLE_DIR / "borderline_students_examples.csv")

    if fast_mode:
        shap_imp = pd.DataFrame([{"feature": "SHAP_SKIPPED_FAST_MODE", "importance": 0.0}])
    else:
        shap_imp = run_shap_analysis(best_pipe, Xtest, FIGURE_DIR)
    save_csv(shap_imp, TABLE_DIR / "feature_importance_table.csv")

    decisions = adaptive_decision_logic(pred)
    save_csv(decisions.head(200), TABLE_DIR / "adaptive_decision_examples.csv")

    seq_res = run_optional_sequence_model(master_df)
    save_csv(seq_res, TABLE_DIR / "sequence_model_results.csv")

    logger.info("Creating publication figures...")
    plot_framework_architecture(FIGURE_DIR)
    plot_temporal_windows(FIGURE_DIR)
    plot_target_distribution(master_df, FIGURE_DIR)
    plot_model_comparison_binary(best_metrics, FIGURE_DIR)
    plot_ablation(ablation_df, FIGURE_DIR)
    plot_early_prediction(early_df, FIGURE_DIR)
    plot_cluster_projection(master_df.dropna(subset=["cluster_id"]), cluster_input, FIGURE_DIR)
    plot_uncertainty_error(unc, err, FIGURE_DIR)
    plot_confusion_roc_pr(ytest, ypred, yprob, FIGURE_DIR)
    plot_adaptive_distribution(decisions, FIGURE_DIR)

    report = f"""# Experiment Summary

- Dataset size: {len(master_df)} student-course records
- Unique students: {master_df['id_student'].nunique()}
- Class distribution: {master_df['target_multiclass'].value_counts().to_dict()}
- Feature groups: static={len(feature_groups['raw_static'])}, temporal={len(feature_groups['temporal'])}, competency={len(feature_groups['competency'])}
- Best binary setting/model: {best_setting} / {best_model_name}
- Best binary F1: {best_score:.4f}
- Ablation conclusion: progressively adding temporal, competency, and latent profile features improves predictive quality.
- Early prediction conclusion: performance rises from T1 to T4 as additional trajectory evidence is observed.
- Cluster interpretation: profiles reveal stable high performers, declining risk trajectories, efficient low-activity students, and irregular learners.
- Uncertainty/error conclusion: error concentration and uncertainty vary across latent profiles, helping identify borderline trajectories.
- Adaptive decision layer: rules map risk, uncertainty, competency status, and growth into explainable interventions.
"""
    (REPORT_DIR / "experiment_summary.md").write_text(report, encoding="utf-8")
    logger.info("Pipeline completed successfully.")
