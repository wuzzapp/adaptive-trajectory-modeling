from __future__ import annotations

import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from run_leakage_safe_experiments import (
    FIGURE_DIR,
    RANDOM_STATE,
    REPORT_DIR,
    TABLE_DIR,
    add_train_only_competency,
    group_split,
    load_base_dataset,
    make_pipeline,
    model_zoo,
    raw_activity_cols,
    raw_assessment_cols,
    train_eval,
)

warnings.filterwarnings("ignore")


WINDOWS = ["T1", "T2", "T3"]


def metrics(y_true, y_pred, y_prob) -> dict:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "support": len(y_true),
        "positive_rate": float(np.mean(y_true)),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_prob)
        out["pr_auc"] = average_precision_score(y_true, y_prob)
    else:
        out["roc_auc"] = np.nan
        out["pr_auc"] = np.nan
    return out


def paired_tests(values: pd.DataFrame, comparison: str, a: str, b: str, metric: str) -> list[dict]:
    av = values[(values["setting"] == a) & (values["metric"] == metric)].sort_values("fold")["value"].values
    bv = values[(values["setting"] == b) & (values["metric"] == metric)].sort_values("fold")["value"].values
    rows = []
    if np.allclose(av, bv):
        t_p = 1.0
        w_p = 1.0
    else:
        t_p = float(ttest_rel(av, bv).pvalue)
        try:
            w_p = float(wilcoxon(av, bv, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            w_p = 1.0
    rows.append(
        {
            "comparison": comparison,
            "metric": metric,
            "test": "paired_t_test",
            "p_value": t_p,
            "significant": t_p < 0.05,
            "mean_a": float(av.mean()),
            "mean_b": float(bv.mean()),
            "delta_b_minus_a": float(bv.mean() - av.mean()),
        }
    )
    rows.append(
        {
            "comparison": comparison,
            "metric": metric,
            "test": "wilcoxon_signed_rank",
            "p_value": w_p,
            "significant": w_p < 0.05,
            "mean_a": float(av.mean()),
            "mean_b": float(bv.mean()),
            "delta_b_minus_a": float(bv.mean() - av.mean()),
        }
    )
    return rows


def add_pca_competency(train: pd.DataFrame, test: pd.DataFrame, comp_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict]:
    train = train.copy()
    test = test.copy()
    base_cols = [c for c in comp_cols if not c.startswith("competency_growth_")]
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(train[base_cols].fillna(0))
    Xte = scaler.transform(test[base_cols].fillna(0))
    pca = PCA(n_components=min(3, len(base_cols)), random_state=RANDOM_STATE)
    train_scores = pca.fit_transform(Xtr)
    test_scores = pca.transform(Xte)
    cols = []
    for i in range(train_scores.shape[1]):
        col = f"learned_competency_pca_{i+1}"
        train[col] = train_scores[:, i]
        test[col] = test_scores[:, i]
        cols.append(col)
    audit = {
        "method": "train_only_pca",
        "input_components": len(base_cols),
        "output_components": len(cols),
        "explained_variance_ratio": json.dumps([float(x) for x in pca.explained_variance_ratio_]),
        "test_seen_during_fit": False,
    }
    return train, test, cols, audit


def run_significance_and_representation(base: pd.DataFrame, groups: dict[str, list[str]], model_name: str) -> None:
    gkf = GroupKFold(n_splits=5)
    fold_rows = []
    repr_rows = []
    for fold, (tr, te) in enumerate(gkf.split(base, base["target_binary_risk"], groups=base["id_student"])):
        train, test = base.iloc[tr].copy(), base.iloc[te].copy()
        train, test, comp_cols, _ = add_train_only_competency(train, test, WINDOWS)
        train_pca, test_pca, learned_comp_cols, pca_audit = add_pca_competency(train, test, comp_cols)
        activity = raw_activity_cols(groups["temporal"], WINDOWS)
        assessment = raw_assessment_cols(groups["temporal"], WINDOWS)
        settings = {
            "Static": groups["raw_static"],
            "Activity": activity,
            "Assessment": assessment,
            "FixedCompetency": comp_cols,
            "LearnedCompetencyPCA": learned_comp_cols,
            "AssessmentPlusFixedCompetency": sorted(set(assessment + comp_cols)),
            "AssessmentPlusLearnedCompetency": sorted(set(assessment + learned_comp_cols)),
            "FullTemporalCompetency": sorted(set(activity + assessment + comp_cols)),
        }
        for setting, cols in settings.items():
            tr_df = train_pca if "Learned" in setting else train
            te_df = test_pca if "Learned" in setting else test
            res, _ = train_eval(tr_df, te_df, cols, model_name)
            for metric_name in ["f1", "roc_auc", "pr_auc"]:
                fold_rows.append({"fold": fold, "setting": setting, "metric": metric_name, "value": res[metric_name]})
            repr_rows.append({"fold": fold, "feature_set": setting, "model": model_name, **res})
        if fold == 0:
            pd.DataFrame([pca_audit]).to_csv(TABLE_DIR / "learned_competency_weights_audit.csv", index=False)

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(TABLE_DIR / "research_enhancement_fold_metrics.csv", index=False)
    repr_df = pd.DataFrame(repr_rows)
    summary = repr_df.groupby(["feature_set", "model"], as_index=False).agg(
        accuracy=("accuracy", "mean"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        f1=("f1", "mean"),
        roc_auc=("roc_auc", "mean"),
        pr_auc=("pr_auc", "mean"),
    )
    summary.to_csv(TABLE_DIR / "representation_comparison.csv", index=False)

    comparisons = [
        ("Static vs Fixed Competency", "Static", "FixedCompetency"),
        ("Static vs Learned Competency PCA", "Static", "LearnedCompetencyPCA"),
        ("Assessment vs Fixed Competency", "Assessment", "FixedCompetency"),
        ("Assessment vs Assessment+Fixed Competency", "Assessment", "AssessmentPlusFixedCompetency"),
        ("Assessment vs Assessment+Learned Competency", "Assessment", "AssessmentPlusLearnedCompetency"),
        ("T1 proxy vs full T1-T3", "Activity", "FullTemporalCompetency"),
    ]
    rows = []
    for label, a, b in comparisons:
        for metric_name in ["f1", "roc_auc", "pr_auc"]:
            rows.extend(paired_tests(fold_df, label, a, b, metric_name))
    pd.DataFrame(rows).to_csv(TABLE_DIR / "statistical_significance_results.csv", index=False)


def run_fairness(base: pd.DataFrame, groups: dict[str, list[str]], model_name: str) -> None:
    split = group_split(base)
    train, test, comp_cols, _ = add_train_only_competency(split.train, split.test, WINDOWS)
    activity = raw_activity_cols(groups["temporal"], WINDOWS)
    assessment = raw_assessment_cols(groups["temporal"], WINDOWS)
    feature_cols = sorted(set(activity + assessment + comp_cols))
    pipe = make_pipeline(model_zoo()[model_name], train, feature_cols)
    pipe.fit(train[feature_cols], train["target_binary_risk"])
    y_pred = pipe.predict(test[feature_cols])
    y_prob = pipe.predict_proba(test[feature_cols])[:, 1]
    test = test.copy()
    test["y_pred"] = y_pred
    test["risk_probability"] = y_prob
    rows = []
    for attr in ["gender", "age_band", "highest_education"]:
        for group, gdf in test.groupby(attr):
            if len(gdf) < 50:
                continue
            m = metrics(gdf["target_binary_risk"], gdf["y_pred"], gdf["risk_probability"])
            rows.append({"attribute": attr, "group": group, "model": model_name, **m})
    fairness = pd.DataFrame(rows)
    fairness.to_csv(TABLE_DIR / "fairness_analysis.csv", index=False)

    gap_rows = []
    for attr, adf in fairness.groupby("attribute"):
        for metric_name in ["f1", "roc_auc", "recall", "precision"]:
            vals = adf[metric_name].dropna()
            if vals.empty:
                continue
            gap_rows.append(
                {
                    "attribute": attr,
                    "metric": metric_name,
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "gap": float(vals.max() - vals.min()),
                    "largest_gap_groups": f"{adf.loc[adf[metric_name].idxmin(), 'group']} -> {adf.loc[adf[metric_name].idxmax(), 'group']}",
                }
            )
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(TABLE_DIR / "fairness_gap_summary.csv", index=False)

    plt.figure(figsize=(8.5, 4.8))
    gender = fairness[fairness["attribute"] == "gender"]
    plt.bar(gender["group"].astype(str), gender["f1"])
    plt.title("Fairness Diagnostic: F1 by Gender", fontsize=12)
    plt.xlabel("Gender", fontsize=10)
    plt.ylabel("F1-score", fontsize=10)
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "fairness_gender_f1.png", dpi=300)
    plt.savefig(FIGURE_DIR / "fairness_gender_f1.svg")
    plt.close()


def run_trajectory_state_clustering(base: pd.DataFrame, groups: dict[str, list[str]]) -> None:
    split = group_split(base)
    train, test, comp_cols, _ = add_train_only_competency(split.train, split.test, WINDOWS)
    state_cols = []
    for w in WINDOWS:
        state_cols.extend(
            [
                f"competency_score_{w}",
                f"assessment_mastery_{w}",
                f"engagement_consistency_{w}",
                f"total_clicks_{w}",
                f"weighted_score_avg_{w}",
                f"assessment_progress_{w}",
            ]
        )
    state_cols = [c for c in state_cols if c in train.columns]
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(train[state_cols].fillna(0))
    Xte = scaler.transform(test[state_cols].fillna(0))

    selection_rows = []
    for k in range(2, 7):
        candidate = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        candidate_labels = candidate.fit_predict(Xtr)
        selection_rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(Xtr, candidate_labels),
                "davies_bouldin": davies_bouldin_score(Xtr, candidate_labels),
                "cluster_sizes": json.dumps(pd.Series(candidate_labels).value_counts().sort_index().to_dict()),
            }
        )
    selection = pd.DataFrame(selection_rows)
    selection["rank_silhouette"] = selection["silhouette"].rank(ascending=False, method="min")
    selection["rank_davies_bouldin"] = selection["davies_bouldin"].rank(ascending=True, method="min")
    selection["combined_rank"] = selection["rank_silhouette"] + selection["rank_davies_bouldin"]
    selection.to_csv(TABLE_DIR / "trajectory_cluster_k_selection.csv", index=False)

    km = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=20)
    train_labels = km.fit_predict(Xtr)
    test_labels = km.predict(Xte)
    test = test.copy()
    test["trajectory_cluster_id"] = test_labels
    coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Xte)
    plt.figure(figsize=(6.8, 5.2))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=test_labels, s=12, cmap="tab10", alpha=0.8)
    plt.title("Trajectory-State Cluster Projection", fontsize=12)
    plt.xlabel("PC1", fontsize=10)
    plt.ylabel("PC2", fontsize=10)
    plt.colorbar(scatter, label="Trajectory cluster")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "trajectory_cluster_projection.png", dpi=300)
    plt.savefig(FIGURE_DIR / "trajectory_cluster_projection.svg")
    plt.close()
    profile = test.groupby("trajectory_cluster_id").agg(
        size=("student_course_key", "count"),
        risk_rate=("target_binary_risk", "mean"),
        competency_T1=("competency_score_T1", "mean"),
        competency_T2=("competency_score_T2", "mean"),
        competency_T3=("competency_score_T3", "mean"),
        avg_clicks_T3=("total_clicks_T3", "mean"),
        avg_score_T3=("weighted_score_avg_T3", "mean"),
    ).reset_index()
    profile["competency_growth_T1_T3"] = profile["competency_T3"] - profile["competency_T1"]

    labels = {}
    risk_idx = profile.sort_values(["risk_rate", "competency_growth_T1_T3"], ascending=[False, True]).index[0]
    labels[risk_idx] = "Risk-Prone Declining Trajectory"
    stable_idx = profile.index.difference(labels.keys())
    stable_idx = profile.loc[stable_idx].sort_values(["risk_rate", "competency_T3"], ascending=[True, False]).index[0]
    labels[stable_idx] = "Stable Improving Trajectory"
    remaining = profile.index.difference(labels.keys())
    if len(remaining) > 0:
        efficient_idx = profile.loc[remaining].sort_values(["competency_T3", "avg_clicks_T3"], ascending=[False, True]).index[0]
        labels[efficient_idx] = "Efficient Low-Activity Trajectory"
    remaining = profile.index.difference(labels.keys())
    for idx in remaining:
        labels[idx] = "Irregular Trajectory"
    profile["trajectory_label"] = profile.index.map(labels)
    profile.to_csv(TABLE_DIR / "trajectory_state_cluster_profiles.csv", index=False)

    audit = pd.DataFrame(
        [
            {
                "method": "KMeans on T1-T3 state sequence vector",
                "train_silhouette": silhouette_score(Xtr, train_labels),
                "train_davies_bouldin": davies_bouldin_score(Xtr, train_labels),
                "train_cluster_sizes": json.dumps(pd.Series(train_labels).value_counts().sort_index().to_dict()),
                "test_cluster_sizes": json.dumps(pd.Series(test_labels).value_counts().sort_index().to_dict()),
                "test_seen_during_fit": False,
                "state_features": len(state_cols),
            }
        ]
    )
    audit.to_csv(TABLE_DIR / "trajectory_state_clustering_audit.csv", index=False)


def write_report() -> None:
    sig = pd.read_csv(TABLE_DIR / "statistical_significance_results.csv")
    fairness = pd.read_csv(TABLE_DIR / "fairness_gap_summary.csv")
    repr_cmp = pd.read_csv(TABLE_DIR / "representation_comparison.csv")
    traj = pd.read_csv(TABLE_DIR / "trajectory_state_cluster_profiles.csv")
    lines = [
        "# Research Enhancement Report",
        "",
        "## Added analyses",
        "- Paired t-test and Wilcoxon signed-rank tests for static vs competency and assessment vs competency comparisons.",
        "- Fairness diagnostics by gender, age band, and highest education.",
        "- Raw assessment versus fixed competency versus learned unsupervised competency representation comparison.",
        "- Train-only trajectory-state clustering based on T1-T3 learner-state sequences.",
        "",
        "## Key statistical tests",
        sig.to_string(index=False),
        "",
        "## Fairness gap summary",
        fairness.to_string(index=False),
        "",
        "## Representation comparison",
        repr_cmp.sort_values("f1", ascending=False).to_string(index=False),
        "",
        "## Trajectory-state clusters",
        traj.to_string(index=False),
        "",
        "## Framing correction",
        "Assessment features are the strongest single feature group. The paper should not claim that the competency layer alone is the main source of predictive strength. The stronger claim is that competency states provide a compact, interpretable representation that remains competitive with raw assessment features and supports trajectory interpretation, clustering, uncertainty analysis, and adaptive decision rules.",
    ]
    (REPORT_DIR / "research_enhancement_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    base, groups = load_base_dataset()
    model_name = "LightGBM" if "LightGBM" in model_zoo() else "XGBoost" if "XGBoost" in model_zoo() else "RandomForest"
    run_significance_and_representation(base, groups, model_name)
    run_fairness(base, groups, model_name)
    run_trajectory_state_clustering(base, groups)
    write_report()
    print("Research enhancement analyses completed.")


if __name__ == "__main__":
    main()
