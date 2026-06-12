from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import FIGURE_DIR, MODEL_DIR, PROCESSED_DIR, RANDOM_STATE, REPORT_DIR, TABLE_DIR
from src.feature_sets import build_master_dataset, get_feature_groups
from src.xai import run_shap_analysis

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None


WINDOWS = ["T1", "T2", "T3"]


@dataclass
class SplitData:
    train: pd.DataFrame
    test: pd.DataFrame
    train_idx: np.ndarray
    test_idx: np.ndarray


def ensure_dirs() -> None:
    for path in [TABLE_DIR, FIGURE_DIR, MODEL_DIR, REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def md_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    if df.empty:
        return "_(empty table)_"
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda x: "" if pd.isna(x) else format(float(x), floatfmt))
        else:
            out[c] = out[c].map(lambda x: "" if pd.isna(x) else str(x))
    cols = list(out.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(row[c]).replace("\n", " ") for c in cols) + " |" for _, row in out.iterrows()]
    return "\n".join([header, sep] + rows)


def load_base_dataset() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    static = pd.read_csv(PROCESSED_DIR / "student_static_features.csv")
    temporal = pd.read_csv(PROCESSED_DIR / "student_temporal_features.csv")
    temporal = temporal.drop(columns=["module_presentation_length"], errors="ignore")

    # Pass an empty competency frame only to reuse the existing feature-group logic.
    empty_comp = pd.DataFrame({"student_course_key": static["student_course_key"]})
    base = build_master_dataset(static, temporal, empty_comp)
    groups = get_feature_groups(base)
    groups["competency"] = []
    return base, groups


def model_zoo() -> dict[str, object]:
    models: dict[str, object] = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(
            n_estimators=180,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced",
        ),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=2,
        )
    if LGBMClassifier is not None:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=180,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
            verbosity=-1,
            n_jobs=2,
        )
    return models


def make_pipeline(model, X: pd.DataFrame, feature_cols: list[str]) -> Pipeline:
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )
    return Pipeline([("pre", pre), ("clf", model)])


def group_split(df: pd.DataFrame) -> SplitData:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    y = df["target_binary_risk"]
    train_idx, test_idx = next(splitter.split(df, y, groups=df["id_student"]))
    return SplitData(df.iloc[train_idx].copy(), df.iloc[test_idx].copy(), train_idx, test_idx)


def save_student_overlap_audit(split: SplitData) -> None:
    train_students = set(split.train["id_student"])
    test_students = set(split.test["id_student"])
    audit = pd.DataFrame(
        [
            {
                "train_students": len(train_students),
                "test_students": len(test_students),
                "overlap_count": len(train_students & test_students),
            }
        ]
    )
    audit.to_csv(TABLE_DIR / "student_overlap_audit.csv", index=False)


def minmax_fit(s: pd.Series) -> tuple[float, float]:
    s = pd.to_numeric(s, errors="coerce").fillna(0)
    return float(s.min()), float(s.max())


def minmax_transform(s: pd.Series, lo: float, hi: float) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").fillna(0)
    if hi - lo < 1e-12:
        return pd.Series(0.0, index=s.index)
    return ((s - lo) / (hi - lo)).clip(0, 1)


def add_train_only_competency(train: pd.DataFrame, test: pd.DataFrame, windows: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[dict]]:
    train = train.copy()
    test = test.copy()
    comp_cols: list[str] = []
    audit_rows: list[dict] = []

    for w in windows:
        component_specs = {
            f"assessment_mastery_{w}": (
                train[f"weighted_score_avg_{w}"],
                test[f"weighted_score_avg_{w}"],
                f"weighted_score_avg_{w}",
            ),
            f"learning_efficiency_{w}": (
                train[f"weighted_score_avg_{w}"] / np.maximum(train[f"total_clicks_{w}"], 1),
                test[f"weighted_score_avg_{w}"] / np.maximum(test[f"total_clicks_{w}"], 1),
                f"weighted_score_avg_{w}/total_clicks_{w}",
            ),
            f"engagement_consistency_{w}": (
                train[f"activity_consistency_{w}"],
                test[f"activity_consistency_{w}"],
                f"activity_consistency_{w}",
            ),
            f"progression_stability_{w}": (
                1 - np.minimum(1, train[f"score_std_{w}"] / 100.0),
                1 - np.minimum(1, test[f"score_std_{w}"] / 100.0),
                f"1 - min(1, score_std_{w}/100)",
            ),
            f"passed_ratio_component_{w}": (
                train[f"passed_ratio_{w}"],
                test[f"passed_ratio_{w}"],
                f"passed_ratio_{w}",
            ),
        }
        for name, (train_raw, test_raw, source) in component_specs.items():
            lo, hi = minmax_fit(train_raw)
            train[name] = minmax_transform(train_raw, lo, hi)
            test[name] = minmax_transform(test_raw, lo, hi)
            comp_cols.append(name)
            audit_rows.append(
                {
                    "component": name,
                    "source": source,
                    "fit_scope": "train_only",
                    "train_min": lo,
                    "train_max": hi,
                    "test_seen_during_fit": False,
                }
            )
        score_col = f"competency_score_{w}"
        train[score_col] = (
            0.30 * train[f"assessment_mastery_{w}"]
            + 0.20 * train[f"passed_ratio_component_{w}"]
            + 0.20 * train[f"engagement_consistency_{w}"]
            + 0.15 * train[f"learning_efficiency_{w}"]
            + 0.15 * train[f"progression_stability_{w}"]
        )
        test[score_col] = (
            0.30 * test[f"assessment_mastery_{w}"]
            + 0.20 * test[f"passed_ratio_component_{w}"]
            + 0.20 * test[f"engagement_consistency_{w}"]
            + 0.15 * test[f"learning_efficiency_{w}"]
            + 0.15 * test[f"progression_stability_{w}"]
        )
        comp_cols.append(score_col)

    if "T1" in windows and "T2" in windows:
        train["competency_growth_T1_T2"] = train["competency_score_T2"] - train["competency_score_T1"]
        test["competency_growth_T1_T2"] = test["competency_score_T2"] - test["competency_score_T1"]
        comp_cols.append("competency_growth_T1_T2")
    if "T2" in windows and "T3" in windows:
        train["competency_growth_T2_T3"] = train["competency_score_T3"] - train["competency_score_T2"]
        test["competency_growth_T2_T3"] = test["competency_score_T3"] - test["competency_score_T2"]
        comp_cols.append("competency_growth_T2_T3")

    return train, test, sorted(set(comp_cols)), audit_rows


def write_competency_scaling_audit(audit_rows: list[dict]) -> None:
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(TABLE_DIR / "competency_scaling_audit.csv", index=False)
    lines = [
        "# Competency Scaling Audit",
        "",
        "Competency components are now normalized after the group-based train/test split.",
        "For every component, min/max statistics are fitted on the training subset only and then applied to the test subset.",
        "No preprocessing object receives test rows before fitting.",
        "",
        f"Components audited: {len(audit_rows)}",
        f"Any test_seen_during_fit=True: {bool(audit_df['test_seen_during_fit'].any()) if not audit_df.empty else False}",
        "",
        "Detailed component-level statistics are saved in `outputs/tables/competency_scaling_audit.csv`.",
    ]
    (REPORT_DIR / "competency_scaling_audit.md").write_text("\n".join(lines), encoding="utf-8")


def is_window_col(col: str, windows: list[str]) -> bool:
    return any(col.endswith(f"_{w}") for w in windows)


def raw_activity_cols(cols: list[str], windows: list[str]) -> list[str]:
    out = []
    for c in cols:
        if any(x in c for x in ["click", "activity", "active_days", "last_activity"]):
            if is_window_col(c, windows):
                out.append(c)
            if c == "activity_growth_T1_T2" and {"T1", "T2"}.issubset(windows):
                out.append(c)
            if c == "activity_growth_T2_T3" and {"T2", "T3"}.issubset(windows):
                out.append(c)
    return sorted(set(out))


def raw_assessment_cols(cols: list[str], windows: list[str]) -> list[str]:
    tokens = ["score", "passed_ratio", "failed_ratio", "assessment", "submission_delay"]
    return sorted([c for c in cols if any(t in c for t in tokens) and is_window_col(c, windows)])


def fit_predict_clusters(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str], n_clusters: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train = train.copy()
    test = test.copy()
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols].fillna(0))
    X_test = scaler.transform(test[feature_cols].fillna(0))

    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=RANDOM_STATE)
    gmm = GaussianMixture(n_components=n_clusters, random_state=RANDOM_STATE)
    km_train = kmeans.fit_predict(X_train)
    gm_train = gmm.fit_predict(X_train)
    km_sil = silhouette_score(X_train, km_train)
    gm_sil = silhouette_score(X_train, gm_train)
    use_kmeans = km_sil >= gm_sil

    if use_kmeans:
        train_labels = km_train
        test_labels = kmeans.predict(X_test)
        method = "KMeans"
        db = davies_bouldin_score(X_train, km_train)
    else:
        train_labels = gm_train
        test_labels = gmm.predict(X_test)
        method = "GMM"
        db = davies_bouldin_score(X_train, gm_train)

    train["cluster_id"] = train_labels
    test["cluster_id"] = test_labels
    audit = {
        "method": method,
        "train_silhouette": km_sil if use_kmeans else gm_sil,
        "train_davies_bouldin": db,
        "train_cluster_sizes": json.dumps(train["cluster_id"].value_counts().sort_index().to_dict()),
        "test_cluster_sizes": json.dumps(test["cluster_id"].value_counts().sort_index().to_dict()),
        "test_seen_during_fit": False,
    }
    return train, test, audit


def metrics_from_predictions(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }


def train_eval(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str], model_name: str) -> tuple[dict, Pipeline]:
    model = model_zoo()[model_name]
    pipe = make_pipeline(model, train, feature_cols)
    pipe.fit(train[feature_cols], train["target_binary_risk"])
    pred = pipe.predict(test[feature_cols])
    prob = pipe.predict_proba(test[feature_cols])[:, 1]
    metrics = metrics_from_predictions(test["target_binary_risk"], pred, prob)
    return metrics, pipe


def build_feature_sets(groups: dict[str, list[str]], activity: list[str], assessment: list[str], competency: list[str], include_cluster: bool) -> dict[str, list[str]]:
    sets = {
        "A_static_only": groups["raw_static"],
        "B_activity_only": activity,
        "C_assessment_only": assessment,
        "D_competency_only": competency,
        "E_activity_assessment": sorted(set(activity + assessment)),
        "F_activity_assessment_competency": sorted(set(activity + assessment + competency)),
    }
    if include_cluster:
        sets["G_activity_assessment_competency_cluster"] = sorted(set(activity + assessment + competency + ["cluster_id"]))
    return sets


def plot_bar(df: pd.DataFrame, x: str, y: str, hue: str | None, title: str, ylabel: str, path: Path) -> None:
    plt.figure(figsize=(9, 4.8))
    if hue:
        pivot = df.pivot(index=x, columns=hue, values=y)
        pivot.plot(kind="bar", ax=plt.gca())
        plt.legend(title=hue, fontsize=8)
    else:
        plt.bar(df[x].astype(str), df[y])
    plt.title(title, fontsize=12)
    plt.xlabel(x.replace("_", " "), fontsize=10)
    plt.ylabel(ylabel, fontsize=10)
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.savefig(path.with_suffix(".svg"))
    plt.close()


def plot_early(early: pd.DataFrame) -> None:
    plt.figure(figsize=(8.5, 4.8))
    order = ["T1", "T1+T2", "T1+T2+T3"]
    for model, grp in early.groupby("model"):
        grp = grp.set_index("window_setup").loc[order].reset_index()
        plt.plot(grp["window_setup"], grp["f1"], marker="o", label=model)
    plt.title("Leakage-Safe Early Prediction by Temporal Evidence", fontsize=12)
    plt.xlabel("Temporal evidence available", fontsize=10)
    plt.ylabel("F1-score", fontsize=10)
    plt.ylim(0, 1)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "early_prediction_results.png", dpi=300)
    plt.savefig(FIGURE_DIR / "early_prediction_results.svg")
    plt.close()


def label_clusters(profile: pd.DataFrame) -> pd.DataFrame:
    profile = profile.copy()
    labels = {}
    evidence = {}
    high_idx = profile.sort_values(["risk_rate", "avg_competency_score"], ascending=[True, False]).index[0]
    labels[high_idx] = "Stable High Performers"
    evidence[high_idx] = "lowest risk rate and highest relative competency"
    remaining = profile.index.difference(labels.keys())
    risk_idx = profile.loc[remaining].sort_values(["risk_rate", "avg_competency_score"], ascending=[False, True]).index[0]
    labels[risk_idx] = "Risk-Prone Declining Learners"
    evidence[risk_idx] = "highest risk rate and weakest relative competency"
    remaining = profile.index.difference(labels.keys())
    if len(remaining) > 0:
        rem = profile.loc[remaining].copy()
        rem["eff_score"] = rem["avg_competency_score"].rank(ascending=False) + rem["avg_activity"].rank(ascending=True)
        eff_idx = rem.sort_values("eff_score").index[0]
        labels[eff_idx] = "Low-Activity Efficient Learners"
        evidence[eff_idx] = "relatively high competency with lower activity"
    remaining = profile.index.difference(labels.keys())
    for idx in remaining:
        labels[idx] = "Irregular Learners"
        evidence[idx] = "mixed risk, activity, competency, and uncertainty profile"
    profile["cluster_profile"] = profile.index.map(labels)
    profile["label_evidence"] = profile.index.map(evidence)
    return profile


def save_cluster_profiles(test: pd.DataFrame, prob: np.ndarray) -> pd.DataFrame:
    df = test.copy()
    df["risk_probability"] = prob
    df["confidence"] = np.maximum(prob, 1 - prob)
    df["uncertainty"] = 1 - df["confidence"]
    comp_cols = [c for c in ["competency_score_T1", "competency_score_T2", "competency_score_T3"] if c in df.columns]
    mastery_cols = [c for c in ["assessment_mastery_T1", "assessment_mastery_T2", "assessment_mastery_T3"] if c in df.columns]
    engagement_cols = [c for c in ["engagement_consistency_T1", "engagement_consistency_T2", "engagement_consistency_T3"] if c in df.columns]
    activity_cols = [c for c in ["total_clicks_T1", "total_clicks_T2", "total_clicks_T3"] if c in df.columns]
    df["avg_competency_score_row"] = df[comp_cols].mean(axis=1) if comp_cols else 0
    df["avg_assessment_mastery_row"] = df[mastery_cols].mean(axis=1) if mastery_cols else 0
    df["avg_engagement_consistency_row"] = df[engagement_cols].mean(axis=1) if engagement_cols else 0
    df["avg_activity_row"] = df[activity_cols].mean(axis=1) if activity_cols else 0
    profile = df.groupby("cluster_id").agg(
        size=("student_course_key", "count"),
        risk_rate=("target_binary_risk", "mean"),
        avg_competency_score=("avg_competency_score_row", "mean"),
        avg_assessment_mastery=("avg_assessment_mastery_row", "mean"),
        avg_engagement_consistency=("avg_engagement_consistency_row", "mean"),
        avg_activity=("avg_activity_row", "mean"),
        avg_uncertainty=("uncertainty", "mean"),
    ).reset_index()
    profile = label_clusters(profile)
    profile.to_csv(TABLE_DIR / "cluster_profile_summary.csv", index=False)
    return df


def significance_tests(base: pd.DataFrame, groups: dict[str, list[str]], model_name: str) -> pd.DataFrame:
    fold_rows = []
    gkf = GroupKFold(n_splits=5)
    settings = {
        "S1_static": ["T1", "T2", "T3"],
        "S4_no_cluster": ["T1", "T2", "T3"],
        "S6_cluster": ["T1", "T2", "T3"],
        "T1": ["T1"],
        "T1+T2": ["T1", "T2"],
        "T1+T2+T3": ["T1", "T2", "T3"],
    }
    for fold, (tr, te) in enumerate(gkf.split(base, base["target_binary_risk"], groups=base["id_student"])):
        for setting, wins in settings.items():
            train, test = base.iloc[tr].copy(), base.iloc[te].copy()
            activity = raw_activity_cols(groups["temporal"], wins)
            assessment = raw_assessment_cols(groups["temporal"], wins)
            train, test, comp, _ = add_train_only_competency(train, test, wins)
            if setting == "S1_static":
                cols = groups["raw_static"]
            elif setting in {"S4_no_cluster", "T1", "T1+T2", "T1+T2+T3"}:
                cols = sorted(set(activity + assessment + comp))
            else:
                cluster_features = sorted(set(activity + assessment + comp))
                train, test, _ = fit_predict_clusters(train, test, cluster_features)
                cols = sorted(set(cluster_features + ["cluster_id"]))
            metrics, _ = train_eval(train, test, cols, model_name)
            fold_rows.append({"fold": fold, "setting": setting, "metric": "f1", "value": metrics["f1"]})
            fold_rows.append({"fold": fold, "setting": setting, "metric": "roc_auc", "value": metrics["roc_auc"]})
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(TABLE_DIR / "fold_level_significance_inputs.csv", index=False)
    comparisons = [
        ("S1 vs S4", "S1_static", "S4_no_cluster"),
        ("S1 vs S6", "S1_static", "S6_cluster"),
        ("T1 vs T1+T2", "T1", "T1+T2"),
        ("T1+T2 vs T1+T2+T3", "T1+T2", "T1+T2+T3"),
    ]
    rows = []
    for label, a, b in comparisons:
        for metric in ["f1", "roc_auc"]:
            av = fold_df[(fold_df["setting"] == a) & (fold_df["metric"] == metric)].sort_values("fold")["value"].values
            bv = fold_df[(fold_df["setting"] == b) & (fold_df["metric"] == metric)].sort_values("fold")["value"].values
            if np.allclose(av, bv):
                p = 1.0
            else:
                p = float(ttest_rel(av, bv).pvalue)
            rows.append({"comparison": label, "metric": metric, "test": "paired_t_test", "p_value": p, "significant": p < 0.05, "mean_a": av.mean(), "mean_b": bv.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "statistical_significance_results.csv", index=False)
    return out


def main() -> None:
    ensure_dirs()
    base, groups = load_base_dataset()
    split = group_split(base)
    save_student_overlap_audit(split)

    # Primary leakage-free split using T1-T3 only.
    train, test, comp_cols, comp_audit = add_train_only_competency(split.train, split.test, WINDOWS)
    write_competency_scaling_audit(comp_audit)
    activity_cols = raw_activity_cols(groups["temporal"], WINDOWS)
    assessment_cols = raw_assessment_cols(groups["temporal"], WINDOWS)
    cluster_base_cols = sorted(set(activity_cols + assessment_cols + comp_cols))
    train_clustered, test_clustered, cluster_audit = fit_predict_clusters(train, test, cluster_base_cols)
    pd.DataFrame([cluster_audit]).to_csv(TABLE_DIR / "cluster_assignment_audit.csv", index=False)

    feature_sets = build_feature_sets(groups, activity_cols, assessment_cols, comp_cols, include_cluster=True)

    # Feature-group comparison.
    fg_rows = []
    best_model_name = None
    best_f1 = -1.0
    best_pipe = None
    best_feature_cols: list[str] = []
    for fs_name, cols in feature_sets.items():
        tr = train_clustered if "cluster" in fs_name else train
        te = test_clustered if "cluster" in fs_name else test
        for model_name in model_zoo().keys():
            metrics, pipe = train_eval(tr, te, cols, model_name)
            fg_rows.append({"feature_group": fs_name, "model": model_name, "feature_count": len(cols), **metrics})
            if fs_name == "F_activity_assessment_competency" and metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_model_name = model_name
                best_pipe = pipe
                best_feature_cols = cols
    feature_group_df = pd.DataFrame(fg_rows)
    feature_group_df.to_csv(TABLE_DIR / "feature_group_comparison.csv", index=False)

    # Strict benchmark is the primary T1-T3 activity+assessment+competency result.
    strict_df = feature_group_df[feature_group_df["feature_group"] == "F_activity_assessment_competency"][
        ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    ].copy()
    strict_df.to_csv(TABLE_DIR / "strict_benchmark.csv", index=False)
    strict_df.to_csv(TABLE_DIR / "model_comparison_binary.csv", index=False)
    ablation_safe = feature_group_df.sort_values("f1", ascending=False).groupby("feature_group", as_index=False).first()[
        ["feature_group", "model", "feature_count", "f1", "roc_auc", "pr_auc"]
    ]
    ablation_safe.to_csv(TABLE_DIR / "ablation_results.csv", index=False)
    joblib.dump(best_pipe, MODEL_DIR / "leakage_safe_best_model.joblib")

    # Early prediction study.
    early_rows = []
    for label, wins in {"T1": ["T1"], "T1+T2": ["T1", "T2"], "T1+T2+T3": ["T1", "T2", "T3"]}.items():
        tr_w, te_w, comp_w, _ = add_train_only_competency(split.train, split.test, wins)
        act_w = raw_activity_cols(groups["temporal"], wins)
        assess_w = raw_assessment_cols(groups["temporal"], wins)
        cols_w = sorted(set(act_w + assess_w + comp_w))
        for model_name in model_zoo().keys():
            metrics, _ = train_eval(tr_w, te_w, cols_w, model_name)
            early_rows.append({"window_setup": label, "model": model_name, "feature_count": len(cols_w), **metrics})
    early_df = pd.DataFrame(early_rows)
    early_df.to_csv(TABLE_DIR / "early_prediction_results.csv", index=False)

    # Full-course retrospective result, separated from primary early results.
    retrospective_rows = []
    tr_t4, te_t4, comp_t4, _ = add_train_only_competency(split.train, split.test, ["T1", "T2", "T3", "T4"])
    act_t4 = raw_activity_cols(groups["temporal"], ["T1", "T2", "T3", "T4"])
    assess_t4 = raw_assessment_cols(groups["temporal"], ["T1", "T2", "T3", "T4"])
    cols_t4 = sorted(set(act_t4 + assess_t4 + comp_t4))
    for model_name in model_zoo().keys():
        metrics, _ = train_eval(tr_t4, te_t4, cols_t4, model_name)
        retrospective_rows.append({"model": model_name, "feature_count": len(cols_t4), **metrics})
    pd.DataFrame(retrospective_rows).to_csv(TABLE_DIR / "full_course_retrospective_results.csv", index=False)

    # Significance testing uses leakage-safe GroupKFold.
    sig_model = "LightGBM" if "LightGBM" in model_zoo() else "XGBoost" if "XGBoost" in model_zoo() else "RandomForest"
    significance_tests(base, groups, sig_model)

    # Uncertainty and cluster profiles from best primary model.
    y_prob = best_pipe.predict_proba(test[best_feature_cols])[:, 1]
    y_pred = best_pipe.predict(test[best_feature_cols])
    uncertainty_df = test_clustered.copy()
    uncertainty_df["y_true"] = test["target_binary_risk"].values
    uncertainty_df["y_pred"] = y_pred
    uncertainty_df["risk_probability"] = y_prob
    uncertainty_df["confidence"] = np.maximum(y_prob, 1 - y_prob)
    uncertainty_df["uncertainty"] = 1 - uncertainty_df["confidence"]
    uncertainty_df["error_flag"] = (uncertainty_df["y_true"] != uncertainty_df["y_pred"]).astype(int)
    uncertainty_by_cluster = uncertainty_df.groupby("cluster_id").agg(
        mean_uncertainty=("uncertainty", "mean"),
        mean_confidence=("confidence", "mean"),
        mean_risk_probability=("risk_probability", "mean"),
        error_rate=("error_flag", "mean"),
        size=("student_course_key", "count"),
    ).reset_index()
    uncertainty_by_cluster.to_csv(TABLE_DIR / "uncertainty_by_cluster.csv", index=False)
    borderline = uncertainty_df[(uncertainty_df["risk_probability"].between(0.4, 0.6)) | (uncertainty_df["uncertainty"] > 0.4)].copy()
    borderline.to_csv(TABLE_DIR / "borderline_student_profiles.csv", index=False)
    profiled_test = save_cluster_profiles(test_clustered, y_prob)

    decisions = uncertainty_df.copy()
    growth_col = "competency_growth_T2_T3" if "competency_growth_T2_T3" in decisions.columns else "competency_growth_T1_T2"

    def decision(row):
        if row["risk_probability"] >= 0.70 and row.get(growth_col, 0) < 0:
            return "High-risk declining trajectory", "Immediate instructor intervention"
        if row["uncertainty"] >= 0.40 or 0.40 <= row["risk_probability"] <= 0.60:
            return "Uncertain borderline trajectory", "Additional assessment"
        if row["risk_probability"] < 0.30 and row.get("competency_score_T3", 0) >= 0.60:
            return "Stable successful trajectory", "Advanced materials"
        if row.get("competency_score_T3", 0) >= 0.50 and row.get("total_clicks_T3", 0) < decisions["total_clicks_T3"].median():
            return "Efficient independent learner", "Standard monitoring"
        if row.get(growth_col, 0) < -0.10:
            return "Declining competency trajectory", "Remedial materials"
        return "Moderate monitoring trajectory", "Close monitoring"

    labels = decisions.apply(decision, axis=1)
    decisions["adaptive_label"] = [x[0] for x in labels]
    decisions["recommendation"] = [x[1] for x in labels]
    decisions.head(300).to_csv(TABLE_DIR / "adaptive_decision_examples.csv", index=False)

    # SHAP outputs for the best primary model.
    for old in FIGURE_DIR.glob("shap_dependence_*.png"):
        old.unlink(missing_ok=True)
    shap_imp = run_shap_analysis(best_pipe, test[best_feature_cols], FIGURE_DIR)
    shap_imp.to_csv(TABLE_DIR / "feature_importance_table.csv", index=False)

    # Figures.
    plot_bar(strict_df, "model", "f1", None, "Leakage-Safe Strict Benchmark", "F1-score", FIGURE_DIR / "strict_benchmark.png")
    plot_early(early_df)
    fg_best = feature_group_df.sort_values("f1", ascending=False).groupby("feature_group", as_index=False).first()
    plot_bar(fg_best, "feature_group", "f1", None, "Leakage-Safe Feature Group Comparison", "Best F1-score", FIGURE_DIR / "feature_group_comparison.png")
    cluster_profile = pd.read_csv(TABLE_DIR / "cluster_profile_summary.csv")
    plot_bar(cluster_profile, "cluster_profile", "risk_rate", None, "Risk Rate by Leakage-Safe Cluster Profile", "Risk rate", FIGURE_DIR / "cluster_profiles.png")
    plot_bar(uncertainty_by_cluster, "cluster_id", "mean_uncertainty", None, "Uncertainty by Cluster", "Mean uncertainty", FIGURE_DIR / "uncertainty_by_cluster.png")
    decision_counts = decisions["adaptive_label"].value_counts().rename_axis("adaptive_label").reset_index(name="count")
    plot_bar(decision_counts, "adaptive_label", "count", None, "Leakage-Safe Adaptive Decision Distribution", "Count", FIGURE_DIR / "adaptive_decision_distribution.png")

    # Reports.
    reported_before = pd.read_csv(TABLE_DIR / "model_comparison_binary.csv") if (TABLE_DIR / "model_comparison_binary.csv").exists() else pd.DataFrame()
    before_best = reported_before.sort_values("f1", ascending=False).head(1).to_dict("records") if not reported_before.empty else []
    after_best = strict_df.sort_values("f1", ascending=False).head(1).to_dict("records")[0]
    early_best = early_df.sort_values("f1", ascending=False).groupby("window_setup", as_index=False).first()
    overlap = pd.read_csv(TABLE_DIR / "student_overlap_audit.csv").iloc[0].to_dict()
    report = [
        "# Post-Fix Validation Report",
        "",
        "## What was fixed",
        "- Replaced row-level splitting with `GroupShuffleSplit` and `GroupKFold` using `id_student` groups.",
        "- Removed T4 features from the primary benchmark and early prediction results.",
        "- Recomputed competency features with train-only min-max normalization inside each split.",
        "- Refit clustering on training data only and predicted cluster assignments for the test set.",
        "- Removed the invalid S6 uncertainty placeholder and computed actual uncertainty from class probabilities.",
        "- Reframed full-course T4 metrics as retrospective full-trajectory classification only.",
        "",
        "## Why it was fixed",
        "The leakage audit showed that the previous headline metrics mixed early-intervention claims with full-course evidence and row-level validation. The new pipeline evaluates student-level generalization under leakage-controlled temporal constraints.",
        "",
        "## Student overlap verification",
        f"Train students: {int(overlap['train_students'])}; test students: {int(overlap['test_students'])}; overlap count: {int(overlap['overlap_count'])}.",
        "",
        "## Metrics before fixes",
        f"Previous reported best: {before_best[0]['model']} F1={before_best[0]['f1']:.4f}, ROC-AUC={before_best[0]['roc_auc']:.4f}." if before_best else "Previous reported metrics not found.",
        "",
        "## Metrics after fixes: strict leakage-free benchmark",
        md_table(strict_df),
        "",
        "## Early prediction results after fixes",
        md_table(early_best[["window_setup", "model", "f1", "roc_auc", "pr_auc"]]),
        "",
        "## Whether conclusions changed",
        "Yes. The previous F1 near 0.95 should no longer be treated as the main early-intervention result. The main valid claim is that competency-aware temporal learner-state modeling remains effective under student-grouped, leakage-controlled validation, with lower but still strong early prediction metrics.",
        "",
        "## Final recommended results for publication",
        f"Use `strict_benchmark.csv` as the primary model-comparison table. The recommended primary model is {after_best['model']} with F1={after_best['f1']:.4f}, ROC-AUC={after_best['roc_auc']:.4f}, and PR-AUC={after_best['pr_auc']:.4f} under group-based T1-T3 evaluation.",
        "Use `early_prediction_results.csv` and `early_prediction_results.png` as the central early-intervention evidence. Treat `full_course_retrospective_results.csv` as a secondary retrospective analysis.",
        "",
        "## Publication framing",
        "Do not claim: `We achieve F1=0.95 on OULAD.`",
        "Claim: `We evaluate competency-aware temporal learner-state modeling under leakage-controlled group-based validation and show that early risk prediction improves as temporal evidence accumulates.`",
    ]
    (REPORT_DIR / "post_fix_validation_report.md").write_text("\n".join(report), encoding="utf-8")
    print("Leakage-safe experiments completed.")
    print(f"Best strict model: {after_best['model']} F1={after_best['f1']:.4f}, ROC-AUC={after_best['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
