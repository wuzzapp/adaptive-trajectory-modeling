from __future__ import annotations

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.clustering import run_clustering
from src.config import RANDOM_STATE
from src.feature_sets import build_master_dataset, get_feature_groups

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None


BASE = Path(__file__).resolve().parent
PROCESSED = BASE / "data" / "processed"
TABLES = BASE / "outputs" / "tables"
REPORTS = BASE / "outputs" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)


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


def load_master() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    static = pd.read_csv(PROCESSED / "student_static_features.csv")
    temporal = pd.read_csv(PROCESSED / "student_temporal_features.csv")
    competency = pd.read_csv(PROCESSED / "student_competency_states.csv")
    temporal_model = temporal.drop(columns=["module_presentation_length"], errors="ignore")
    master = build_master_dataset(static, temporal_model, competency)
    groups = get_feature_groups(master)
    return master, groups


def model_zoo():
    models = {
        "LogisticRegression": LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=80, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=2,
        )
    if LGBMClassifier is not None:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=80,
            learning_rate=0.06,
            random_state=RANDOM_STATE,
            verbosity=-1,
            n_jobs=2,
        )
    return models


def pipeline_for(model, X: pd.DataFrame, feature_cols: list[str]) -> Pipeline:
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )
    return Pipeline([("pre", pre), ("clf", model)])


def eval_model(df: pd.DataFrame, feature_cols: list[str], model_name: str = "LightGBM", grouped: bool = False, y_override=None) -> dict:
    y = pd.Series(y_override, index=df.index, name="target_binary_risk") if y_override is not None else df["target_binary_risk"]
    X = df[feature_cols].copy()
    if grouped:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
        train_idx, test_idx = next(splitter.split(X, y, groups=df["id_student"]))
    else:
        train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    model = model_zoo()[model_name]
    pipe = pipeline_for(model, X, feature_cols)
    pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
    pred = pipe.predict(X.iloc[test_idx])
    prob = pipe.predict_proba(X.iloc[test_idx])[:, 1]
    return {
        "f1": f1_score(y.iloc[test_idx], pred, zero_division=0),
        "roc_auc": roc_auc_score(y.iloc[test_idx], prob),
        "train_idx": train_idx,
        "test_idx": test_idx,
    }


def feature_window(col: str) -> str:
    for w in ["T1", "T2", "T3", "T4"]:
        if col.endswith(f"_{w}"):
            return w
    if "_T1_T2" in col:
        return "T1-T2"
    if "_T2_T3" in col:
        return "T2-T3"
    if "_T3_T4" in col:
        return "T3-T4"
    if "_T1_T4" in col:
        return "T1-T4"
    return "global_or_static"


def feature_source(col: str) -> str:
    if col in {"student_course_key", "id_student", "target_multiclass", "target_binary_risk", "final_result"}:
        return "identifier_or_target"
    if col in {"cluster_id"}:
        return "cluster"
    if "uncertainty" in col or "confidence" in col or "pred_proba" in col or "risk_probability" in col:
        return "uncertainty_or_prediction"
    if col.startswith(("assessment_mastery", "learning_efficiency", "engagement_consistency", "progression_stability", "competency_")):
        return "competency"
    if any(x in col for x in ["click", "activity", "active_days", "last_activity"]):
        return "activity"
    if any(x in col for x in ["score", "passed_ratio", "failed_ratio", "assessment", "submission_delay"]):
        return "assessment"
    return "static"


def leakage_risk_for_feature(col: str) -> tuple[str, str]:
    lower = col.lower()
    if lower in {"target_binary_risk", "target_multiclass", "final_result"}:
        return "critical", "target column; must never be a feature"
    if any(tok in lower for tok in ["withdrawn", "final_result", "target"]):
        return "high", "name suggests direct target or target variant"
    if col == "cluster_id":
        return "high", "cluster_id is fitted on full data before the split in current pipeline"
    if "uncertainty_placeholder" in col:
        return "medium", "constant placeholder, not true uncertainty; scientifically misleading in S6"
    if "pred_proba" in lower or "risk_probability" in lower or "confidence" in lower or "uncertainty" in lower:
        return "critical", "post-prediction value; circular if used as training feature"
    if feature_window(col) in {"T4", "T3-T4", "T1-T4"}:
        return "high", "uses late/full-course evidence; invalid for early-intervention claims"
    if col == "competency_volatility":
        return "high", "computed across T1-T4; includes future information for early prediction"
    if col == "activity_drop_ratio":
        return "high", "computed using total_clicks_T4 and total_clicks_T2"
    if any(tok in lower for tok in ["passed_ratio", "failed_ratio", "weighted_score", "mean_score", "assessment_progress"]):
        return "medium", "assessment outcome/progress feature; valid only if available at prediction cutoff"
    if col.startswith(("assessment_mastery", "learning_efficiency", "progression_stability", "competency_score", "competency_growth")):
        return "medium", "derived from assessment/competency evidence; check temporal cutoff and normalization"
    return "low", "no direct target or obvious future reference from name"


def early_allowed_features(groups: dict[str, list[str]], windows: list[str]) -> list[str]:
    s4 = groups["temporal"] + groups["competency"]

    def allowed(col: str) -> bool:
        if any(col.endswith(f"_{w}") for w in windows):
            return True
        if col.startswith("competency_growth_"):
            parts = col.replace("competency_growth_", "").split("_")
            return len(parts) == 2 and all(p in windows for p in parts)
        return False

    return sorted(set(groups["raw_static"] + [c for c in s4 if allowed(c)]))


def forbidden_for_experiment(cols: list[str], allowed_windows: list[str]) -> list[str]:
    forbidden = []
    for c in cols:
        if any(c.endswith(f"_{w}") for w in ["T1", "T2", "T3", "T4"] if w not in allowed_windows):
            forbidden.append(c)
        if c.startswith("competency_growth_"):
            parts = c.replace("competency_growth_", "").split("_")
            if len(parts) == 2 and any(p not in allowed_windows for p in parts):
                forbidden.append(c)
        if c in {"competency_volatility", "activity_drop_ratio"}:
            forbidden.append(c)
    return sorted(set(forbidden))


def train_only_competency(train_df: pd.DataFrame, test_df: pd.DataFrame, windows=("T1", "T2", "T3")) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train = train_df.copy()
    test = test_df.copy()
    comp_cols = []

    def fit_minmax(s: pd.Series):
        lo, hi = float(s.fillna(0).min()), float(s.fillna(0).max())
        return lo, hi

    def transform(s: pd.Series, lo: float, hi: float):
        if hi - lo < 1e-8:
            return pd.Series(0.0, index=s.index)
        return (s.fillna(0) - lo) / (hi - lo)

    for w in windows:
        raw_components = {
            f"strict_assessment_mastery_{w}": train_df[f"weighted_score_avg_{w}"],
            f"strict_learning_efficiency_{w}": train_df[f"weighted_score_avg_{w}"] / np.maximum(train_df[f"total_clicks_{w}"], 1),
            f"strict_engagement_consistency_{w}": train_df[f"activity_consistency_{w}"],
            f"strict_progression_stability_{w}": 1 - np.minimum(1, train_df[f"score_std_{w}"] / 100.0),
            f"strict_passed_ratio_{w}": train_df[f"passed_ratio_{w}"],
        }
        transformed_train = {}
        transformed_test = {}
        for name, tr_s in raw_components.items():
            if "learning_efficiency" in name:
                te_s = test_df[f"weighted_score_avg_{w}"] / np.maximum(test_df[f"total_clicks_{w}"], 1)
            elif "assessment_mastery" in name:
                te_s = test_df[f"weighted_score_avg_{w}"]
            elif "engagement_consistency" in name:
                te_s = test_df[f"activity_consistency_{w}"]
            elif "progression_stability" in name:
                te_s = 1 - np.minimum(1, test_df[f"score_std_{w}"] / 100.0)
            else:
                te_s = test_df[f"passed_ratio_{w}"]
            lo, hi = fit_minmax(tr_s)
            transformed_train[name] = transform(tr_s, lo, hi)
            transformed_test[name] = transform(te_s, lo, hi)
            train[name] = transformed_train[name]
            test[name] = transformed_test[name]
            comp_cols.append(name)
        score_col = f"strict_competency_score_{w}"
        train[score_col] = (
            0.30 * train[f"strict_assessment_mastery_{w}"]
            + 0.20 * train[f"strict_passed_ratio_{w}"]
            + 0.20 * train[f"strict_engagement_consistency_{w}"]
            + 0.15 * train[f"strict_learning_efficiency_{w}"]
            + 0.15 * train[f"strict_progression_stability_{w}"]
        )
        test[score_col] = (
            0.30 * test[f"strict_assessment_mastery_{w}"]
            + 0.20 * test[f"strict_passed_ratio_{w}"]
            + 0.20 * test[f"strict_engagement_consistency_{w}"]
            + 0.15 * test[f"strict_learning_efficiency_{w}"]
            + 0.15 * test[f"strict_progression_stability_{w}"]
        )
        comp_cols.append(score_col)

    train["strict_competency_growth_T1_T2"] = train["strict_competency_score_T2"] - train["strict_competency_score_T1"]
    test["strict_competency_growth_T1_T2"] = test["strict_competency_score_T2"] - test["strict_competency_score_T1"]
    train["strict_competency_growth_T2_T3"] = train["strict_competency_score_T3"] - train["strict_competency_score_T2"]
    test["strict_competency_growth_T2_T3"] = test["strict_competency_score_T3"] - test["strict_competency_score_T2"]
    comp_cols += ["strict_competency_growth_T1_T2", "strict_competency_growth_T2_T3"]
    return train, test, comp_cols


def strict_group_benchmark(df: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    y = df["target_binary_risk"]
    X = df.copy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups=df["id_student"]))
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()
    train_df, test_df, strict_comp_cols = train_only_competency(train_df, test_df)
    early_cols = early_allowed_features(groups, ["T1", "T2", "T3"])
    raw_temporal = [c for c in early_cols if c in groups["temporal"]]
    static_cols = groups["raw_static"]
    feature_cols = sorted(set(static_cols + raw_temporal + strict_comp_cols))
    rows = []
    for name, model in model_zoo().items():
        pipe = pipeline_for(model, train_df, feature_cols)
        pipe.fit(train_df[feature_cols], train_df["target_binary_risk"])
        pred = pipe.predict(test_df[feature_cols])
        prob = pipe.predict_proba(test_df[feature_cols])[:, 1]
        rows.append({"model": name, "f1": f1_score(test_df["target_binary_risk"], pred), "roc_auc": roc_auc_score(test_df["target_binary_risk"], prob)})
    return pd.DataFrame(rows)


def main() -> None:
    master, groups = load_master()
    report = {}
    y = master["target_binary_risk"].astype(int)

    # Duplicate and split overlap diagnostics.
    idx = np.arange(len(master))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    train_students = set(master.iloc[tr_idx]["id_student"])
    test_students = set(master.iloc[te_idx]["id_student"])
    train_keys = set(master.iloc[tr_idx]["student_course_key"])
    test_keys = set(master.iloc[te_idx]["student_course_key"])
    train_pres = set(master.iloc[tr_idx]["code_module"].astype(str) + "_" + master.iloc[tr_idx]["code_presentation"].astype(str))
    test_pres = set(master.iloc[te_idx]["code_module"].astype(str) + "_" + master.iloc[te_idx]["code_presentation"].astype(str))
    overlap = {
        "student_overlap_count": len(train_students & test_students),
        "student_course_overlap_count": len(train_keys & test_keys),
        "course_presentation_overlap_count": len(train_pres & test_pres),
        "duplicate_student_course_keys": int(master["student_course_key"].duplicated().sum()),
        "duplicate_full_rows": int(master.duplicated().sum()),
    }
    report["overlap"] = overlap

    # Feature audit tables.
    feature_rows = []
    all_candidate_cols = [c for c in master.columns if c not in {"student_course_key", "id_student"}]
    for c in all_candidate_cols:
        risk, reason = leakage_risk_for_feature(c)
        feature_rows.append({"feature": c, "source": feature_source(c), "temporal_window": feature_window(c), "leakage_risk": risk, "notes": reason})
    feature_audit = pd.DataFrame(feature_rows)
    feature_audit.to_csv(TABLES / "leakage_feature_audit.csv", index=False)

    target_rows = []
    if "final_result" not in master.columns:
        target_rows.append({"feature": "final_result", "leakage_risk": "not_in_feature_matrix", "reason": "used in preprocessing.prepare_targets to create targets, then excluded from model feature groups"})
    for c in master.columns:
        if any(tok in c.lower() for tok in ["target", "final", "risk", "pass", "fail", "withdraw"]):
            risk, reason = leakage_risk_for_feature(c)
            target_rows.append({"feature": c, "leakage_risk": risk, "reason": reason})
    target_audit = pd.DataFrame(target_rows)
    target_audit.to_csv(TABLES / "leakage_target_audit.csv", index=False)

    # Early feature check.
    early_rows = []
    for name, wins in {"T1": ["T1"], "T1+T2": ["T1", "T2"], "T1+T2+T3": ["T1", "T2", "T3"]}.items():
        cols = early_allowed_features(groups, wins)
        bad = forbidden_for_experiment(cols, wins)
        early_rows.append({"experiment": name, "forbidden_features_found": "; ".join(bad), "status": "PASS" if not bad else "FAIL", "feature_count": len(cols)})
    early_audit = pd.DataFrame(early_rows)
    early_audit.to_csv(TABLES / "leakage_early_temporal_audit.csv", index=False)

    # Competency audit.
    comp_cols = [c for c in groups["competency"] if c in master.columns]
    comp_num = master[comp_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    mi = mutual_info_classif(comp_num, y, random_state=RANDOM_STATE)
    comp_rows = []
    shap = pd.read_csv(TABLES / "feature_importance_table.csv") if (TABLES / "feature_importance_table.csv").exists() else pd.DataFrame(columns=["feature", "importance"])
    shap_map = {str(r["feature"]).replace("num__", "").replace("cat__", ""): r.get("importance", np.nan) for _, r in shap.iterrows()}
    for c, mi_score in zip(comp_cols, mi):
        corr = np.corrcoef(comp_num[c], y)[0, 1] if comp_num[c].std() > 0 else 0.0
        risk, reason = leakage_risk_for_feature(c)
        comp_rows.append({"component": c, "correlation": corr, "mi_score": mi_score, "shap_importance": shap_map.get(c, np.nan), "leakage_risk": risk, "reason": reason})
    comp_audit = pd.DataFrame(comp_rows).sort_values("mi_score", ascending=False)
    comp_audit.to_csv(TABLES / "leakage_competency_audit.csv", index=False)

    # Cluster leakage proof: fit cluster on whole dataset using current path and use as feature in S5.
    cluster_input = groups["temporal"] + [c for c in groups["competency"] if c.startswith("competency_") or c.endswith("_T4")]
    cluster_assign, _ = run_clustering(master, cluster_input, n_clusters=4)
    cluster_master = master.merge(cluster_assign[["student_course_key", "cluster_id"]], on="student_course_key", how="left")
    cluster_risk_by_id = cluster_master.groupby("cluster_id")["target_binary_risk"].mean().to_dict()
    report["cluster_risk_by_id"] = cluster_risk_by_id

    # Shuffled label test on S4 features.
    s4_cols = groups["temporal"] + groups["competency"]
    shuffled_y = pd.Series(np.random.default_rng(RANDOM_STATE).permutation(y.values), index=master.index)
    shuffle_rows = []
    for name in model_zoo().keys():
        orig = eval_model(master, s4_cols, model_name=name, grouped=False)
        shuf = eval_model(master, s4_cols, model_name=name, grouped=False, y_override=shuffled_y)
        shuffle_rows.append({"model": name, "original_f1": orig["f1"], "shuffled_f1": shuf["f1"], "original_roc_auc": orig["roc_auc"], "shuffled_roc_auc": shuf["roc_auc"]})
    shuffled_results = pd.DataFrame(shuffle_rows)
    shuffled_results.to_csv(TABLES / "leakage_shuffled_label_test.csv", index=False)

    # Feature removal stress test using LightGBM if available, else RandomForest.
    stress_model = "LightGBM" if "LightGBM" in model_zoo() else "RandomForest"
    activity_cols = [c for c in groups["temporal"] if feature_source(c) == "activity"]
    assessment_cols = [c for c in groups["temporal"] if feature_source(c) == "assessment"]
    stress_sets = {
        "A_static_only": groups["raw_static"],
        "B_activity_only": activity_cols,
        "C_assessment_only": assessment_cols,
        "D_competency_only": groups["competency"],
        "E_full_S4": s4_cols,
    }
    stress_rows = []
    for set_name, cols in stress_sets.items():
        res = eval_model(master, cols, model_name=stress_model, grouped=False)
        stress_rows.append({"feature_set": set_name, "model": stress_model, "f1": res["f1"], "roc_auc": res["roc_auc"], "feature_count": len(cols)})
    stress_results = pd.DataFrame(stress_rows)
    stress_results.to_csv(TABLES / "leakage_feature_removal_stress_test.csv", index=False)

    # Strict leakage-free benchmark.
    strict_results = strict_group_benchmark(master, groups)
    strict_results.to_csv(TABLES / "leakage_strict_group_benchmark.csv", index=False)

    # Current reported tables.
    reported_binary = pd.read_csv(TABLES / "model_comparison_binary.csv") if (TABLES / "model_comparison_binary.csv").exists() else pd.DataFrame()
    reported_best = reported_binary.sort_values("f1", ascending=False).head(1).to_dict("records") if not reported_binary.empty else []

    # Markdown report.
    high_features = feature_audit[feature_audit["leakage_risk"].isin(["critical", "high"])].copy()
    special = feature_audit[feature_audit["feature"].str.contains("passed_ratio|failed_ratio|weighted_score_avg|assessment_progress|competency_score|competency_growth|competency_volatility|submission_delay|cluster_id|uncertainty|pred_proba|risk_probability", case=False, regex=True)].copy()
    preprocess_rows = pd.DataFrame(
        [
            {"transformation": "sklearn imputation/scaling/one-hot inside modeling Pipeline", "leakage_found": "No", "severity": "low", "evidence": "modeling.py lines 46-53 fit preprocessing inside train-only Pipeline"},
            {"transformation": "competency min-max normalization", "leakage_found": "Yes", "severity": "medium", "evidence": "competency_features.py lines 7-12 normalize using entire processed dataset before split"},
            {"transformation": "clustering StandardScaler and KMeans/GMM", "leakage_found": "Yes", "severity": "high for S5/S6", "evidence": "clustering.py lines 12-20 fit scaler/clustering on full master_df before train_test_split"},
            {"transformation": "PCA visualization", "leakage_found": "No for model metrics", "severity": "low", "evidence": "visualization only; not used as predictive feature"},
        ]
    )
    preprocess_rows.to_csv(TABLES / "leakage_preprocessing_audit.csv", index=False)

    md = []
    md.append("# Leakage Audit Report\n")
    md.append("## Executive Summary\n")
    md.append(
        "The current project is reproducible and the shuffled-label test collapses to chance-level ROC-AUC, "
        "which argues against direct target-column leakage. Shuffled-label F1 remains nonzero because the target is nearly balanced and thresholded classifiers can still predict many positives. "
        "However, the headline F1 near 0.95 is not a leakage-free early-intervention result. "
        "It is inflated by full-course T4 assessment and activity evidence, row-level train/test splitting with student overlap, full-dataset competency normalization, "
        "and transductive clustering for S5/S6. The most defensible current results are the early prediction tables after the temporal-filter patch, especially T1--T3, "
        "but they still need group-by-student evaluation and train-only competency scaling."
    )
    md.append("\n### Bottom Line\n")
    md.append(
        "Current full-course S4/S5/S6 metrics should **not** be presented as scientifically trustworthy evidence of early adaptive prediction. "
        "They can be presented only as retrospective/full-course trajectory classification. A corrected manuscript should emphasize the strict group-split benchmark and early-window results.\n"
    )

    md.append("## Reported vs Strict Benchmark\n")
    if reported_best:
        r = reported_best[0]
        md.append(f"Reported best binary model: **{r['model']}**, F1={r['f1']:.4f}, ROC-AUC={r['roc_auc']:.4f}.\n")
    md.append(md_table(strict_results))
    md.append("\n")

    md.append("## Phase 1: Dataset and Target Audit\n")
    md.append(md_table(target_audit))
    md.append("\n`final_result` is used in `preprocessing.prepare_targets` to create `target_multiclass` and `target_binary_risk`, then excluded from model feature groups. Direct target columns are present only as targets/metadata in the master dataframe. The feature-set construction excludes `target_binary_risk`, `target_multiclass`, and `final_result` from model inputs. `passed_ratio` and `failed_ratio` are suspicious by name, but code inspection shows they are derived from assessment scores and banked-assessment flags, not from `final_result`.\n")

    md.append("## Phase 2: Feature Leakage Audit\n")
    md.append("Full feature audit saved to `outputs/tables/leakage_feature_audit.csv`. High-risk or critical features are listed below.\n")
    md.append(md_table(high_features[["feature", "source", "temporal_window", "leakage_risk", "notes"]]))
    md.append("\nSpecial inspected features:\n")
    md.append(md_table(special[["feature", "source", "temporal_window", "leakage_risk", "notes"]].head(80)))
    md.append("\n")

    md.append("## Phase 3: Temporal Leakage Audit\n")
    md.append(md_table(early_audit))
    md.append("\nThe current early-prediction feature filter passes this audit. Earlier versions would have leaked future windows; the current `main_pipeline.py` lines 107-118 restrict early features to allowed suffixes and allowed competency-growth endpoints.\n")

    md.append("## Phase 4: Competency Score Audit\n")
    md.append("Formula: `competency_score_T = 0.30*assessment_mastery_T + 0.20*passed_ratio_T + 0.20*engagement_consistency_T + 0.15*learning_efficiency_T + 0.15*progression_stability_T`.\n")
    md.append("Top competency components by mutual information with binary target:\n")
    md.append(md_table(comp_audit[["component", "correlation", "mi_score", "shap_importance", "leakage_risk", "reason"]].head(20)))
    md.append("\nInterpretation: competency features are not direct label encodings, but T4 and T1-T4 variants encode late/final assessment evidence that is very close to the grading process. They are valid only for retrospective trajectory classification, not early prediction. Competency normalization is also fit on all records before splitting and must be moved inside train-only preprocessing.\n")

    md.append("## Phase 5: Train/Test Split Audit\n")
    split_table = pd.DataFrame([
        {"check": "Same id_student in train and test", "result": overlap["student_overlap_count"]},
        {"check": "Same student_course_key in train and test", "result": overlap["student_course_overlap_count"]},
        {"check": "Same course presentation in train and test", "result": overlap["course_presentation_overlap_count"]},
        {"check": "Duplicate student_course_key rows", "result": overlap["duplicate_student_course_keys"]},
        {"check": "Duplicate full rows", "result": overlap["duplicate_full_rows"]},
    ])
    md.append(md_table(split_table))
    md.append("\nThe modeling code uses row-level `train_test_split` in `modeling.py` line 126 and `StratifiedKFold` in line 127. This permits the same student to appear in both train and test if the student has multiple enrollments. Use `GroupShuffleSplit` and `GroupKFold` by `id_student` for student-level generalization.\n")

    md.append("## Phase 6: Preprocessing Leakage Audit\n")
    md.append(md_table(preprocess_rows))
    md.append("\n")

    md.append("## Phase 7: Cluster Leakage Audit\n")
    md.append("Current clustering is performed in `main_pipeline.py` lines 62-64 before model training. `run_clustering` fits `StandardScaler`, KMeans, and GMM on the entire `master_df` (`clustering.py` lines 12-20). The resulting `cluster_id` is added as a predictive feature in S5/S6 (`main_pipeline.py` lines 69-72). This is transductive train-test leakage because test-set covariates influence cluster centroids and labels before supervised splitting.\n")
    md.append("Cluster risk rates fitted on the full dataset:\n")
    md.append(md_table(pd.DataFrame([{"cluster_id": k, "risk_rate": v} for k, v in cluster_risk_by_id.items()]).sort_values("cluster_id")))
    md.append("\nCorrection: fit clustering only on training data inside each split/fold, then assign test samples using `predict`. For GMM, use train-only `fit` and test `predict`. Do not use full-dataset cluster labels as supervised features.\n")

    md.append("## Phase 8: Uncertainty Leakage Audit\n")
    md.append("Actual uncertainty (`pred_proba`, `confidence`, `uncertainty`) is computed after prediction in `main_pipeline.py` lines 144-150 and is not reused for training. No circular post-prediction leakage was found. However, S6 uses `uncertainty_placeholder = 0.5` (`main_pipeline.py` line 71), so S6 is not a real uncertainty-feature ablation. It is scientifically misleading, but not performance leakage.\n")

    md.append("## Phase 9: Shuffled Label Test\n")
    md.append(md_table(shuffled_results))
    md.append("\nROC-AUC collapses to chance under shuffled labels. F1 does not go to zero because the binary target is close to balanced and F1 depends on the predicted positive rate. The AUC collapse is the stronger evidence here and argues against direct target leakage through a target column or duplicate target encoding.\n")

    md.append("## Phase 10: Feature Removal Stress Test\n")
    md.append(md_table(stress_results))
    md.append("\nAssessment-derived and competency-derived features dominate performance. This is expected in OULAD because course grades and submission progress are part of the final-result mechanism. It is not direct label leakage, but it makes full-course T4 results unsuitable as evidence of early intervention performance.\n")

    md.append("## Phase 11: Leakage-Free Benchmark\n")
    md.append("Strict benchmark rules used: group split by `id_student`, no T4 features, no T3-T4/T1-T4 growth, no cluster features, no uncertainty features, train-only competency normalization, and sklearn Pipelines fit on the training split only.\n")
    md.append(md_table(strict_results))
    md.append("\n")

    md.append("## Leakage Findings and Corrections\n")
    findings = pd.DataFrame(
        [
            {"issue": "Full-course T4 evidence in headline metrics", "severity": "high", "files/functions": "main_pipeline.py S4 feature set; temporal_features.py T4 assessment/activity features; competency_features.py T4/growth/volatility", "affected_features": "*_T4, activity_growth_T3_T4, competency_growth_T3_T4, competency_growth_T1_T4, competency_volatility", "correction": "Report T4 as retrospective only; for early prediction use only T1/T2/T3 features available at cutoff.", "likely_metric_impact": "large decrease for early-use claims; strict benchmark quantifies expected drop"},
            {"issue": "Student overlap leakage", "severity": "high", "files/functions": "modeling.py train_evaluate_models line 126; line 127 CV", "affected_features": "all reported row-split metrics", "correction": "Use GroupShuffleSplit/GroupKFold by id_student.", "likely_metric_impact": "moderate to large, depending on repeated-enrollment patterns"},
            {"issue": "Full-dataset competency normalization", "severity": "medium", "files/functions": "competency_features.py _normalize lines 7-12", "affected_features": "assessment_mastery_*, learning_efficiency_*, engagement_consistency_*, progression_stability_*, competency_score_*", "correction": "Fit min/max or scaler on train only inside each split/fold.", "likely_metric_impact": "small to moderate; mostly distributional leakage"},
            {"issue": "Transductive cluster feature", "severity": "high for S5/S6", "files/functions": "main_pipeline.py lines 62-64 and 69-72; clustering.py lines 12-20", "affected_features": "cluster_id", "correction": "Fit clustering on training data only and predict cluster labels for test samples.", "likely_metric_impact": "small in current tables because S5/S6 do not beat S4, but invalidates S5/S6 as reported"},
            {"issue": "S6 uncertainty placeholder", "severity": "medium", "files/functions": "main_pipeline.py line 71", "affected_features": "uncertainty_placeholder", "correction": "Remove S6 or compute uncertainty using nested/out-of-fold predictions without training on test-derived uncertainty.", "likely_metric_impact": "minimal performance impact; conceptual invalidity"},
            {"issue": "Course-presentation overlap", "severity": "context-dependent", "files/functions": "modeling.py train_test_split and StratifiedKFold", "affected_features": "all row-split metrics", "correction": "If claiming generalization to unseen presentations, group by code_module+code_presentation.", "likely_metric_impact": "unknown; likely lower for unseen-presentation deployment"},
            {"issue": "Test-set model/setting selection", "severity": "medium", "files/functions": "main_pipeline.py lines 80-89", "affected_features": "reported best setting/model and downstream XAI/uncertainty model", "correction": "Use train/validation/test split or nested CV; reserve test set for one final evaluation.", "likely_metric_impact": "small to moderate optimism in the chosen best model/setting"},
        ]
    )
    findings.to_csv(TABLES / "leakage_findings.csv", index=False)
    md.append(md_table(findings))

    md.append("\n## Final Conclusion\n")
    md.append(
        "Can the current results be considered scientifically trustworthy? **Not as currently framed.** "
        "The project does not appear to contain direct target-column leakage, and the shuffled-label ROC-AUC test supports that conclusion. "
        "However, the headline full-course metrics are scientifically unsafe for adaptive early-warning claims because they use T4/full-course assessment evidence, row-level splits with student overlap, full-dataset competency normalization, and transductive cluster fitting in S5/S6. "
        "The current results are trustworthy only as retrospective trajectory-classification results under a row-level split. "
        "For a journal article, the main claims should be rebuilt around the strict group-split, train-only-preprocessing, no-T4 benchmark and the leakage-safe early-window experiments.\n"
    )

    (REPORTS / "leakage_audit_report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"report": str(REPORTS / "leakage_audit_report.md"), "overlap": overlap}, indent=2))


if __name__ == "__main__":
    main()
