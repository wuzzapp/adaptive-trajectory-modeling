import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE


def run_clustering(df: pd.DataFrame, feature_cols: list[str], n_clusters: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = df[feature_cols].fillna(0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=20)
    gmm = GaussianMixture(n_components=n_clusters, random_state=RANDOM_STATE)

    km_labels = km.fit_predict(Xs)
    gmm_labels = gmm.fit_predict(Xs)

    km_sil = silhouette_score(Xs, km_labels)
    gmm_sil = silhouette_score(Xs, gmm_labels)

    use_km = km_sil >= gmm_sil
    labels = km_labels if use_km else gmm_labels
    model_name = "KMeans" if use_km else "GMM"

    out = df[["student_course_key", "target_binary_risk"]].copy()
    out["cluster_id"] = labels

    cluster_sizes = out["cluster_id"].value_counts(normalize=False).sort_index()
    summary = pd.DataFrame(
        {
            "model": ["KMeans", "GMM", model_name],
            "silhouette": [km_sil, gmm_sil, silhouette_score(Xs, labels)],
            "davies_bouldin": [davies_bouldin_score(Xs, km_labels), davies_bouldin_score(Xs, gmm_labels), davies_bouldin_score(Xs, labels)],
            "cluster_size_distribution": [str(out["cluster_id"].value_counts().to_dict())] * 3,
        }
    )

    return out, summary


def label_cluster_profiles(df: pd.DataFrame) -> pd.DataFrame:
    profile = df.groupby("cluster_id").agg(
        risk_rate=("target_binary_risk", "mean"),
        competency_score_T4=("competency_score_T4", "mean"),
        competency_growth_T1_T4=("competency_growth_T1_T4", "mean"),
        activity_consistency_T4=("activity_consistency_T4", "mean"),
        learning_efficiency_T4=("learning_efficiency_T4", "mean"),
        size=("student_course_key", "count"),
    ).reset_index()

    labels = {}
    evidence = {}

    # 1) High-performing stable: low risk + high competency.
    high_idx = profile.sort_values(["risk_rate", "competency_score_T4"], ascending=[True, False]).index[0]
    labels[high_idx] = "high-performing stable learners"
    evidence[high_idx] = "lowest risk_rate and strongest competency_score_T4 among clusters"

    # 2) Risk-prone declining: high risk + weakest growth.
    remaining = profile.index.difference(list(labels.keys()))
    risk_idx = profile.loc[remaining].sort_values(["risk_rate", "competency_growth_T1_T4"], ascending=[False, True]).index[0]
    labels[risk_idx] = "risk-prone declining learners"
    evidence[risk_idx] = "highest risk_rate with weakest competency_growth_T1_T4 among remaining clusters"

    # 3) Low-activity but efficient: relative high efficiency + lower consistency.
    remaining = profile.index.difference(list(labels.keys()))
    if len(remaining) > 0:
        rem = profile.loc[remaining].copy()
        rem["eff_rank"] = rem["learning_efficiency_T4"].rank(method="dense", ascending=False)
        rem["cons_rank"] = rem["activity_consistency_T4"].rank(method="dense", ascending=True)
        rem["score"] = rem["eff_rank"] + rem["cons_rank"]
        efficient_idx = rem.sort_values(["score", "learning_efficiency_T4"], ascending=[True, False]).index[0]
        labels[efficient_idx] = "low-activity but efficient learners"
        evidence[efficient_idx] = "relatively high learning_efficiency_T4 with low activity_consistency_T4"

    # 4) Remaining clusters are irregular/anomalous.
    remaining = profile.index.difference(list(labels.keys()))
    for idx in remaining:
        labels[idx] = "irregular/anomalous learners"
        evidence[idx] = "does not match dominant high-performance, high-risk decline, or efficient-low-activity pattern"

    profile["cluster_profile"] = profile.index.map(labels)
    profile["label_evidence"] = profile.index.map(evidence)
    return profile
