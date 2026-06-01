import pandas as pd


def compute_uncertainty_table(pred_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pred_df.copy()
    p = df["pred_proba"].clip(0, 1)
    df["confidence"] = p.where(p >= 0.5, 1 - p)
    df["uncertainty"] = 1 - df["confidence"]
    df["error_flag"] = (df["y_true"] != df["y_pred"]).astype(int)

    by_cluster_unc = df.groupby("cluster_id").agg(
        mean_uncertainty=("uncertainty", "mean"),
        mean_confidence=("confidence", "mean"),
        mean_risk_probability=("pred_proba", "mean"),
        size=("student_course_key", "count"),
    ).reset_index()

    by_cluster_err = df.groupby("cluster_id").agg(
        error_rate=("error_flag", "mean"),
        avg_risk=("pred_proba", "mean"),
        size=("student_course_key", "count"),
    ).reset_index()

    borderline = df[(df["pred_proba"].between(0.4, 0.6)) | (df["uncertainty"] > 0.45)].copy()
    return by_cluster_unc, by_cluster_err, borderline
