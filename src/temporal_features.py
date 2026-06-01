import numpy as np
import pandas as pd

from .config import TEMPORAL_WINDOWS, WINDOW_ORDER
from .preprocessing import make_student_course_key


def _window_day_limit(df: pd.DataFrame, ratio: float) -> pd.Series:
    return np.floor(df["module_presentation_length"] * ratio).astype(int)


def _activity_consistency(day_counts: pd.Series) -> float:
    if len(day_counts) <= 1:
        return 0.0
    mu = float(day_counts.mean())
    sd = float(day_counts.std(ddof=0))
    return float(1.0 - min(1.0, sd / (mu + 1e-6)))


def build_temporal_activity_features(base_df: pd.DataFrame, student_vle: pd.DataFrame) -> pd.DataFrame:
    sv = make_student_course_key(student_vle)
    out = base_df[["student_course_key", "module_presentation_length"]].drop_duplicates().copy()

    for w, ratio in TEMPORAL_WINDOWS.items():
        tmp = out[["student_course_key", "module_presentation_length"]].copy()
        tmp["day_limit"] = _window_day_limit(tmp, ratio)
        merged = sv.merge(tmp[["student_course_key", "day_limit"]], on="student_course_key", how="inner")
        merged = merged[(merged["date"] >= 0) & (merged["date"] <= merged["day_limit"])].copy()
        if merged.empty:
            feats = pd.DataFrame({"student_course_key": out["student_course_key"].values})
        else:
            day_agg = merged.groupby(["student_course_key", "date"], as_index=False)["sum_click"].sum()
            grp = merged.groupby("student_course_key")
            base = grp["sum_click"].agg(total_clicks="sum", activity_std="std", last_activity_day="max")
            active_days = day_agg.groupby("student_course_key")["date"].nunique().rename("active_days")
            day_std = day_agg.groupby("student_course_key")["sum_click"].std().fillna(0)
            day_mu = day_agg.groupby("student_course_key")["sum_click"].mean().fillna(0)
            consistency = (1 - np.minimum(1, day_std / (day_mu + 1e-6))).rename("activity_consistency")
            feats = base.join(active_days, how="left").join(consistency, how="left").reset_index()
            feats["avg_clicks_per_day"] = feats["total_clicks"] / np.maximum(feats["active_days"], 1)
            feats["clicks_per_active_day"] = feats["avg_clicks_per_day"]
            feats["activity_std"] = feats["activity_std"].fillna(0)

        need = [
            "total_clicks",
            "avg_clicks_per_day",
            "active_days",
            "activity_consistency",
            "activity_std",
            "last_activity_day",
            "clicks_per_active_day",
        ]
        for c in need:
            if c not in feats:
                feats[c] = 0.0
        feats = feats[["student_course_key"] + need]
        feats = feats.rename(columns={c: f"{c}_{w}" for c in need})
        out = out.merge(feats, on="student_course_key", how="left")

    for c in out.columns:
        if c != "student_course_key":
            out[c] = out[c].fillna(0)

    for i in range(1, len(WINDOW_ORDER)):
        prev_w = WINDOW_ORDER[i - 1]
        cur_w = WINDOW_ORDER[i]
        out[f"activity_growth_{prev_w}_{cur_w}"] = out[f"total_clicks_{cur_w}"] - out[f"total_clicks_{prev_w}"]
    out["activity_drop_ratio"] = np.where(
        out["total_clicks_T4"] == 0,
        0,
        np.maximum(0, out["total_clicks_T2"] - out["total_clicks_T4"]) / np.maximum(out["total_clicks_T2"], 1),
    )

    return out


def build_temporal_assessment_features(
    base_df: pd.DataFrame, student_assessment: pd.DataFrame, assessments: pd.DataFrame
) -> pd.DataFrame:
    sa = student_assessment.merge(
        assessments[["id_assessment", "code_module", "code_presentation", "weight", "date"]].rename(columns={"date": "assessment_date"}),
        on="id_assessment",
        how="left",
    )
    sa = make_student_course_key(sa)

    out = base_df[["student_course_key", "module_presentation_length"]].drop_duplicates().copy()

    for w, ratio in TEMPORAL_WINDOWS.items():
        tmp = out[["student_course_key", "module_presentation_length"]].copy()
        tmp["day_limit"] = _window_day_limit(tmp, ratio)
        merged = sa.merge(tmp[["student_course_key", "day_limit"]], on="student_course_key", how="inner")
        merged = merged[(merged["date_submitted"] >= 0) & (merged["date_submitted"] <= merged["day_limit"])].copy()
        if merged.empty:
            feats = pd.DataFrame({"student_course_key": out["student_course_key"].values})
        else:
            merged["weight"] = merged["weight"].fillna(1.0)
            merged["weight_score"] = merged["score"].fillna(0) * merged["weight"]
            merged["passed"] = (merged["is_banked"].fillna(0).astype(int) == 1) | (merged["score"].fillna(0) >= 40)
            merged["submission_delay"] = merged["date_submitted"] - merged["assessment_date"].fillna(merged["date_submitted"])

            grp = merged.groupby("student_course_key")
            feats = grp["score"].agg(
                mean_score="mean",
                score_std="std",
                min_score="min",
                max_score="max",
                assessment_count="count",
            ).reset_index()
            ws = grp.apply(lambda x: (x["weight_score"].sum() / np.maximum(x["weight"].sum(), 1e-6))).rename("weighted_score_avg")
            pr = grp["passed"].mean().rename("passed_ratio")
            fd = (1 - pr).rename("failed_ratio")
            delay_mu = grp["submission_delay"].mean().rename("submission_delay_mean")
            delay_sd = grp["submission_delay"].std().fillna(0).rename("submission_delay_std")
            trend = grp.apply(lambda x: np.polyfit(np.arange(len(x)), x["score"].fillna(0).values, 1)[0] if len(x) > 1 else 0.0).rename("score_trend")
            progress = grp["assessment_date"].max().fillna(0).rename("assessment_progress")
            feats = feats.merge(ws, on="student_course_key", how="left")
            feats = feats.merge(pr, on="student_course_key", how="left")
            feats = feats.merge(fd, on="student_course_key", how="left")
            feats = feats.merge(delay_mu, on="student_course_key", how="left")
            feats = feats.merge(delay_sd, on="student_course_key", how="left")
            feats = feats.merge(trend, on="student_course_key", how="left")
            feats = feats.merge(progress, on="student_course_key", how="left")

        need = [
            "mean_score",
            "weighted_score_avg",
            "score_std",
            "min_score",
            "max_score",
            "passed_ratio",
            "failed_ratio",
            "assessment_count",
            "submission_delay_mean",
            "submission_delay_std",
            "score_trend",
            "assessment_progress",
        ]
        for c in need:
            if c not in feats:
                feats[c] = 0.0
        feats = feats[["student_course_key"] + need]
        feats = feats.rename(columns={c: f"{c}_{w}" for c in need})
        out = out.merge(feats, on="student_course_key", how="left")

    for c in out.columns:
        if c != "student_course_key":
            out[c] = out[c].fillna(0)
    return out
