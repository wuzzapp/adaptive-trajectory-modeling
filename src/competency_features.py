import numpy as np
import pandas as pd

from .config import WINDOW_ORDER


def _normalize(s: pd.Series) -> pd.Series:
    s = s.fillna(0)
    lo, hi = s.min(), s.max()
    if hi - lo < 1e-8:
        return pd.Series(0.0, index=s.index)
    return (s - lo) / (hi - lo)


def build_competency_features(temporal_df: pd.DataFrame) -> pd.DataFrame:
    df = temporal_df[["student_course_key"]].copy()
    for w in WINDOW_ORDER:
        assess_mastery = _normalize(temporal_df[f"weighted_score_avg_{w}"])
        learning_eff = _normalize(temporal_df[f"weighted_score_avg_{w}"] / np.maximum(temporal_df[f"total_clicks_{w}"], 1))
        engage_cons = _normalize(temporal_df[f"activity_consistency_{w}"])
        prog_stability = _normalize(1 - np.minimum(1, temporal_df[f"score_std_{w}"] / 100.0))
        passed = _normalize(temporal_df[f"passed_ratio_{w}"])

        competency_score = 0.30 * assess_mastery + 0.20 * passed + 0.20 * engage_cons + 0.15 * learning_eff + 0.15 * prog_stability

        df[f"assessment_mastery_{w}"] = assess_mastery
        df[f"learning_efficiency_{w}"] = learning_eff
        df[f"engagement_consistency_{w}"] = engage_cons
        df[f"progression_stability_{w}"] = prog_stability
        df[f"competency_score_{w}"] = competency_score

    df["competency_growth_T1_T2"] = df["competency_score_T2"] - df["competency_score_T1"]
    df["competency_growth_T2_T3"] = df["competency_score_T3"] - df["competency_score_T2"]
    df["competency_growth_T3_T4"] = df["competency_score_T4"] - df["competency_score_T3"]
    df["competency_growth_T1_T4"] = df["competency_score_T4"] - df["competency_score_T1"]
    df["competency_volatility"] = df[[f"competency_score_{w}" for w in WINDOW_ORDER]].std(axis=1).fillna(0)
    return df
