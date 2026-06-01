import pandas as pd


def build_master_dataset(static_df: pd.DataFrame, temporal_df: pd.DataFrame, competency_df: pd.DataFrame) -> pd.DataFrame:
    df = static_df.merge(temporal_df, on="student_course_key", how="left")
    df = df.merge(competency_df, on="student_course_key", how="left")
    return df.fillna(0)


def get_feature_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    id_cols = {"student_course_key", "id_student", "target_multiclass", "target_binary_risk", "final_result"}
    static_num = ["num_of_prev_attempts", "studied_credits", "module_presentation_length"]
    static_cat = [c for c in ["gender", "region", "highest_education", "imd_band", "age_band", "disability", "code_module", "code_presentation"] if c in df.columns]
    temporal = [c for c in df.columns if any(c.endswith(f"_{w}") for w in ["T1", "T2", "T3", "T4"]) and c not in static_cat and c not in id_cols]
    competency = [c for c in df.columns if c.startswith("assessment_mastery_") or c.startswith("learning_efficiency_") or c.startswith("engagement_consistency_") or c.startswith("progression_stability_") or c.startswith("competency_")]
    raw_static = [c for c in static_num + static_cat if c in df.columns]
    return {
        "raw_static": raw_static,
        "temporal": sorted(list(set(temporal) - set(competency))),
        "competency": sorted(competency),
    }
