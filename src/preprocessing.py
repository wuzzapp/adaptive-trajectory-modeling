import numpy as np
import pandas as pd


def make_student_course_key(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["student_course_key"] = (
        df["id_student"].astype(str)
        + "_"
        + df["code_module"].astype(str)
        + "_"
        + df["code_presentation"].astype(str)
    )
    return df


def prepare_targets(student_info: pd.DataFrame) -> pd.DataFrame:
    df = make_student_course_key(student_info)
    df = df[df["final_result"].isin(["Distinction", "Pass", "Fail", "Withdrawn"])].copy()
    df["target_multiclass"] = df["final_result"]
    df["target_binary_risk"] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    return df


def merge_course_length(student_df: pd.DataFrame, courses_df: pd.DataFrame) -> pd.DataFrame:
    merged = student_df.merge(
        courses_df[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left",
    )
    merged["module_presentation_length"] = merged["module_presentation_length"].fillna(
        merged["module_presentation_length"].median()
    )
    return merged


def build_static_features(student_info: pd.DataFrame) -> pd.DataFrame:
    keep_cols = [
        "student_course_key",
        "id_student",
        "code_module",
        "code_presentation",
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
        "module_presentation_length",
        "target_multiclass",
        "target_binary_risk",
    ]
    df = student_info[keep_cols].copy()
    cat_cols = ["gender", "region", "highest_education", "imd_band", "age_band", "disability", "code_module", "code_presentation"]
    for c in cat_cols:
        df[c] = df[c].fillna("Unknown")
    num_cols = ["num_of_prev_attempts", "studied_credits", "module_presentation_length"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[c].median())
    return df
