import pandas as pd


def adaptive_decision_logic(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    decisions = []
    recs = []
    for _, r in out.iterrows():
        if r["pred_proba"] >= 0.7 and r["competency_growth_T1_T4"] < 0:
            d, rec = "High-risk declining trajectory", "Immediate instructor intervention"
        elif r["uncertainty"] > 0.45:
            d, rec = "Uncertain borderline trajectory", "Additional assessment"
        elif r["competency_score_T4"] >= 0.7 and r["pred_proba"] < 0.3:
            d, rec = "Stable successful trajectory", "Advanced materials"
        elif r["learning_efficiency_T4"] >= 0.65 and r["activity_consistency_T4"] < 0.5:
            d, rec = "Efficient independent learner", "Standard monitoring"
        elif r["competency_growth_T1_T4"] < -0.1:
            d, rec = "Declining competency trajectory", "Remedial materials"
        else:
            d, rec = "Moderate monitoring trajectory", "Close monitoring"
        decisions.append(d)
        recs.append(rec)
    out["adaptive_label"] = decisions
    out["recommendation"] = recs
    return out
