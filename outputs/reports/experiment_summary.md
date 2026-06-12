# Leakage-Controlled Experiment Summary

- Dataset size: 32,593 student-course records.
- Validation design: group-based split by `id_student`; the same student cannot appear in both train and test.
- Student overlap after fix: 0.
- Primary task: early binary risk prediction using T1-T3 evidence only.
- Excluded from primary benchmark: T4 features, future-window growth, transductive cluster features, and uncertainty-as-input features.
- Competency scaling: fitted on training data only, then applied to test data.
- Clustering: fitted on training data only; test clusters are assigned by prediction.
- Primary benchmark file: `outputs/tables/strict_benchmark.csv`.
- Primary early prediction file: `outputs/tables/early_prediction_results.csv`.
- Best strict benchmark model: XGBoost.
- Best strict benchmark F1: 0.9131.
- Best strict benchmark ROC-AUC: 0.9691.
- Best strict benchmark PR-AUC: 0.9774.
- Early prediction trend: F1 improves from approximately 0.807 at T1 to 0.870 at T1+T2 and 0.913 at T1+T2+T3.
- Retrospective full-course results are saved separately in `outputs/tables/full_course_retrospective_results.csv` and should not be used as early-intervention evidence.

Recommended scientific framing:

> We evaluate competency-aware temporal learner-state modeling under leakage-controlled group-based validation and show that early risk prediction improves as temporal evidence accumulates.

Do not frame the paper around the previous full-course F1 near 0.95. That value used T4 evidence and row-level validation and is not the primary publication result.
