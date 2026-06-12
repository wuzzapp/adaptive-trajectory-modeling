# Leakage-Safe Publication Summary

The revised experimental pipeline evaluates adaptive educational trajectory modeling under leakage-controlled validation. The main result is no longer the previous full-course F1 around 0.95. The primary result is a group-based early prediction benchmark using only T1-T3 evidence.

Main fixes:

- Student-group split using `id_student`.
- Train-only competency normalization.
- Train-only clustering with test cluster prediction.
- Removal of T4 from primary early-intervention metrics.
- Removal of the invalid uncertainty placeholder.
- Actual uncertainty from predicted class probabilities.
- Separate retrospective full-course analysis.

Primary publication result:

- Best model: XGBoost.
- F1: 0.9131.
- ROC-AUC: 0.9691.
- PR-AUC: 0.9774.

Early prediction result:

- T1: best F1 approximately 0.807.
- T1+T2: best F1 approximately 0.870.
- T1+T2+T3: best F1 approximately 0.913.

Recommended claim:

> The proposed framework remains effective under leakage-controlled student-group validation and provides interpretable early risk prediction through temporal learner states, competency representations, uncertainty analysis, clustering, and SHAP explanations.
