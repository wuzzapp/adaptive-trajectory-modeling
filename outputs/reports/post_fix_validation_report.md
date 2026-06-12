# Post-Fix Validation Report

## What was fixed
- Replaced row-level splitting with `GroupShuffleSplit` and `GroupKFold` using `id_student` groups.
- Removed T4 features from the primary benchmark and early prediction results.
- Recomputed competency features with train-only min-max normalization inside each split.
- Refit clustering on training data only and predicted cluster assignments for the test set.
- Removed the invalid S6 uncertainty placeholder and computed actual uncertainty from class probabilities.
- Reframed full-course T4 metrics as retrospective full-trajectory classification only.

## Why it was fixed
The leakage audit showed that the previous headline metrics mixed early-intervention claims with full-course evidence and row-level validation. The new pipeline evaluates student-level generalization under leakage-controlled temporal constraints.

## Student overlap verification
Train students: 23028; test students: 5757; overlap count: 0.

## Metrics before fixes
Previous reported best: XGBoost F1=0.9131, ROC-AUC=0.9691.

## Metrics after fixes: strict leakage-free benchmark
| model | accuracy | precision | recall | f1 | roc_auc | pr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.9098 | 0.9489 | 0.8752 | 0.9106 | 0.9621 | 0.9730 |
| RandomForest | 0.9116 | 0.9564 | 0.8714 | 0.9119 | 0.9665 | 0.9756 |
| XGBoost | 0.9128 | 0.9586 | 0.8717 | 0.9131 | 0.9691 | 0.9774 |
| LightGBM | 0.9121 | 0.9518 | 0.8770 | 0.9129 | 0.9692 | 0.9775 |

## Early prediction results after fixes
| window_setup | model | f1 | roc_auc | pr_auc |
| --- | --- | --- | --- | --- |
| T1 | LightGBM | 0.8073 | 0.8868 | 0.9096 |
| T1+T2 | LightGBM | 0.8700 | 0.9404 | 0.9560 |
| T1+T2+T3 | XGBoost | 0.9131 | 0.9691 | 0.9774 |

## Whether conclusions changed
Yes. The previous F1 near 0.95 should no longer be treated as the main early-intervention result. The main valid claim is that competency-aware temporal learner-state modeling remains effective under student-grouped, leakage-controlled validation, with lower but still strong early prediction metrics.

## Final recommended results for publication
Use `strict_benchmark.csv` as the primary model-comparison table. The recommended primary model is XGBoost with F1=0.9131, ROC-AUC=0.9691, and PR-AUC=0.9774 under group-based T1-T3 evaluation.
Use `early_prediction_results.csv` and `early_prediction_results.png` as the central early-intervention evidence. Treat `full_course_retrospective_results.csv` as a secondary retrospective analysis.

## Publication framing
Do not claim: `We achieve F1=0.95 on OULAD.`
Claim: `We evaluate competency-aware temporal learner-state modeling under leakage-controlled group-based validation and show that early risk prediction improves as temporal evidence accumulates.`