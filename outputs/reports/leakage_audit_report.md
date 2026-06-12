# Leakage Audit Report

## Executive Summary

The current project is reproducible and the shuffled-label test collapses to chance-level ROC-AUC, which argues against direct target-column leakage. Shuffled-label F1 remains nonzero because the target is nearly balanced and thresholded classifiers can still predict many positives. However, the headline F1 near 0.95 is not a leakage-free early-intervention result. It is inflated by full-course T4 assessment and activity evidence, row-level train/test splitting with student overlap, full-dataset competency normalization, and transductive clustering for S5/S6. The most defensible current results are the early prediction tables after the temporal-filter patch, especially T1--T3, but they still need group-by-student evaluation and train-only competency scaling.

### Bottom Line

Current full-course S4/S5/S6 metrics should **not** be presented as scientifically trustworthy evidence of early adaptive prediction. They can be presented only as retrospective/full-course trajectory classification. A corrected manuscript should emphasize the strict group-split benchmark and early-window results.

## Reported vs Strict Benchmark

Reported best binary model: **LightGBM**, F1=0.9499, ROC-AUC=0.9864.

| model | f1 | roc_auc |
| --- | --- | --- |
| LogisticRegression | 0.9121 | 0.9653 |
| RandomForest | 0.9090 | 0.9660 |
| XGBoost | 0.9109 | 0.9684 |
| LightGBM | 0.9123 | 0.9695 |


## Phase 1: Dataset and Target Audit

| feature | leakage_risk | reason |
| --- | --- | --- |
| final_result | not_in_feature_matrix | used in preprocessing.prepare_targets to create targets, then excluded from model feature groups |
| target_multiclass | critical | target column; must never be a feature |
| target_binary_risk | critical | target column; must never be a feature |
| passed_ratio_T1 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| failed_ratio_T1 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| passed_ratio_T2 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| failed_ratio_T2 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| passed_ratio_T3 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| failed_ratio_T3 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| passed_ratio_T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| failed_ratio_T4 | high | uses late/full-course evidence; invalid for early-intervention claims |

`final_result` is used in `preprocessing.prepare_targets` to create `target_multiclass` and `target_binary_risk`, then excluded from model feature groups. Direct target columns are present only as targets/metadata in the master dataframe. The feature-set construction excludes `target_binary_risk`, `target_multiclass`, and `final_result` from model inputs. `passed_ratio` and `failed_ratio` are suspicious by name, but code inspection shows they are derived from assessment scores and banked-assessment flags, not from `final_result`.

## Phase 2: Feature Leakage Audit

Full feature audit saved to `outputs/tables/leakage_feature_audit.csv`. High-risk or critical features are listed below.

| feature | source | temporal_window | leakage_risk | notes |
| --- | --- | --- | --- | --- |
| target_multiclass | identifier_or_target | global_or_static | critical | target column; must never be a feature |
| target_binary_risk | identifier_or_target | global_or_static | critical | target column; must never be a feature |
| total_clicks_T4 | activity | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| avg_clicks_per_day_T4 | activity | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| active_days_T4 | activity | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| activity_consistency_T4 | activity | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| activity_std_T4 | activity | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| last_activity_day_T4 | activity | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| clicks_per_active_day_T4 | activity | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| activity_growth_T3_T4 | activity | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| activity_drop_ratio | activity | global_or_static | high | computed using total_clicks_T4 and total_clicks_T2 |
| mean_score_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| weighted_score_avg_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| score_std_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| min_score_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| max_score_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| passed_ratio_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| failed_ratio_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| assessment_count_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| submission_delay_mean_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| submission_delay_std_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| score_trend_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| assessment_progress_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| assessment_mastery_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| learning_efficiency_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| engagement_consistency_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| progression_stability_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_score_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_growth_T3_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_growth_T1_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_volatility | competency | global_or_static | high | computed across T1-T4; includes future information for early prediction |

Special inspected features:

| feature | source | temporal_window | leakage_risk | notes |
| --- | --- | --- | --- | --- |
| weighted_score_avg_T1 | assessment | T1 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| passed_ratio_T1 | assessment | T1 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| failed_ratio_T1 | assessment | T1 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| submission_delay_mean_T1 | assessment | T1 | low | no direct target or obvious future reference from name |
| submission_delay_std_T1 | assessment | T1 | low | no direct target or obvious future reference from name |
| assessment_progress_T1 | assessment | T1 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| weighted_score_avg_T2 | assessment | T2 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| passed_ratio_T2 | assessment | T2 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| failed_ratio_T2 | assessment | T2 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| submission_delay_mean_T2 | assessment | T2 | low | no direct target or obvious future reference from name |
| submission_delay_std_T2 | assessment | T2 | low | no direct target or obvious future reference from name |
| assessment_progress_T2 | assessment | T2 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| weighted_score_avg_T3 | assessment | T3 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| passed_ratio_T3 | assessment | T3 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| failed_ratio_T3 | assessment | T3 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| submission_delay_mean_T3 | assessment | T3 | low | no direct target or obvious future reference from name |
| submission_delay_std_T3 | assessment | T3 | low | no direct target or obvious future reference from name |
| assessment_progress_T3 | assessment | T3 | medium | assessment outcome/progress feature; valid only if available at prediction cutoff |
| weighted_score_avg_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| passed_ratio_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| failed_ratio_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| submission_delay_mean_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| submission_delay_std_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| assessment_progress_T4 | assessment | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_score_T1 | competency | T1 | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_score_T2 | competency | T2 | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_score_T3 | competency | T3 | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_score_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_growth_T1_T2 | competency | T2 | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_growth_T2_T3 | competency | T3 | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_growth_T3_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_growth_T1_T4 | competency | T4 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_volatility | competency | global_or_static | high | computed across T1-T4; includes future information for early prediction |


## Phase 3: Temporal Leakage Audit

| experiment | forbidden_features_found | status | feature_count |
| --- | --- | --- | --- |
| T1 |  | PASS | 35 |
| T1+T2 |  | PASS | 61 |
| T1+T2+T3 |  | PASS | 87 |

The current early-prediction feature filter passes this audit. Earlier versions would have leaked future windows; the current `main_pipeline.py` lines 107-118 restrict early features to allowed suffixes and allowed competency-growth endpoints.

## Phase 4: Competency Score Audit

Formula: `competency_score_T = 0.30*assessment_mastery_T + 0.20*passed_ratio_T + 0.20*engagement_consistency_T + 0.15*learning_efficiency_T + 0.15*progression_stability_T`.

Top competency components by mutual information with binary target:

| component | correlation | mi_score | shap_importance | leakage_risk | reason |
| --- | --- | --- | --- | --- | --- |
| competency_growth_T3_T4 | 0.0717 | 0.4521 | 0.2997 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_growth_T2_T3 | 0.0407 | 0.3484 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| progression_stability_T4 | 0.3027 | 0.3468 |  | high | uses late/full-course evidence; invalid for early-intervention claims |
| progression_stability_T3 | 0.2812 | 0.3243 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_volatility | -0.1891 | 0.2876 | 0.6591 | high | computed across T1-T4; includes future information for early prediction |
| competency_growth_T1_T4 | 0.0707 | 0.2734 |  | high | uses late/full-course evidence; invalid for early-intervention claims |
| progression_stability_T2 | 0.2589 | 0.2663 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_growth_T1_T2 | 0.0288 | 0.2528 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| assessment_mastery_T4 | -0.5072 | 0.2327 |  | high | uses late/full-course evidence; invalid for early-intervention claims |
| assessment_mastery_T3 | -0.5089 | 0.2294 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_score_T4 | -0.5169 | 0.2142 | 0.0811 | high | uses late/full-course evidence; invalid for early-intervention claims |
| competency_score_T3 | -0.5202 | 0.2113 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_score_T2 | -0.5185 | 0.2041 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| assessment_mastery_T2 | -0.5054 | 0.1927 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| competency_score_T1 | -0.5077 | 0.1756 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| learning_efficiency_T4 | 0.0456 | 0.1596 |  | high | uses late/full-course evidence; invalid for early-intervention claims |
| assessment_mastery_T1 | -0.4897 | 0.1577 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| learning_efficiency_T3 | 0.0389 | 0.1383 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| learning_efficiency_T2 | 0.0271 | 0.1151 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |
| progression_stability_T1 | 0.1979 | 0.1077 |  | medium | derived from assessment/competency evidence; check temporal cutoff and normalization |

Interpretation: competency features are not direct label encodings, but T4 and T1-T4 variants encode late/final assessment evidence that is very close to the grading process. They are valid only for retrospective trajectory classification, not early prediction. Competency normalization is also fit on all records before splitting and must be moved inside train-only preprocessing.

## Phase 5: Train/Test Split Audit

| check | result |
| --- | --- |
| Same id_student in train and test | 1241 |
| Same student_course_key in train and test | 0 |
| Same course presentation in train and test | 22 |
| Duplicate student_course_key rows | 0 |
| Duplicate full rows | 0 |

The modeling code uses row-level `train_test_split` in `modeling.py` line 126 and `StratifiedKFold` in line 127. This permits the same student to appear in both train and test if the student has multiple enrollments. Use `GroupShuffleSplit` and `GroupKFold` by `id_student` for student-level generalization.

## Phase 6: Preprocessing Leakage Audit

| transformation | leakage_found | severity | evidence |
| --- | --- | --- | --- |
| sklearn imputation/scaling/one-hot inside modeling Pipeline | No | low | modeling.py lines 46-53 fit preprocessing inside train-only Pipeline |
| competency min-max normalization | Yes | medium | competency_features.py lines 7-12 normalize using entire processed dataset before split |
| clustering StandardScaler and KMeans/GMM | Yes | high for S5/S6 | clustering.py lines 12-20 fit scaler/clustering on full master_df before train_test_split |
| PCA visualization | No for model metrics | low | visualization only; not used as predictive feature |


## Phase 7: Cluster Leakage Audit

Current clustering is performed in `main_pipeline.py` lines 62-64 before model training. `run_clustering` fits `StandardScaler`, KMeans, and GMM on the entire `master_df` (`clustering.py` lines 12-20). The resulting `cluster_id` is added as a predictive feature in S5/S6 (`main_pipeline.py` lines 69-72). This is transductive train-test leakage because test-set covariates influence cluster centroids and labels before supervised splitting.

Cluster risk rates fitted on the full dataset:

| cluster_id | risk_rate |
| --- | --- |
| 0 | 0.9931 |
| 1 | 0.3777 |
| 2 | 0.2395 |
| 3 | 0.5040 |

Correction: fit clustering only on training data inside each split/fold, then assign test samples using `predict`. For GMM, use train-only `fit` and test `predict`. Do not use full-dataset cluster labels as supervised features.

## Phase 8: Uncertainty Leakage Audit

Actual uncertainty (`pred_proba`, `confidence`, `uncertainty`) is computed after prediction in `main_pipeline.py` lines 144-150 and is not reused for training. No circular post-prediction leakage was found. However, S6 uses `uncertainty_placeholder = 0.5` (`main_pipeline.py` line 71), so S6 is not a real uncertainty-feature ablation. It is scientifically misleading, but not performance leakage.

## Phase 9: Shuffled Label Test

| model | original_f1 | shuffled_f1 | original_roc_auc | shuffled_roc_auc |
| --- | --- | --- | --- | --- |
| LogisticRegression | 0.9379 | 0.6741 | 0.9804 | 0.4987 |
| RandomForest | 0.9468 | 0.5291 | 0.9839 | 0.4868 |
| XGBoost | 0.9440 | 0.6727 | 0.9847 | 0.4861 |
| LightGBM | 0.9473 | 0.6564 | 0.9855 | 0.4842 |

ROC-AUC collapses to chance under shuffled labels. F1 does not go to zero because the binary target is close to balanced and F1 depends on the predicted positive rate. The AUC collapse is the stronger evidence here and argues against direct target leakage through a target column or duplicate target encoding.

## Phase 10: Feature Removal Stress Test

| feature_set | model | f1 | roc_auc | feature_count |
| --- | --- | --- | --- | --- |
| A_static_only | LightGBM | 0.6651 | 0.6817 | 11 |
| B_activity_only | LightGBM | 0.9214 | 0.9627 | 31 |
| C_assessment_only | LightGBM | 0.9416 | 0.9826 | 48 |
| D_competency_only | LightGBM | 0.9381 | 0.9789 | 25 |
| E_full_S4 | LightGBM | 0.9473 | 0.9855 | 104 |

Assessment-derived and competency-derived features dominate performance. This is expected in OULAD because course grades and submission progress are part of the final-result mechanism. It is not direct label leakage, but it makes full-course T4 results unsuitable as evidence of early intervention performance.

## Phase 11: Leakage-Free Benchmark

Strict benchmark rules used: group split by `id_student`, no T4 features, no T3-T4/T1-T4 growth, no cluster features, no uncertainty features, train-only competency normalization, and sklearn Pipelines fit on the training split only.

| model | f1 | roc_auc |
| --- | --- | --- |
| LogisticRegression | 0.9121 | 0.9653 |
| RandomForest | 0.9090 | 0.9660 |
| XGBoost | 0.9109 | 0.9684 |
| LightGBM | 0.9123 | 0.9695 |


## Leakage Findings and Corrections

| issue | severity | files/functions | affected_features | correction | likely_metric_impact |
| --- | --- | --- | --- | --- | --- |
| Full-course T4 evidence in headline metrics | high | main_pipeline.py S4 feature set; temporal_features.py T4 assessment/activity features; competency_features.py T4/growth/volatility | *_T4, activity_growth_T3_T4, competency_growth_T3_T4, competency_growth_T1_T4, competency_volatility | Report T4 as retrospective only; for early prediction use only T1/T2/T3 features available at cutoff. | large decrease for early-use claims; strict benchmark quantifies expected drop |
| Student overlap leakage | high | modeling.py train_evaluate_models line 126; line 127 CV | all reported row-split metrics | Use GroupShuffleSplit/GroupKFold by id_student. | moderate to large, depending on repeated-enrollment patterns |
| Full-dataset competency normalization | medium | competency_features.py _normalize lines 7-12 | assessment_mastery_*, learning_efficiency_*, engagement_consistency_*, progression_stability_*, competency_score_* | Fit min/max or scaler on train only inside each split/fold. | small to moderate; mostly distributional leakage |
| Transductive cluster feature | high for S5/S6 | main_pipeline.py lines 62-64 and 69-72; clustering.py lines 12-20 | cluster_id | Fit clustering on training data only and predict cluster labels for test samples. | small in current tables because S5/S6 do not beat S4, but invalidates S5/S6 as reported |
| S6 uncertainty placeholder | medium | main_pipeline.py line 71 | uncertainty_placeholder | Remove S6 or compute uncertainty using nested/out-of-fold predictions without training on test-derived uncertainty. | minimal performance impact; conceptual invalidity |
| Course-presentation overlap | context-dependent | modeling.py train_test_split and StratifiedKFold | all row-split metrics | If claiming generalization to unseen presentations, group by code_module+code_presentation. | unknown; likely lower for unseen-presentation deployment |
| Test-set model/setting selection | medium | main_pipeline.py lines 80-89 | reported best setting/model and downstream XAI/uncertainty model | Use train/validation/test split or nested CV; reserve test set for one final evaluation. | small to moderate optimism in the chosen best model/setting |

## Final Conclusion

Can the current results be considered scientifically trustworthy? **Not as currently framed.** The project does not appear to contain direct target-column leakage, and the shuffled-label ROC-AUC test supports that conclusion. However, the headline full-course metrics are scientifically unsafe for adaptive early-warning claims because they use T4/full-course assessment evidence, row-level splits with student overlap, full-dataset competency normalization, and transductive cluster fitting in S5/S6. The current results are trustworthy only as retrospective trajectory-classification results under a row-level split. For a journal article, the main claims should be rebuilt around the strict group-split, train-only-preprocessing, no-T4 benchmark and the leakage-safe early-window experiments.
