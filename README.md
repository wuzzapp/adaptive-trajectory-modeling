# Competency-Aware Adaptive Educational Trajectory Modeling

## Research Objective
This project implements a unified computational framework for adaptive educational trajectory modeling using OULAD. The framework models learners as dynamic competency-oriented temporal states and integrates supervised prediction, latent profile discovery, uncertainty/error analysis, explainable AI, and adaptive decision rules.

## Novelty
- Dynamic competency-oriented learner state construction over temporal windows (T1-T4)
- Joint predictive modeling + latent learner profiling
- Cluster-aware uncertainty and error analysis
- Explainable adaptive decision layer combining risk, uncertainty, competency, growth, cluster profile, and SHAP drivers

## Dataset
Place these OULAD files into `adaptive_trajectory_modeling/data/raw/`:
- `studentInfo.csv`
- `studentAssessment.csv`
- `assessments.csv`
- `studentVle.csv`
- `vle.csv`
- `courses.csv`

## Project Structure
See folders under `adaptive_trajectory_modeling/` for data, source modules, notebooks, and outputs.

## Installation
```bash
pip install -r requirements.txt
```

## Run Pipeline
Recommended publication-grade run:
```bash
python run_leakage_safe_experiments.py
```

This leakage-controlled pipeline uses group-based validation by `id_student`, removes T4 from primary early prediction, fits competency scaling on train only, fits clustering on train only, and computes real uncertainty from predicted probabilities.

Legacy exploratory run:
```bash
python main.py
```
or
```bash
python run_experiments.py
```

The legacy run is retained for reproducibility of the original exploratory workflow, but its full-course metrics should not be used as the main early-intervention evidence.

## Main Outputs
- Processed datasets in `data/processed/`
  - `student_static_features.csv`
  - `student_temporal_features.csv`
  - `student_competency_states.csv`
- Tables in `outputs/tables/`
  - `strict_benchmark.csv`
  - `feature_group_comparison.csv`
  - `model_comparison_binary.csv`
  - `ablation_results.csv`
  - `early_prediction_results.csv`
  - `statistical_significance_results.csv`
  - `cluster_profile_summary.csv`
  - `uncertainty_by_cluster.csv`
  - `borderline_student_profiles.csv`
  - `feature_importance_table.csv`
  - `adaptive_decision_examples.csv`
- Figures in `outputs/figures/` (PNG + SVG where applicable)
- Saved models in `outputs/models/`
- Report in `outputs/reports/experiment_summary.md`

## Competency Score Definition
For each temporal window T1-T4:

`competency_score = 0.30 * normalized_weighted_score + 0.20 * passed_ratio + 0.20 * engagement_consistency + 0.15 * learning_efficiency + 0.15 * progression_stability`

This formula is implemented in `src/competency_features.py`.

## Paper Mapping
- Primary leakage-safe benchmark: `strict_benchmark.csv`
- Feature-group comparison: `feature_group_comparison.csv`
- Leakage-safe model comparison: `model_comparison_binary.csv`
- Leakage-safe ablation summary: `ablation_results.csv`
- Early prediction: `early_prediction_results.csv`
- Latent profile discovery: `cluster_profile_summary.csv`
- Uncertainty diagnostics: `uncertainty_by_cluster.csv`, `borderline_student_profiles.csv`
- Explainability: SHAP figures and `feature_importance_table.csv`
- Adaptive decisions: `adaptive_decision_examples.csv`
- Post-fix validation: `outputs/reports/post_fix_validation_report.md`

## Current Scientific Framing
Do not claim the previous full-course F1 near 0.95 as the main result. The publication-grade claim is:

`We evaluate competency-aware temporal learner-state modeling under leakage-controlled group-based validation and show that early risk prediction improves as temporal evidence accumulates.`
