# Research Enhancement Report

## Added analyses
- Paired t-test and Wilcoxon signed-rank tests for static vs competency and assessment vs competency comparisons.
- Fairness diagnostics by gender, age band, and highest education.
- Raw assessment versus fixed competency versus learned unsupervised competency representation comparison.
- Train-only trajectory-state clustering based on T1-T3 learner-state sequences.

## Key statistical tests
                                 comparison  metric                 test      p_value  significant   mean_a   mean_b  delta_b_minus_a
                 Static vs Fixed Competency      f1        paired_t_test 2.317037e-08         True 0.656470 0.898603         0.242133
                 Static vs Fixed Competency      f1 wilcoxon_signed_rank 6.250000e-02        False 0.656470 0.898603         0.242133
                 Static vs Fixed Competency roc_auc        paired_t_test 1.524752e-08         True 0.668983 0.957214         0.288231
                 Static vs Fixed Competency roc_auc wilcoxon_signed_rank 6.250000e-02        False 0.668983 0.957214         0.288231
                 Static vs Fixed Competency  pr_auc        paired_t_test 5.832493e-07         True 0.681927 0.968746         0.286819
                 Static vs Fixed Competency  pr_auc wilcoxon_signed_rank 6.250000e-02        False 0.681927 0.968746         0.286819
           Static vs Learned Competency PCA      f1        paired_t_test 6.489955e-07         True 0.656470 0.797733         0.141263
           Static vs Learned Competency PCA      f1 wilcoxon_signed_rank 6.250000e-02        False 0.656470 0.797733         0.141263
           Static vs Learned Competency PCA roc_auc        paired_t_test 2.180401e-07         True 0.668983 0.880918         0.211934
           Static vs Learned Competency PCA roc_auc wilcoxon_signed_rank 6.250000e-02        False 0.668983 0.880918         0.211934
           Static vs Learned Competency PCA  pr_auc        paired_t_test 9.844614e-07         True 0.681927 0.910746         0.228819
           Static vs Learned Competency PCA  pr_auc wilcoxon_signed_rank 6.250000e-02        False 0.681927 0.910746         0.228819
             Assessment vs Fixed Competency      f1        paired_t_test 8.754973e-04         True 0.913876 0.898603        -0.015273
             Assessment vs Fixed Competency      f1 wilcoxon_signed_rank 6.250000e-02        False 0.913876 0.898603        -0.015273
             Assessment vs Fixed Competency roc_auc        paired_t_test 2.379580e-04         True 0.968102 0.957214        -0.010888
             Assessment vs Fixed Competency roc_auc wilcoxon_signed_rank 6.250000e-02        False 0.968102 0.957214        -0.010888
             Assessment vs Fixed Competency  pr_auc        paired_t_test 2.559515e-03         True 0.975100 0.968746        -0.006354
             Assessment vs Fixed Competency  pr_auc wilcoxon_signed_rank 6.250000e-02        False 0.975100 0.968746        -0.006354
  Assessment vs Assessment+Fixed Competency      f1        paired_t_test 3.364629e-01        False 0.913876 0.913097        -0.000779
  Assessment vs Assessment+Fixed Competency      f1 wilcoxon_signed_rank 4.375000e-01        False 0.913876 0.913097        -0.000779
  Assessment vs Assessment+Fixed Competency roc_auc        paired_t_test 5.260472e-02        False 0.968102 0.968804         0.000702
  Assessment vs Assessment+Fixed Competency roc_auc wilcoxon_signed_rank 1.250000e-01        False 0.968102 0.968804         0.000702
  Assessment vs Assessment+Fixed Competency  pr_auc        paired_t_test 2.458438e-02         True 0.975100 0.976703         0.001603
  Assessment vs Assessment+Fixed Competency  pr_auc wilcoxon_signed_rank 6.250000e-02        False 0.975100 0.976703         0.001603
Assessment vs Assessment+Learned Competency      f1        paired_t_test 4.607871e-01        False 0.913876 0.913241        -0.000635
Assessment vs Assessment+Learned Competency      f1 wilcoxon_signed_rank 6.250000e-01        False 0.913876 0.913241        -0.000635
Assessment vs Assessment+Learned Competency roc_auc        paired_t_test 4.892391e-03         True 0.968102 0.968496         0.000394
Assessment vs Assessment+Learned Competency roc_auc wilcoxon_signed_rank 6.250000e-02        False 0.968102 0.968496         0.000394
Assessment vs Assessment+Learned Competency  pr_auc        paired_t_test 3.551532e-02         True 0.975100 0.976213         0.001113
Assessment vs Assessment+Learned Competency  pr_auc wilcoxon_signed_rank 6.250000e-02        False 0.975100 0.976213         0.001113
                     T1 proxy vs full T1-T3      f1        paired_t_test 3.772298e-05         True 0.878988 0.915399         0.036411
                     T1 proxy vs full T1-T3      f1 wilcoxon_signed_rank 6.250000e-02        False 0.878988 0.915399         0.036411
                     T1 proxy vs full T1-T3 roc_auc        paired_t_test 8.248632e-08         True 0.940025 0.970006         0.029981
                     T1 proxy vs full T1-T3 roc_auc wilcoxon_signed_rank 6.250000e-02        False 0.940025 0.970006         0.029981
                     T1 proxy vs full T1-T3  pr_auc        paired_t_test 7.255076e-07         True 0.958564 0.977966         0.019401
                     T1 proxy vs full T1-T3  pr_auc wilcoxon_signed_rank 6.250000e-02        False 0.958564 0.977966         0.019401

## Fairness gap summary
        attribute    metric      min      max      gap                       largest_gap_groups
         age_band        f1 0.909920 0.914575 0.004655                            35-55 -> 0-35
         age_band   roc_auc 0.968583 0.970776 0.002193                            0-35 -> 35-55
         age_band    recall 0.873085 0.879157 0.006071                            35-55 -> 0-35
         age_band precision 0.950000 0.952967 0.002967                            35-55 -> 0-35
           gender        f1 0.908058 0.916487 0.008429                                   F -> M
           gender   roc_auc 0.963657 0.973114 0.009457                                   F -> M
           gender    recall 0.863023 0.887787 0.024764                                   F -> M
           gender precision 0.947105 0.958052 0.010948                                   M -> F
highest_education        f1 0.895833 0.920604 0.024771    No Formal quals -> Lower Than A Level
highest_education   roc_auc 0.964444 0.970746 0.006301 No Formal quals -> A Level or Equivalent
highest_education    recall 0.860000 0.883951 0.023951    No Formal quals -> Lower Than A Level
highest_education precision 0.934783 0.960429 0.025647    No Formal quals -> Lower Than A Level

## Representation comparison
                    feature_set    model  accuracy  precision   recall       f1  roc_auc   pr_auc
         FullTemporalCompetency LightGBM  0.913724   0.949081 0.884075 0.915399 0.970006 0.977966
                     Assessment LightGBM  0.912129   0.947346 0.882746 0.913876 0.968102 0.975100
AssessmentPlusLearnedCompetency LightGBM  0.911546   0.947403 0.881509 0.913241 0.968496 0.976213
  AssessmentPlusFixedCompetency LightGBM  0.911484   0.948098 0.880628 0.913097 0.968804 0.976703
                FixedCompetency LightGBM  0.898015   0.945861 0.855895 0.898603 0.957214 0.968746
                       Activity LightGBM  0.881171   0.950276 0.817718 0.878988 0.940025 0.958564
           LearnedCompetencyPCA LightGBM  0.798760   0.849518 0.751945 0.797733 0.880918 0.910746
                         Static LightGBM  0.623999   0.634239 0.680526 0.656470 0.668983 0.681927

## Trajectory-state clusters
 trajectory_cluster_id  size  risk_rate  competency_T1  competency_T2  competency_T3  avg_clicks_T3  avg_score_T3  competency_growth_T1_T3                  trajectory_label
                     0  3555   0.419691       0.558532       0.546917       0.538343     829.321800     71.154468                -0.020189 Efficient Low-Activity Trajectory
                     1   237   0.970464       0.361398       0.363644       0.357953      27.839662      5.144630                -0.003445   Risk-Prone Declining Trajectory
                     2  1836   0.827342       0.216257       0.208492       0.208475     159.822985      2.780343                -0.007782              Irregular Trajectory
                     3   843   0.186240       0.590702       0.578058       0.572392    3490.240807     79.073248                -0.018310       Stable Improving Trajectory

## Framing correction
Assessment features are the strongest single feature group. The paper should not claim that the competency layer alone is the main source of predictive strength. The stronger claim is that competency states provide a compact, interpretable representation that remains competitive with raw assessment features and supports trajectory interpretation, clustering, uncertainty analysis, and adaptive decision rules.