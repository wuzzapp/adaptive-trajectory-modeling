# Competency Scaling Audit

Competency components are now normalized after the group-based train/test split.
For every component, min/max statistics are fitted on the training subset only and then applied to the test subset.
No preprocessing object receives test rows before fitting.

Components audited: 15
Any test_seen_during_fit=True: False

Detailed component-level statistics are saved in `outputs/tables/competency_scaling_audit.csv`.