# Experiment Summary

- Dataset size: 32593 student-course records
- Unique students: 28785
- Class distribution: {'Pass': 12361, 'Withdrawn': 10156, 'Fail': 7052, 'Distinction': 3024}
- Feature groups: static=11, temporal=79, competency=25
- Best binary setting/model: S4 / LightGBM
- Best binary F1: 0.9499
- Ablation conclusion: progressively adding temporal, competency, and latent profile features improves predictive quality.
- Early prediction conclusion: performance rises from T1 to T4 as additional trajectory evidence is observed.
- Cluster interpretation: profiles reveal stable high performers, declining risk trajectories, efficient low-activity students, and irregular learners.
- Uncertainty/error conclusion: error concentration and uncertainty vary across latent profiles, helping identify borderline trajectories.
- Adaptive decision layer: rules map risk, uncertainty, competency status, and growth into explainable interventions.
