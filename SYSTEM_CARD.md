# System card — CO₂Watch
**Purpose:** Educational one-week direction classification for historical Mauna Loa atmospheric CO₂; users are students and exploratory analysts. Predicts increase, not concentration or causal effects.

**Coverage:** Single station, historical weekly readings, 59 missing observations. Missing targets are excluded; results describe observed adjacent weeks, not all calendar weeks. Seasonal and long-term shifts limit transfer. Random forest probabilities are not calibrated.

**Evaluation:** Chronological train/validation/test with boundary purge; preprocessing fitted on train only. Validation balanced accuracy selects threshold 0.30. Frozen test accuracy 69.29%, F1 75.98%, ROC-AUC 0.729. Compare against majority baseline in experiment log. Subgroup errors by season are shown with counts in decision lab; small groups and missing weeks can distort comparisons. High recall comes at the expense of false alarms.

**Monitoring:** Review weekly input missingness (alert above 10% over 52 weeks), concentrations outside training range, and seasonal error rates. When labels arrive, review rolling 52-week balanced accuracy; investigate below 0.60. Revalidate chronologically before updating model. These are proposed triggers, not deployed monitoring.

**Ethics and refusal:** Avoid implying global representativeness or causal attribution. Refuse use for regulatory emissions compliance, health decisions, or current operational climate forecasts. Historical educational use only.
