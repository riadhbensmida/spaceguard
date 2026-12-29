# SpaceGuard — Phase 4 Model Evaluation, Interpretability & Robustness Summary

**Notebook:** [notebooks/05_model_evaluation.ipynb](../notebooks/05_model_evaluation.ipynb)  
**Reusable module:** [src/model_evaluation.py](../src/model_evaluation.py)  
**Selected model:** tuned Random Forest, strict configuration

> *Scope note: this phase evaluates a classifier of NASA's existing PHA catalog labels. It does not predict asteroid impact probability, physical hazard, or operational risk, and it does not replace NASA CNEOS/Sentry or ESA planetary-defence assessment.*

## 1. Scope and Constraints

The saved Phase 3 Random Forest pipeline was loaded and used unchanged. No Phase 3 artifact, original dataset, processed dataset, or group-aware split was modified. The holdout partition was used only for final evaluation and post-hoc interpretation; it was not used for threshold selection, hyperparameter tuning, feature selection, or calibration fitting. The original default-threshold holdout metrics remain untouched.

Selected holdout metrics from the Phase 3 artifact: PR-AUC `0.6337`, recall `0.7782`, F1 `0.6211`, accuracy `0.8996`, and ROC-AUC `0.9402`.

## 2. Feature Importance and Explainability

### 2.1 Global importance

Random Forest native impurity importance ranks `orbit_uncertainty` 1 of 14 (`0.3265`). Holdout permutation importance, measured as PR-AUC loss, ranks it 1 of 14 (`0.3757 ± 0.0137`). The top native features are:

| rank | feature | native_importance |
| --- | --- | --- |
| 1 | orbit_uncertainty | 0.3265 |
| 2 | perihelion_distance | 0.1873 |
| 3 | eccentricity | 0.0837 |
| 4 | perihelion_argument | 0.0654 |
| 5 | inclination | 0.0630 |
| 6 | velocity_kps | 0.0502 |
| 7 | miss_distance_astronomical | 0.0470 |
| 8 | aphelion_distance | 0.0369 |
| 9 | ascending_node_longitude | 0.0328 |
| 10 | mean_anomaly | 0.0313 |

The top holdout-permutation features are:

| rank | feature | permutation_importance_mean | permutation_importance_std |
| --- | --- | --- | --- |
| 1 | orbit_uncertainty | 0.3757 | 0.0137 |
| 2 | perihelion_distance | 0.2138 | 0.0124 |
| 3 | miss_distance_astronomical | 0.1303 | 0.0162 |
| 4 | inclination | 0.1293 | 0.0139 |
| 5 | perihelion_argument | 0.1093 | 0.0073 |
| 6 | eccentricity | 0.0834 | 0.0120 |
| 7 | velocity_kps | 0.0648 | 0.0091 |
| 8 | aphelion_distance | 0.0323 | 0.0095 |
| 9 | ascending_node_longitude | 0.0126 | 0.0052 |
| 10 | jupiter_tisserand_invariant | 0.0106 | 0.0058 |

### 2.2 Individual prediction explanations

Because `shap` is not installed (no package was installed for this phase), this phase uses local permutation sensitivity: each selected holdout row is compared with repeated marginal replacements of one feature drawn from the holdout distribution. A positive delta means the original feature value raised the model's PHA probability relative to that random replacement. This is an associational, model-specific explanation, not a SHAP attribution and not a causal effect. Marginal replacement can create unrealistic combinations of correlated orbital features and observational metadata, so these deltas should not be interpreted as physically valid interventions.

## 3. Observational Metadata and Interpretation

`orbit_uncertainty` has training Spearman correlation `-0.3208` with the PHA label. Phase 2 and Phase 3 documented its lower values among PHAs and interpreted this as likely observational follow-up/tracking effort rather than intrinsic hazard physics. Phase 3's `strict_no_uncertainty` ablation reduced mean training-CV PR-AUC from `0.5747` to `0.4111`, indicating that the saved model's performance depends materially on this metadata. This does not establish causation: observational selection can make well-observed objects more likely to receive a PHA label and more likely to have low orbit uncertainty.

Feature importance is model- and metric-dependent; correlation is a marginal statistical association; causality would require an intervention or causal design absent here. Native importance reflects splits chosen by this fitted forest; permutation importance reflects holdout PR-AUC dependence on each feature; neither isolates a physical mechanism.

## 4. Holdout Error Analysis

The confusion matrix uses the original saved model at the default threshold. Counts are reported as percentages of all 4,690 holdout rows and of the relevant true class.

| outcome | count | pct_of_holdout | pct_of_true_class |
| --- | --- | --- | --- |
| True Positive (TP) | 386 | 8.2303 | 77.8226 |
| False Positive (FP) | 361 | 7.6972 | 8.6075 |
| False Negative (FN) | 110 | 2.3454 | 22.1774 |
| True Negative (TN) | 3833 | 81.7271 | 91.3925 |

Confusion matrix (rows = true, columns = predicted; order = Non-PHA, PHA): `[[3833, 361], [110, 386]]`.

The largest standardized mean differences between error groups and correct predictions were observed for:

| feature | Correct_mean | False Positive_mean | False Negative_mean | smd_false_positive | smd_false_negative |
| --- | --- | --- | --- | --- | --- |
| orbit_uncertainty | 4.1939 | 0.7479 | 1.7364 | -1.1423 | -0.8146 |
| eccentricity | 0.3829 | 0.5145 | 0.4524 | 0.7413 | 0.3918 |
| perihelion_distance | 0.8972 | 0.7792 | 0.7636 | -0.5194 | -0.5882 |
| velocity_kps | 13.8554 | 17.5177 | 17.7663 | 0.5163 | 0.5513 |
| inclination | 11.8661 | 13.3496 | 16.9153 | 0.1496 | 0.5093 |
| aphelion_distance | 2.2200 | 2.6748 | 2.3859 | 0.4481 | 0.1635 |
| miss_distance_astronomical | 0.2532 | 0.1941 | 0.2377 | -0.4118 | -0.1079 |
| jupiter_tisserand_invariant | 4.6830 | 4.2882 | 4.6945 | -0.3406 | 0.0099 |

These descriptive differences may reflect catalog, observation, or threshold effects. They were not used to modify the model, features, labels, or threshold.

## 5. Decision Threshold Analysis (Training-Only OOF)

Phase 3 did not persist per-row OOF predictions, so this phase reconstructed them with temporary clones of the saved pipeline on the exact Phase 3 training rows and the same `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. The saved model artifact was never refit or overwritten. The pooled reconstructed OOF PR-AUC, computed after concatenating all `18757` OOF predictions, is `0.6170`. Phase 3 reports a mean fold PR-AUC of `0.6194`. These values are close but not identical because they aggregate the same kind of prediction differently: PR-AUC is nonlinear, so the pooled score over all predictions is not the arithmetic mean of the five fold-level scores. No exact numerical match is claimed.

| threshold | precision | recall | f1 | balanced_accuracy | false_positive | false_negative | is_experimental_operating_point |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 0.2886 | 0.9828 | 0.4462 | 0.8483 | 4802 | 34 | False |
| 0.2000 | 0.3345 | 0.9591 | 0.4960 | 0.8668 | 3782 | 81 | False |
| 0.3000 | 0.3834 | 0.9173 | 0.5407 | 0.8715 | 2924 | 164 | False |
| 0.4000 | 0.4485 | 0.8522 | 0.5877 | 0.8642 | 2077 | 293 | True |
| 0.5000 | 0.5164 | 0.7316 | 0.6054 | 0.8253 | 1358 | 532 | False |
| 0.6000 | 0.5905 | 0.5858 | 0.5881 | 0.7689 | 805 | 821 | False |
| 0.7000 | 0.6536 | 0.4122 | 0.5056 | 0.6932 | 433 | 1165 | False |
| 0.8000 | 0.7276 | 0.2250 | 0.3437 | 0.6075 | 167 | 1536 | False |
| 0.9000 | 0.8308 | 0.0817 | 0.1488 | 0.5399 | 33 | 1820 | False |

Default `0.50`: precision `0.5164`, recall `0.7316`, F1 `0.6054`, balanced accuracy `0.8253`. Experimental operating point `0.40`: precision `0.4485`, recall `0.8522`, F1 `0.5877`, balanced accuracy `0.8642`. The experimental point was selected on training OOF only as the highest-recall threshold within `0.02` F1 of the maximum OOF F1; this accepts a small ranking-loss trade to reduce false negatives. Lowering the threshold generally converts false negatives into false positives; raising it does the reverse. The recommended value is not an official NASA hazard threshold, and the holdout evaluation was not recomputed at this value.

## 6. Probability Calibration

Calibration used only training rows. Evaluation used nested group-aware cross-fitting: five outer folds were split by `orbital_group_id`; within each outer-training partition, inner group-aware folds produced training-only OOF scores. Sigmoid and isotonic calibrators were fitted only on those inner OOF scores, while a fresh clone with the saved Random Forest configuration was fitted on the full outer-training partition and scored the held-out outer fold. Every reported calibration prediction is therefore out-of-fold for both the base-model score and the calibrator fit. No holdout row entered calibration fitting or validation.

| method | n_rows | n_bins | brier_score | brier_skill_score | mean_predicted_probability | observed_positive_rate | mean_absolute_calibration_gap | expected_calibration_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prevalence baseline (outer-train) | 18757 | 1 | 0.0945 | 0.0000 | 0.1057 | 0.1057 | nan | 0.0000 |
| Uncalibrated RF OOF | 18757 | 10 | 0.0688 | 0.2715 | 0.1714 | 0.1057 | 0.1498 | 0.0658 |
| Sigmoid calibration (nested group-cross-fitted) | 18757 | 10 | 0.0582 | 0.3841 | 0.1057 | 0.1057 | 0.0492 | 0.0134 |
| Isotonic calibration (nested group-cross-fitted) | 18757 | 10 | 0.0579 | 0.3878 | 0.1051 | 0.1057 | 0.0248 | 0.0053 |

Metrics are defined as follows. The Brier score is the mean squared difference between a predicted PHA probability and the observed 0/1 label; lower is better. The Brier skill score is `1 - Brier(method) / Brier(reference)`, using a prevalence baseline fitted on the outer-training partition as the reference; zero equals that baseline and positive values indicate improvement. The expected calibration error (ECE) sums, over ten equal-width probability bins, each non-empty bin's share of rows times the absolute gap between its mean predicted probability and observed PHA fraction. The mean absolute calibration gap is the unweighted mean absolute gap across non-empty bins produced by `calibration_curve`; unlike ECE it does not weight bins by sample count, so sparse bins can influence it more strongly. It is not defined for the one-bin prevalence baseline.

Nested-validation Brier scores are `0.0688` for uncalibrated RF, `0.0582` for sigmoid, and `0.0579` for isotonic. Corresponding ECE values are `0.0658`, `0.0134`, and `0.0053`. Observed PHA fraction in the nested validation predictions is `0.1057`. These are descriptive comparisons on one nested partition; repeated outer-split variance was not estimated, and no general superiority claim for isotonic over sigmoid is made. Calibrators were evaluated only; no calibrated model artifact was applied to or saved over the original Random Forest.

## 7. Robustness and Limitations

### 7.1 Group-aware fold stability

| metric | mean | std | min | max | range |
| --- | --- | --- | --- | --- | --- |
| pr_auc | 0.6194 | 0.0358 | 0.5847 | 0.6582 | 0.0735 |
| roc_auc | 0.9373 | 0.0090 | 0.9266 | 0.9476 | 0.0210 |
| recall | 0.7316 | 0.0299 | 0.6927 | 0.7727 | 0.0800 |
| f1 | 0.6055 | 0.0244 | 0.5682 | 0.6362 | 0.0680 |
| balanced_accuracy | 0.8253 | 0.0166 | 0.8022 | 0.8476 | 0.0454 |

These five folds are the existing Phase 3 group-aware partition. Full retraining across additional random outer splits was not performed because Phase 4 must not retrain the selected model; multi-seed retraining robustness remains an explicit limitation.

### 7.2 Catalog bias and label noise

Recomputing the Phase 2 rule audit on the raw catalog gives `47` boundary discrepancies among `23447` rows (`29` true-label/rule-false and `18` false-label/rule-true). Labels were left unchanged. Pre-existing re-designation duplicates, single-encounter close-approach features, follow-up-dependent uncertainty codes, and the static catalog snapshot all limit generalization. Performance on existing NASA labels is not scientific hazard assessment.

## 8. Verification

| check | result |
| --- | --- |
| Train row count matches artifact metadata | PASS |
| Holdout row count matches artifact metadata | PASS |
| Saved group IDs match recomputed orbital groups | PASS |
| Train and holdout groups are disjoint | PASS |
| Train and holdout rows cover all records exactly once | PASS |
| CV folds cover each training row exactly once | PASS |
| No group overlap between CV train and validation rows | PASS |
| Pooled OOF PR-AUC is close to mean fold PR-AUC (different aggregations) | PASS |
| Outer calibration folds are group-disjoint | PASS |
| Outer calibration folds cover training rows exactly once | PASS |
| Inner folds are group-disjoint within outer-training partitions | PASS |
| Inner OOF covers each outer-training row exactly once | PASS |
| Outer-validation rows excluded from base-model fitting | PASS |
| Outer-validation labels excluded from calibrator fitting | PASS |
| Calibrators fitted only on inner OOF from outer-training rows | PASS |
| No holdout rows enter calibration fitting or validation | PASS |
| All Phase 3 artifacts retained original SHA-256 hashes | PASS |

Generated figures:

- `reports/figures/phase4_global_feature_importance.png`
- `reports/figures/phase4_holdout_confusion_matrix.png`
- `reports/figures/phase4_error_feature_distributions.png`
- `reports/figures/phase4_local_explanations.png`
- `reports/figures/phase4_orbit_uncertainty.png`
- `reports/figures/phase4_training_oof_pr_curve.png`
- `reports/figures/phase4_reliability_diagram.png`

No deployment or application development was started in Phase 4.
