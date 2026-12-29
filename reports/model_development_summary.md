# SpaceGuard — Phase 3 Model Development Summary

**Notebook:** [notebooks/04_model_development.ipynb](../notebooks/04_model_development.ipynb)  
**Reusable modules:** [src/preprocessing.py](../src/preprocessing.py), [src/model_training.py](../src/model_training.py)

> *Scope note: this academic classifier learns statistical patterns associated with existing NASA PHA catalog labels. It is not an impact-prediction system, does not estimate physical risk or impact probability, and does not replace NASA CNEOS/Sentry or ESA planetary-defence assessment.*

## 1. Experimental Design

The binary target is `is_potentially_hazardous`, with `True` as the positive PHA class. Direct target-defining variables (`minimum_orbit_intersection`, `absolute_magnitude_h`), `is_sentry`, identifiers, and catalog dates are excluded. A single group-aware `StratifiedGroupKFold` split reserves ~20% of rows as an untouched holdout test set; all training decisions use only the remaining ~80% through five-fold `StratifiedGroupKFold` on shared orbital group IDs. Because PHAs constitute only 10.57% of the catalog, recall, F1, balanced accuracy, ROC-AUC, and PR-AUC are prioritized over raw accuracy.

XGBoost was not installed, so it was not evaluated; no additional packages were installed.

### Group-aware split

| partition | samples | share_pct | unique_groups | pha_true | pha_false | pha_pct |
| --- | --- | --- | --- | --- | --- | --- |
| Train (80% target) | 18757 | 80.0000 | 18755 | 1982 | 16775 | 10.5700 |
| Holdout Test (20% target) | 4690 | 20.0000 | 4689 | 496 | 4194 | 10.5800 |

## 2. Cross-Validation Benchmark (Training Partition Only)

Every pipeline was refit inside each training fold; scaling, `log1p`, and circular encoding were therefore fitted without validation-fold information. The same five folds were reused for all models and configurations.

| configuration | model | precision_mean | recall_mean | f1_mean | balanced_accuracy_mean | roc_auc_mean | pr_auc_mean | pr_auc_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict (dummy baseline) | Dummy (Most Frequent) | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 | 0.1057 | 0.0001 |
| strict (class_weight=balanced) | Random Forest | 0.3883 | 0.8628 | 0.5356 | 0.8510 | 0.9273 | 0.5747 | 0.0341 |
| strict (class_weight=balanced) | KNN | 0.5833 | 0.2291 | 0.3289 | 0.6049 | 0.8730 | 0.4588 | 0.0208 |
| strict (class_weight=balanced) | Decision Tree | 0.3712 | 0.7921 | 0.5050 | 0.8160 | 0.8566 | 0.4512 | 0.0421 |
| strict (class_weight=balanced) | SVM (RBF) | 0.3149 | 0.9354 | 0.4712 | 0.8475 | 0.9026 | 0.4448 | 0.0183 |
| strict (class_weight=balanced) | Logistic Regression | 0.3047 | 0.8628 | 0.4504 | 0.8151 | 0.8755 | 0.3645 | 0.0218 |
| strict (unweighted) | Random Forest | 0.6952 | 0.2558 | 0.3726 | 0.6212 | 0.9277 | 0.5804 | 0.0266 |
| strict (unweighted) | SVM (RBF) | 0.6550 | 0.0681 | 0.1229 | 0.5319 | 0.8698 | 0.4576 | 0.0148 |
| strict (unweighted) | Decision Tree | 0.5121 | 0.4223 | 0.4622 | 0.6874 | 0.8594 | 0.4519 | 0.0300 |
| strict (unweighted) | Logistic Regression | 0.4687 | 0.1327 | 0.2065 | 0.5574 | 0.8704 | 0.3920 | 0.0202 |

The highest mean PR-AUC among Configuration A candidates was achieved by **Random Forest** under `strict (unweighted)` (PR-AUC `0.5804 ± 0.0266`), whereas the class-weighted **Random Forest** advanced for tuning had PR-AUC `0.5747 ± 0.0341`. Relative to the unweighted Random Forest that led PR-AUC, the weighted variant delivered recall `0.8628` vs. `0.2558` and F1 `0.5356` vs. `0.3726`; its PR-AUC deficit was only `0.0057` with essentially the same ROC-AUC (`0.9273` vs. `0.9277`). Because this academic task prioritizes PHA recall and F1 over ranking alone, the weighted model was selected for tuning and final evaluation; within the weighted models, Random Forest also had the highest mean F1 (`0.5356`). The highest weighted recall belonged to SVM (RBF) (`0.9354`), but its PR-AUC was `0.4448`, so no single metric determined the choice. The most-frequent baseline reached accuracy `0.8943` while detecting no PHAs (recall and F1 = `0.0000`), illustrating why accuracy alone is not evidence of model superiority.

## 3. Class-Imbalance Comparison

| configuration | model | precision_mean | recall_mean | f1_mean | balanced_accuracy_mean | roc_auc_mean | pr_auc_mean | pr_auc_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict (class_weight=balanced) | Random Forest | 0.3883 | 0.8628 | 0.5356 | 0.8510 | 0.9273 | 0.5747 | 0.0341 |
| strict (class_weight=balanced) | KNN | 0.5833 | 0.2291 | 0.3289 | 0.6049 | 0.8730 | 0.4588 | 0.0208 |
| strict (class_weight=balanced) | Decision Tree | 0.3712 | 0.7921 | 0.5050 | 0.8160 | 0.8566 | 0.4512 | 0.0421 |
| strict (class_weight=balanced) | SVM (RBF) | 0.3149 | 0.9354 | 0.4712 | 0.8475 | 0.9026 | 0.4448 | 0.0183 |
| strict (class_weight=balanced) | Logistic Regression | 0.3047 | 0.8628 | 0.4504 | 0.8151 | 0.8755 | 0.3645 | 0.0218 |
| strict (unweighted) | Random Forest | 0.6952 | 0.2558 | 0.3726 | 0.6212 | 0.9277 | 0.5804 | 0.0266 |
| strict (unweighted) | SVM (RBF) | 0.6550 | 0.0681 | 0.1229 | 0.5319 | 0.8698 | 0.4576 | 0.0148 |
| strict (unweighted) | Decision Tree | 0.5121 | 0.4223 | 0.4622 | 0.6874 | 0.8594 | 0.4519 | 0.0300 |
| strict (unweighted) | Logistic Regression | 0.4687 | 0.1327 | 0.2065 | 0.5574 | 0.8704 | 0.3920 | 0.0202 |

- `Decision Tree`: weighted minus unweighted PR-AUC = `-0.0007`, recall = `+0.3698`, F1 = `+0.0427`; KNN has no `class_weight` parameter and was evaluated once.
- `Logistic Regression`: weighted minus unweighted PR-AUC = `-0.0275`, recall = `+0.7301`, F1 = `+0.2438`; KNN has no `class_weight` parameter and was evaluated once.
- `Random Forest`: weighted minus unweighted PR-AUC = `-0.0057`, recall = `+0.6069`, F1 = `+0.1630`; KNN has no `class_weight` parameter and was evaluated once.
- `SVM (RBF)`: weighted minus unweighted PR-AUC = `-0.0128`, recall = `+0.8673`, F1 = `+0.3482`; KNN has no `class_weight` parameter and was evaluated once.

No SMOTE, oversampling, or undersampling was applied before splitting or to validation/test data. Future work may investigate resampling strictly inside training-fold pipelines (for example, `imblearn.pipeline.Pipeline`).

## 4. Feature Configurations and Circular Encoding

| configuration | model | precision_mean | recall_mean | f1_mean | balanced_accuracy_mean | roc_auc_mean | pr_auc_mean | pr_auc_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict | Random Forest | 0.3883 | 0.8628 | 0.5356 | 0.8510 | 0.9273 | 0.5747 | 0.0341 |
| strict | KNN | 0.5833 | 0.2291 | 0.3289 | 0.6049 | 0.8730 | 0.4588 | 0.0208 |
| strict | Decision Tree | 0.3712 | 0.7921 | 0.5050 | 0.8160 | 0.8566 | 0.4512 | 0.0421 |
| strict_circular_sincos | Random Forest | 0.4354 | 0.8769 | 0.5818 | 0.8711 | 0.9408 | 0.6275 | 0.0312 |
| strict_circular_sincos | KNN | 0.5927 | 0.2154 | 0.3157 | 0.5989 | 0.8785 | 0.4642 | 0.0252 |
| strict_circular_sincos | Decision Tree | 0.3984 | 0.8219 | 0.5363 | 0.8372 | 0.8713 | 0.4625 | 0.0336 |
| diameter | Random Forest | 0.4628 | 0.9627 | 0.6250 | 0.9152 | 0.9668 | 0.7664 | 0.0327 |
| diameter | Decision Tree | 0.5540 | 0.9188 | 0.6903 | 0.9152 | 0.9465 | 0.7203 | 0.0342 |
| diameter | KNN | 0.6434 | 0.2553 | 0.3654 | 0.6192 | 0.8917 | 0.5198 | 0.0148 |
| strict_no_approach | Random Forest | 0.3758 | 0.8774 | 0.5262 | 0.8526 | 0.9261 | 0.5790 | 0.0295 |
| strict_no_approach | KNN | 0.5750 | 0.2502 | 0.3485 | 0.6142 | 0.8790 | 0.4735 | 0.0221 |
| strict_no_approach | Decision Tree | 0.4046 | 0.8436 | 0.5465 | 0.8479 | 0.8804 | 0.4663 | 0.0402 |
| strict_no_uncertainty | Random Forest | 0.3269 | 0.6448 | 0.4338 | 0.7440 | 0.8499 | 0.4111 | 0.0229 |
| strict_no_uncertainty | KNN | 0.4563 | 0.0888 | 0.1486 | 0.5381 | 0.7721 | 0.3150 | 0.0175 |
| strict_no_uncertainty | Decision Tree | 0.2444 | 0.6817 | 0.3594 | 0.7159 | 0.7623 | 0.2769 | 0.0110 |
| strict_no_approach_no_uncertainty | Random Forest | 0.3095 | 0.6640 | 0.4221 | 0.7444 | 0.8419 | 0.3934 | 0.0119 |
| strict_no_approach_no_uncertainty | KNN | 0.5336 | 0.1070 | 0.1777 | 0.5479 | 0.7648 | 0.3194 | 0.0176 |
| strict_no_approach_no_uncertainty | Decision Tree | 0.2390 | 0.6680 | 0.3517 | 0.7074 | 0.7546 | 0.2724 | 0.0192 |

- **diameter** (potentially target-proxy-contaminated diameter): best PR-AUC `0.7664` vs. strict `0.5747` (`+0.1917`), F1 `0.6250` vs. `0.5356` (`+0.0894`).
- **strict_no_approach** (event-specific close-approach removal): best PR-AUC `0.5790` vs. strict `0.5747` (`+0.0043`), F1 `0.5262` vs. `0.5356` (`-0.0093`).
- **strict_no_uncertainty** (follow-up-bias-associated metadata removal): best PR-AUC `0.4111` vs. strict `0.5747` (`-0.1635`), F1 `0.4338` vs. `0.5356` (`-0.1018`).
- **strict_no_approach_no_uncertainty** (close-approach and observational-metadata removal): best PR-AUC `0.3934` vs. strict `0.5747` (`-0.1812`), F1 `0.4221` vs. `0.5356` (`-0.1135`).
- **strict_circular_sincos** (sine/cosine angular encoding): best PR-AUC `0.6275` vs. strict `0.5747` (`+0.0529`), F1 `0.5818` vs. `0.5356` (`+0.0462`).

`strict_circular_sincos` Random Forest achieved PR-AUC `0.6275` and F1 `0.5818` in training cross-validation only. This experiment was not evaluated on the final holdout test set, so its generalization performance remains unconfirmed.

Configuration B (`diameter`) must be treated as a potentially target-proxy-contaminated experiment rather than a leakage-free configuration: `diameter_km_min` is deterministically derived from `absolute_magnitude_h`, which jointly defines the PHA label. Its elevated metrics are therefore not evidence of a deployable leakage-resistant model. Close-approach variables are event-specific measurements of one cataloged encounter rather than invariant asteroid properties, and `orbit_uncertainty` may reflect observational follow-up/tracking effort and catalog bias, so its association with PHA status must be interpreted cautiously.

## 5. Hyperparameter Optimization

The two class-weighted Configuration A models with the highest training-CV mean PR-AUC were tuned on training data only with group-aware five-fold CV, using `average_precision` (PR-AUC) as the selection metric because it emphasizes minority-class ranking and is not dominated by true negatives. Class-weighted Random Forest was preferred over the marginally higher-PR-AUC unweighted variant because its recall and F1 were substantially better, as documented in Section 2.

| model | untuned_cv_pr_auc | tuned_cv_pr_auc | best_params |
| --- | --- | --- | --- |
| Random Forest | 0.5747 | 0.6194 | {'classifier__n_estimators': 350, 'classifier__min_samples_leaf': 2, 'classifier__max_features': 0.6, 'classifier__max_depth': None} |
| KNN | 0.4588 | 0.4820 | {'classifier__n_neighbors': 21, 'classifier__weights': 'distance'} |

Selected model: **Random Forest** with best CV PR-AUC `0.6194` and parameters `{'classifier__n_estimators': 350, 'classifier__min_samples_leaf': 2, 'classifier__max_features': 0.6, 'classifier__max_depth': None}`.

Final candidates were restricted to the pre-specified primary leakage-resistant configuration. Exploratory ablations, including circular encoding, remain training-only evidence so that final selection is not driven by multiple comparisons and saved artifacts share one feature contract.

## 6. Final Holdout Evaluation

Selected models were fitted on the complete training partition and evaluated **once** on the untouched holdout partition at the default decision threshold. No holdout result was used to revise hyperparameters, features, or thresholds.

| configuration | model | accuracy | balanced_accuracy | precision | recall | f1 | roc_auc | pr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict | Random Forest (Tuned) | 0.8996 | 0.8461 | 0.5167 | 0.7782 | 0.6211 | 0.9402 | 0.6337 |
| strict | Random Forest (Untuned) | 0.8441 | 0.8640 | 0.3948 | 0.8891 | 0.5468 | 0.9296 | 0.5730 |
| strict | KNN (Tuned) | 0.9028 | 0.5777 | 0.6613 | 0.1653 | 0.2645 | 0.8946 | 0.4889 |
| strict | KNN (Untuned) | 0.9023 | 0.5970 | 0.6118 | 0.2097 | 0.3123 | 0.8762 | 0.4710 |
| strict | Dummy (Most Frequent) | 0.8942 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1058 |

The selected **Random Forest (Tuned)** achieved holdout PR-AUC `0.6337`, recall `0.7782`, F1 `0.6211`, and accuracy `0.8996` versus dummy baseline PR-AUC `0.1058`, recall `0.0000`, F1 `0.0000`, and accuracy `0.8942`.

Accuracy was not used alone to claim superiority: KNN (Tuned) had the highest holdout accuracy (`0.9028`) but recall `0.1653` and PR-AUC `0.4889`, whereas the selected model detected PHA cases with recall `0.7782` and PR-AUC `0.6337`. The dummy baseline's near-majority accuracy produced zero PHA detections.

## 7. Reproducibility and Leakage Verification

| check | result |
| --- | --- |
| Split file reproduces train/test indices | PASS |
| No group overlap between train and test | PASS |
| All configurations share orbital group IDs | PASS |
| No forbidden predictors in any configuration | PASS |
| Target unchanged in every configuration | PASS |
| No group overlap across CV folds | PASS |
| CV folds cover each training row exactly once | PASS |
| Identical CV folds across all experiments | PASS |
| Preprocessing fitted within training folds | PASS |
| No resampling of training/validation/test partitions | PASS |
| Model artifacts load successfully | PASS |

## 8. Post-Execution Reporting Corrections

A genuine reporting-generation bug was found in `model_comparison.csv`: **Random Forest**, **KNN**, **Decision Tree** appeared both as `strict (class_weight=balanced)` and as `strict` with bit-identical cross-validation metrics. The ablation loop re-evaluated the primary weighted strict configuration to obtain a comparison baseline, and the comparison CSV concatenated both views without deduplication.

The three `strict` alias rows were removed from `model_comparison.csv`, and the dummy baseline row was relabeled `strict (dummy baseline)` to avoid confusing it with the removed alias. The `strict` rows retained in the Section 4 ablation table are an intentional baseline label for the same weighted strict measurements, not separate experiments.

No fold measurement, split assignment, holdout result, or fitted artifact was changed. `cross_validation_results.csv`, `test_evaluation.csv`, and all model artifacts remain byte-identical to the executed run; corrected figures were replotted only from saved training-CV comparison data.

No models were retrained, no thresholds were tuned, and the holdout partition was not used for any new experiment during this correction.

## 9. Limitations

- Results are conditional on one group-aware outer split and `random_state=42`; a different split may yield different estimates.
- PR-AUC depends on the 10.57% positive prevalence and does not by itself establish calibration or an operational decision threshold.
- The holdout partition is a single catalog snapshot; temporal drift, observational selection effects, and label noise (47 boundary discrepancies documented in Phase 2) remain possible.
- SVM scores are decision-function values rather than calibrated probabilities; PR-AUC and ROC-AUC use ranking only.
- The circular-encoding improvement observed in training CV was not promoted to the holdout evaluation and therefore remains unconfirmed.
- Predictive skill on NASA's existing labels is distinct from scientific hazard characterization or planetary-defence operations.
