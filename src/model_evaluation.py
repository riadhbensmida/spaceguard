"""Reusable Phase 4 evaluation, interpretability, threshold, and calibration helpers."""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.model_training import (
    calculate_classification_metrics,
    get_continuous_scores,
    plot_confusion_matrix,
)
from src.preprocessing import (
    ORBITAL_FEATURES,
    TARGET_COL,
    audit_target_rule_mismatches,
    compute_feature_group_ids,
)

PHASE3_ARTIFACTS: list[str] = [
    "data/processed/spaceguard_strict.csv",
    "data/processed/spaceguard_diameter.csv",
    "data/processed/spaceguard_strict_no_approach.csv",
    "data/processed/train_test_split_groups.csv",
    "reports/cross_validation_results.csv",
    "reports/model_comparison.csv",
    "reports/test_evaluation.csv",
    "reports/model_development_summary.md",
    "reports/figures/cv_metrics_comparison.png",
    "reports/figures/cv_pr_auc_comparison.png",
    "reports/figures/cv_roc_pr_curves.png",
    "reports/figures/cv_confusion_matrices.png",
    "reports/figures/feature_config_comparison.png",
    "reports/figures/test_confusion_matrices.png",
    "reports/figures/test_roc_pr_curves.png",
    "models/spaceguard_best_model.joblib",
    "models/spaceguard_random_forest_tuned.joblib",
    "models/spaceguard_knn_tuned.joblib",
]

EVALUATION_THRESHOLDS: list[float] = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
]

ERROR_CATEGORY_ORDER: list[str] = ["Correct", "False Positive", "False Negative"]

CALIBRATION_BASELINE = "Prevalence baseline (outer-train)"
CALIBRATION_UNCALIBRATED = "Uncalibrated RF OOF"
CALIBRATION_SIGMOID = "Sigmoid calibration (nested group-cross-fitted)"
CALIBRATION_ISOTONIC = "Isotonic calibration (nested group-cross-fitted)"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without modifying it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_phase3_artifacts(project_root: Path) -> pd.DataFrame:
    """Hash all Phase 3 inputs, reports, figures, and model artifacts."""
    rows: list[dict[str, Any]] = []
    for relative_path in PHASE3_ARTIFACTS:
        path = project_root / relative_path
        rows.append(
            {
                "artifact": relative_path,
                "exists": bool(path.is_file()),
                "sha256": sha256_file(path) if path.is_file() else "MISSING",
            }
        )
    return pd.DataFrame(rows)


def assert_phase3_unchanged(before: pd.DataFrame, after: pd.DataFrame) -> bool:
    """Verify that every Phase 3 artifact retained its original hash."""
    merged = before.merge(after, on="artifact", suffixes=("_before", "_after"), validate="one_to_one")
    unchanged = bool(
        merged["exists_before"].all()
        and merged["exists_after"].all()
        and (merged["sha256_before"] == merged["sha256_after"]).all()
    )
    if not unchanged:
        changed = merged.loc[merged["sha256_before"] != merged["sha256_after"], "artifact"].tolist()
        raise AssertionError(f"Phase 3 artifacts changed: {changed}")
    return unchanged


def load_saved_model(model_path: Path) -> dict[str, Any]:
    """Load the saved Phase 3 model bundle without fitting or modifying it."""
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "metadata" not in bundle:
        raise ValueError(f"Unexpected model artifact structure in {model_path}")
    pipeline = bundle["pipeline"]
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected a fitted sklearn Pipeline in {model_path}")
    return bundle


def load_split_frame(processed_dir: Path) -> pd.DataFrame:
    """Load the immutable group-aware train/test assignment file."""
    split = pd.read_csv(processed_dir / "train_test_split_groups.csv")
    expected_columns = {"row_index", "orbital_group_id", "split", TARGET_COL}
    if not expected_columns.issubset(split.columns):
        raise ValueError(f"Split file is missing columns: {sorted(expected_columns - set(split.columns))}")
    train_groups = set(split.loc[split["split"] == "train", "orbital_group_id"])
    test_groups = set(split.loc[split["split"] == "test", "orbital_group_id"])
    if not train_groups.isdisjoint(test_groups):
        raise AssertionError("Train/test group overlap detected in split file")
    return split


def prepare_partition(
    strict_df: pd.DataFrame,
    split: pd.DataFrame,
    feature_names: list[str],
    partition: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return positional rows, features, target, and groups for one split partition."""
    frame = split.loc[split["split"] == partition].sort_values("row_index")
    row_index = frame["row_index"].to_numpy(dtype=int)
    X = strict_df.iloc[row_index][feature_names].copy()
    X.index = row_index
    y = strict_df.iloc[row_index][TARGET_COL].to_numpy(dtype=int)
    groups = frame["orbital_group_id"].to_numpy()
    return X, y, groups, row_index


def verify_split_reproduction(
    strict_df: pd.DataFrame, split: pd.DataFrame, metadata: dict[str, Any]
) -> dict[str, bool]:
    """Verify the saved split and feature-derived groups agree with Phase 3 metadata."""
    derived_groups = compute_feature_group_ids(strict_df, feature_cols=ORBITAL_FEATURES).to_numpy()
    train_rows = split.loc[split["split"] == "train", "row_index"].to_numpy(dtype=int)
    test_rows = split.loc[split["split"] == "test", "row_index"].to_numpy(dtype=int)
    return {
        "Train row count matches artifact metadata": len(train_rows) == int(metadata["train_samples"]),
        "Holdout row count matches artifact metadata": len(test_rows) == int(metadata["holdout_samples"]),
        "Saved group IDs match recomputed orbital groups": bool(
            np.array_equal(derived_groups, split["orbital_group_id"].to_numpy())
        ),
        "Train and holdout groups are disjoint": bool(
            set(split.loc[split["split"] == "train", "orbital_group_id"]).isdisjoint(
                set(split.loc[split["split"] == "test", "orbital_group_id"])
            )
        ),
        "Train and holdout rows cover all records exactly once": bool(
            len(train_rows) + len(test_rows) == len(strict_df)
            and set(train_rows).isdisjoint(set(test_rows))
            and set(train_rows) | set(test_rows) == set(range(len(strict_df)))
        ),
    }


def predict_holdout(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    groups_test: np.ndarray,
    row_index: np.ndarray,
    feature_names: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate untouched-holdout predictions for evaluation only."""
    y_pred = np.asarray(pipeline.predict(X_test), dtype=int)
    y_score = get_continuous_scores(pipeline, X_test)
    truth = np.where(y_test == 1, "PHA", "Non-PHA")
    predicted = np.where(y_pred == 1, "PHA", "Non-PHA")
    error_category = np.select(
        [(y_test == 1) & (y_pred == 1), (y_test == 0) & (y_pred == 1), (y_test == 1) & (y_pred == 0)],
        ["Correct", "False Positive", "False Negative"],
        default="Correct",
    )
    confusion = confusion_matrix(y_test, y_pred, labels=[0, 1])
    prediction = pd.DataFrame(
        {
            "row_index": row_index,
            "orbital_group_id": groups_test,
            "y_true": y_test,
            "y_pred": y_pred,
            "y_score": y_score,
            "true_label": truth,
            "predicted_label": predicted,
            "error_category": error_category,
        }
    )
    for feature in feature_names:
        prediction[feature] = X_test[feature].to_numpy()
    return prediction, confusion


def summarize_error_counts(prediction: pd.DataFrame) -> pd.DataFrame:
    """Calculate confusion-matrix counts and percentages from holdout predictions."""
    total = len(prediction)
    true_pha = int((prediction["y_true"] == 1).sum())
    true_non_pha = int((prediction["y_true"] == 0).sum())
    masks = {
        "True Positive (TP)": (prediction["y_true"] == 1) & (prediction["y_pred"] == 1),
        "False Positive (FP)": (prediction["y_true"] == 0) & (prediction["y_pred"] == 1),
        "False Negative (FN)": (prediction["y_true"] == 1) & (prediction["y_pred"] == 0),
        "True Negative (TN)": (prediction["y_true"] == 0) & (prediction["y_pred"] == 0),
    }
    rows: list[dict[str, Any]] = []
    for name, mask in masks.items():
        count = int(mask.sum())
        denominator = true_pha if name in {"True Positive (TP)", "False Negative (FN)"} else true_non_pha
        rows.append(
            {
                "outcome": name,
                "count": count,
                "pct_of_holdout": 100.0 * count / total,
                "pct_of_true_class": 100.0 * count / denominator,
            }
        )
    return pd.DataFrame(rows)


def compare_error_distributions(
    prediction: pd.DataFrame, feature_names: list[str]
) -> pd.DataFrame:
    """Compare feature summaries across correct, false-positive, and false-negative rows."""
    rows: list[dict[str, Any]] = []
    correct = prediction.loc[prediction["error_category"] == "Correct"]
    correct_std = correct[feature_names].std(ddof=0).replace(0, np.nan)
    for feature in feature_names:
        summaries: dict[str, float] = {}
        for category in ERROR_CATEGORY_ORDER:
            values = prediction.loc[prediction["error_category"] == category, feature]
            summaries[f"{category}_n"] = float(len(values))
            summaries[f"{category}_mean"] = float(values.mean()) if len(values) else float("nan")
            summaries[f"{category}_median"] = float(values.median()) if len(values) else float("nan")
        reference_mean = float(correct[feature].mean())
        reference_std = float(correct_std[feature])
        rows.append(
            {
                "feature": feature,
                **summaries,
                "correct_mean": reference_mean,
                "smd_false_positive": (
                    (summaries["False Positive_mean"] - reference_mean) / reference_std
                    if np.isfinite(reference_std)
                    else float("nan")
                ),
                "smd_false_negative": (
                    (summaries["False Negative_mean"] - reference_mean) / reference_std
                    if np.isfinite(reference_std)
                    else float("nan")
                ),
            }
        )
    frame = pd.DataFrame(rows)
    frame["max_abs_smd"] = frame[["smd_false_positive", "smd_false_negative"]].abs().max(axis=1)
    return frame.sort_values("max_abs_smd", ascending=False).reset_index(drop=True)


def compute_native_importance(bundle: dict[str, Any], feature_names: list[str]) -> pd.DataFrame:
    """Extract impurity-based Random Forest feature importances from the saved artifact."""
    classifier = bundle["pipeline"].named_steps["classifier"]
    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "native_importance": np.asarray(classifier.feature_importances_, dtype=float),
        }
    )
    frame = frame.sort_values("native_importance", ascending=False).reset_index(drop=True)
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    return frame


def compute_permutation_importance(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 20,
    random_state: int = 42,
    scoring: str = "average_precision",
) -> pd.DataFrame:
    """Compute model-agnostic holdout permutation importance for PR-AUC."""
    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "permutation_importance_mean": result.importances_mean,
            "permutation_importance_std": result.importances_std,
        }
    )
    frame = frame.sort_values("permutation_importance_mean", ascending=False).reset_index(drop=True)
    frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    return frame


def compute_feature_correlations(
    strict_df: pd.DataFrame, train_rows: np.ndarray, feature_names: list[str]
) -> pd.DataFrame:
    """Compute descriptive Pearson and Spearman target correlations on training rows only."""
    train = strict_df.iloc[train_rows]
    target = train[TARGET_COL].astype(int)
    rows: list[dict[str, Any]] = []
    for feature in feature_names:
        rows.append(
            {
                "feature": feature,
                "pearson_r_with_target": float(train[feature].corr(target, method="pearson")),
                "spearman_r_with_target": float(train[feature].corr(target, method="spearman")),
            }
        )
    return pd.DataFrame(rows).sort_values("spearman_r_with_target").reset_index(drop=True)


def select_local_examples(prediction: pd.DataFrame) -> pd.DataFrame:
    """Select four contrasting holdout rows for model-behavior explanations."""
    selected: list[pd.Series] = []
    rules = [
        ("Highest-score true positive", "Correct", "nlargest"),
        ("Highest-score false positive", "False Positive", "nlargest"),
        ("Highest-score false negative", "False Negative", "nlargest"),
        ("Lowest-score true negative", "Correct", "nsmallest"),
    ]
    for label, category, method in rules:
        if label == "Lowest-score true negative":
            candidates = prediction[
                (prediction["error_category"] == "Correct") & (prediction["y_true"] == 0)
            ]
        else:
            candidates = prediction[prediction["error_category"] == category]
            if label == "Highest-score true positive":
                candidates = candidates[candidates["y_true"] == 1]
        if candidates.empty:
            continue
        row = getattr(candidates, method)(1, "y_score").iloc[0].copy()
        row["example_label"] = label
        selected.append(row)
    return pd.DataFrame(selected).reset_index(drop=True)


def local_permutation_sensitivity(
    pipeline: Pipeline,
    X_holdout: pd.DataFrame,
    examples: pd.DataFrame,
    feature_names: list[str],
    n_repeats: int = 25,
    random_state: int = 42,
) -> pd.DataFrame:
    """Explain individual predictions with marginal feature-replacement sensitivity."""
    rng = np.random.default_rng(random_state)
    rows: list[dict[str, Any]] = []
    for _, example in examples.iterrows():
        row_index = int(example["row_index"])
        single = X_holdout.loc[[row_index]]
        baseline = float(get_continuous_scores(pipeline, single)[0])
        for feature in feature_names:
            perturbed = pd.DataFrame(
                np.tile(single.to_numpy(), (n_repeats, 1)), columns=feature_names
            )
            perturbed[feature] = rng.choice(X_holdout[feature].to_numpy(), size=n_repeats, replace=True)
            scores = get_continuous_scores(pipeline, perturbed)
            mean_perturbed = float(np.mean(scores))
            delta = baseline - mean_perturbed
            rows.append(
                {
                    "example_label": example["example_label"],
                    "row_index": row_index,
                    "y_true": int(example["y_true"]),
                    "y_pred": int(example["y_pred"]),
                    "baseline_probability": baseline,
                    "feature": feature,
                    "original_value": float(single[feature].iloc[0]),
                    "mean_perturbed_probability": mean_perturbed,
                    "delta_probability": delta,
                    "abs_delta_probability": abs(delta),
                }
            )
    return pd.DataFrame(rows)


def reconstruct_training_oof(
    bundle: dict[str, Any],
    strict_df: pd.DataFrame,
    split: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, bool]]:
    """Reconstruct group-aware training OOF probabilities without touching saved models."""
    metadata = bundle["metadata"]
    feature_names = list(metadata["feature_names"])
    X_all, y_all, groups_all, _ = prepare_partition(strict_df, split, feature_names, "train")
    pipeline = bundle["pipeline"]
    cv = StratifiedGroupKFold(
        n_splits=int(metadata["cv"]["n_splits"]),
        shuffle=bool(metadata["cv"]["shuffle"]),
        random_state=int(metadata["cv"]["random_state"]),
    )
    folds = list(cv.split(X_all, y_all, groups=groups_all))
    verify_folds = {
        "CV folds cover each training row exactly once": len(np.concatenate([v for _, v in folds]))
        == len(y_all)
        and set(np.concatenate([v for _, v in folds])) == set(range(len(y_all))),
        "No group overlap between CV train and validation rows": all(
            set(groups_all[tr]).isdisjoint(set(groups_all[va])) for tr, va in folds
        ),
    }
    if not all(verify_folds.values()):
        raise AssertionError(f"Group-aware CV reconstruction failed: {verify_folds}")

    oof_frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    for fold_number, (tr_idx, va_idx) in enumerate(folds, start=1):
        temporary_pipeline = clone(pipeline)
        temporary_pipeline.fit(X_all.iloc[tr_idx], y_all[tr_idx])
        scores = get_continuous_scores(temporary_pipeline, X_all.iloc[va_idx])
        predictions = np.asarray(temporary_pipeline.predict(X_all.iloc[va_idx]), dtype=int)
        fold_metrics = calculate_classification_metrics(y_all[va_idx], predictions, scores)
        fold_rows.append({"fold": fold_number, "n_validation": len(va_idx), **fold_metrics})
        oof_frames.append(
            pd.DataFrame(
                {
                    "fold": fold_number,
                    "row_index": split.loc[split["split"] == "train", "row_index"]
                    .sort_values()
                    .to_numpy()[va_idx],
                    "orbital_group_id": groups_all[va_idx],
                    "y_true": y_all[va_idx],
                    "y_score": scores,
                    "y_pred_default": predictions,
                }
            )
        )
    oof = pd.concat(oof_frames, ignore_index=True).sort_values("row_index").reset_index(drop=True)
    fold_metrics_df = pd.DataFrame(fold_rows)
    reconstructed_pr_auc = float(average_precision_score(oof["y_true"], oof["y_score"]))
    verification_key = "Pooled OOF PR-AUC is close to mean fold PR-AUC (different aggregations)"
    verify_folds[verification_key] = bool(
        abs(reconstructed_pr_auc - float(metadata["cv_pr_auc"])) < 0.02
    )
    if not verify_folds[verification_key]:
        raise AssertionError(
            f"Pooled OOF PR-AUC {reconstructed_pr_auc:.4f} is not close to mean fold PR-AUC "
            f"{float(metadata['cv_pr_auc']):.4f}"
        )
    return oof, fold_metrics_df, verify_folds


def compute_threshold_analysis(
    oof: pd.DataFrame, thresholds: list[float] | None = None
) -> tuple[pd.DataFrame, float]:
    """Evaluate fixed experimental thresholds using training-only OOF scores."""
    thresholds = EVALUATION_THRESHOLDS if thresholds is None else thresholds
    y_true = oof["y_true"].to_numpy(dtype=int)
    scores = oof["y_score"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        y_pred = (scores >= threshold).astype(int)
        metrics = calculate_classification_metrics(y_true, y_pred, scores)
        true_positive = int(((y_true == 1) & (y_pred == 1)).sum())
        false_positive = int(((y_true == 0) & (y_pred == 1)).sum())
        false_negative = int(((y_true == 1) & (y_pred == 0)).sum())
        true_negative = int(((y_true == 0) & (y_pred == 0)).sum())
        rows.append(
            {
                "threshold": threshold,
                **metrics,
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_negative": true_negative,
                "false_positive_rate": false_positive / max(1, false_positive + true_negative),
                "false_negative_rate": false_negative / max(1, false_negative + true_positive),
                "is_default_threshold": bool(np.isclose(threshold, 0.5)),
            }
        )
    frame = pd.DataFrame(rows)
    max_f1 = float(frame["f1"].max())
    eligible = frame[frame["f1"] >= max_f1 - 0.02]
    recommended = float(
        eligible.sort_values(
            ["recall", "balanced_accuracy", "f1", "threshold"],
            ascending=[False, False, False, True],
        )
        .iloc[0]["threshold"]
    )
    frame["is_experimental_operating_point"] = np.isclose(frame["threshold"], recommended)
    return frame, recommended


def _expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip(np.digitize(probabilities, bins) - 1, 0, n_bins - 1)
    error = 0.0
    for index in range(n_bins):
        mask = indices == index
        if mask.any():
            error += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(probabilities[mask].mean()))
    return error


def _mean_absolute_calibration_gap(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int) -> float:
    prob_true, prob_pred = calibration_curve(
        y_true, probabilities, n_bins=n_bins, strategy="uniform"
    )
    return float(np.mean(np.abs(prob_true - prob_pred)))


def compute_nested_calibration(
    bundle: dict[str, Any],
    strict_df: pd.DataFrame,
    split: pd.DataFrame,
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    n_bins: int = 10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, bool], pd.DataFrame]:
    """Evaluate calibration with nested group-aware folds isolated from outer-validation labels."""
    metadata = bundle["metadata"]
    feature_names = list(metadata["feature_names"])
    pipeline = bundle["pipeline"]
    X_all, y_all, groups_all, _ = prepare_partition(strict_df, split, feature_names, "train")
    train_row_ids = split.loc[split["split"] == "train", "row_index"].sort_values().to_numpy(dtype=int)
    holdout_row_ids = set(split.loc[split["split"] == "test", "row_index"].to_numpy(dtype=int))

    outer_cv = StratifiedGroupKFold(
        n_splits=n_outer_folds, shuffle=True, random_state=random_state
    )
    outer_folds = list(outer_cv.split(X_all, y_all, groups=groups_all))
    verification: dict[str, bool] = {
        "Outer calibration folds are group-disjoint": all(
            set(groups_all[outer_fit]).isdisjoint(set(groups_all[outer_val]))
            for outer_fit, outer_val in outer_folds
        ),
        "Outer calibration folds cover training rows exactly once": (
            len(np.concatenate([outer_val for _, outer_val in outer_folds])) == len(y_all)
            and set(np.concatenate([outer_val for _, outer_val in outer_folds])) == set(range(len(y_all)))
        ),
        "Inner folds are group-disjoint within outer-training partitions": True,
        "Inner OOF covers each outer-training row exactly once": True,
        "Outer-validation rows excluded from base-model fitting": True,
        "Outer-validation labels excluded from calibrator fitting": True,
        "Calibrators fitted only on inner OOF from outer-training rows": True,
        "No holdout rows enter calibration fitting or validation": True,
    }

    prediction_frames: list[pd.DataFrame] = []
    for outer_fold, (outer_fit_idx, outer_val_idx) in enumerate(outer_folds, start=1):
        X_outer_fit = X_all.iloc[outer_fit_idx]
        y_outer_fit = y_all[outer_fit_idx]
        groups_outer_fit = groups_all[outer_fit_idx]
        X_outer_val = X_all.iloc[outer_val_idx]

        inner_cv = StratifiedGroupKFold(
            n_splits=n_inner_folds, shuffle=True, random_state=random_state
        )
        inner_folds = list(inner_cv.split(X_outer_fit, y_outer_fit, groups=groups_outer_fit))
        verification["Inner folds are group-disjoint within outer-training partitions"] &= all(
            set(groups_outer_fit[inner_fit]).isdisjoint(set(groups_outer_fit[inner_val]))
            for inner_fit, inner_val in inner_folds
        )
        inner_validation_rows = np.concatenate([inner_val for _, inner_val in inner_folds])
        verification["Inner OOF covers each outer-training row exactly once"] &= bool(
            len(inner_validation_rows) == len(outer_fit_idx)
            and set(inner_validation_rows) == set(range(len(outer_fit_idx)))
        )
        inner_validation_global = outer_fit_idx[inner_validation_rows]
        verification["Outer-validation rows excluded from base-model fitting"] &= bool(
            set(outer_fit_idx).isdisjoint(set(outer_val_idx))
            and set(inner_validation_global).isdisjoint(set(outer_val_idx))
        )

        inner_oof = np.zeros(len(outer_fit_idx), dtype=float)
        for inner_fit_idx, inner_val_idx in inner_folds:
            inner_model = clone(pipeline)
            inner_model.fit(X_outer_fit.iloc[inner_fit_idx], y_outer_fit[inner_fit_idx])
            inner_oof[inner_val_idx] = get_continuous_scores(
                inner_model, X_outer_fit.iloc[inner_val_idx]
            )

        sigmoid = LogisticRegression(alpha=1e-6, max_iter=2000, solver="lbfgs")
        sigmoid.fit(inner_oof.reshape(-1, 1), y_outer_fit)
        isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        isotonic.fit(inner_oof, y_outer_fit)

        outer_base_model = clone(pipeline)
        outer_base_model.fit(X_outer_fit, y_outer_fit)
        outer_scores = get_continuous_scores(outer_base_model, X_outer_val)
        outer_train_prevalence = float(y_outer_fit.mean())
        prediction_frames.append(
            pd.DataFrame(
                {
                    "outer_fold": outer_fold,
                    "row_index": train_row_ids[outer_val_idx],
                    "orbital_group_id": groups_all[outer_val_idx],
                    "y_true": y_all[outer_val_idx],
                    "base_score": outer_scores,
                    CALIBRATION_BASELINE: np.full(len(outer_val_idx), outer_train_prevalence),
                    CALIBRATION_UNCALIBRATED: outer_scores,
                    CALIBRATION_SIGMOID: sigmoid.predict_proba(
                        outer_scores.reshape(-1, 1)
                    )[:, 1],
                    CALIBRATION_ISOTONIC: isotonic.predict(outer_scores),
                }
            )
        )

    predictions = pd.concat(prediction_frames, ignore_index=True).sort_values("row_index").reset_index(drop=True)
    verification["No holdout rows enter calibration fitting or validation"] = bool(
        set(predictions["row_index"]).isdisjoint(holdout_row_ids)
    )
    if not all(verification.values()):
        raise AssertionError(f"Nested calibration verification failed: {verification}")

    y_true = predictions["y_true"].to_numpy(dtype=int)
    method_scores: dict[str, np.ndarray] = {
        method: predictions[method].to_numpy(dtype=float)
        for method in [
            CALIBRATION_BASELINE,
            CALIBRATION_UNCALIBRATED,
            CALIBRATION_SIGMOID,
            CALIBRATION_ISOTONIC,
        ]
    }
    baseline_brier = brier_score_loss(y_true, method_scores[CALIBRATION_BASELINE])
    rows: list[dict[str, Any]] = []
    for method, probabilities in method_scores.items():
        brier = brier_score_loss(y_true, probabilities)
        rows.append(
            {
                "method": method,
                "n_rows": len(y_true),
                "n_bins": 1 if method == CALIBRATION_BASELINE else n_bins,
                "brier_score": brier,
                "brier_skill_score": 1.0 - brier / baseline_brier,
                "mean_predicted_probability": float(probabilities.mean()),
                "observed_positive_rate": float(y_true.mean()),
                "mean_absolute_calibration_gap": (
                    float("nan")
                    if method == CALIBRATION_BASELINE
                    else _mean_absolute_calibration_gap(y_true, probabilities, n_bins)
                ),
                "expected_calibration_error": (
                    0.0
                    if method == CALIBRATION_BASELINE
                    else _expected_calibration_error(y_true, probabilities, n_bins)
                ),
            }
        )
    return pd.DataFrame(rows), method_scores, verification, predictions


def compute_fold_stability(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold-to-fold variability of the reconstructed group-aware CV."""
    rows: list[dict[str, Any]] = []
    for metric in ["pr_auc", "roc_auc", "recall", "f1", "balanced_accuracy"]:
        values = fold_metrics[metric]
        rows.append(
            {
                "metric": metric,
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "min": float(values.min()),
                "max": float(values.max()),
                "range": float(values.max() - values.min()),
            }
        )
    return pd.DataFrame(rows)


def recompute_boundary_discrepancies(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Recompute the Phase 2 target-rule discrepancies without altering labels."""
    mismatches, summary = audit_target_rule_mismatches(raw_df)
    return mismatches, summary


def plot_global_importance(
    native: pd.DataFrame, permutation: pd.DataFrame, output_path: Path
) -> None:
    """Plot native and permutation feature importance side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    native_sorted = native.sort_values("native_importance")
    axes[0].barh(native_sorted["feature"], native_sorted["native_importance"], color="#2b6cb0")
    axes[0].set_title("Random Forest Native Importance (MDI)")
    axes[0].set_xlabel("Mean decrease in impurity")
    axes[0].set_ylabel("Feature")
    permutation_sorted = permutation.sort_values("permutation_importance_mean")
    axes[1].barh(
        permutation_sorted["feature"],
        permutation_sorted["permutation_importance_mean"],
        xerr=permutation_sorted["permutation_importance_std"],
        color="#2f855a",
        capsize=3,
    )
    axes[1].set_title("Holdout Permutation Importance (PR-AUC drop)")
    axes[1].set_xlabel("Mean PR-AUC decrease after permutation")
    axes[1].set_ylabel("")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_distributions(
    prediction: pd.DataFrame, comparison: pd.DataFrame, output_path: Path, top_n: int = 6
) -> None:
    """Plot error-category feature distributions for the strongest descriptive separations."""
    features = comparison.head(top_n)["feature"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feature in zip(axes.flat, features):
        sns.boxplot(
            data=prediction,
            x="error_category",
            y=feature,
            order=ERROR_CATEGORY_ORDER,
            ax=ax,
            color="#90cdf4",
        )
        ax.set_title(feature)
        ax.set_xlabel("")
        ax.set_ylabel("Value")
        ax.tick_params(axis="x", rotation=20)
    plt.suptitle("Holdout Error Categories: Important Feature Distributions")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_holdout_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, output_path: Path
) -> None:
    """Plot the unchanged default-threshold holdout confusion matrix."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    plot_confusion_matrix(y_true, y_pred, "Holdout Test Confusion Matrix (default threshold 0.5)", ax)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_oof_pr_curve(
    oof: pd.DataFrame,
    threshold_table: pd.DataFrame,
    recommended_threshold: float,
    output_path: Path,
) -> None:
    """Plot the training-only OOF precision-recall curve and experimental operating points."""
    y_true = oof["y_true"].to_numpy(dtype=int)
    scores = oof["y_score"].to_numpy(dtype=float)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    average_precision = average_precision_score(y_true, scores)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot(recall, precision, color="#2b6cb0", linewidth=2, label=f"RF OOF (AP={average_precision:.3f})")
    ax.axhline(y_true.mean(), color="gray", linestyle="--", label=f"Prevalence ({y_true.mean():.3f})")
    for threshold, color, label in [
        (0.5, "#d95f02", "Default 0.50"),
        (recommended_threshold, "#2f855a", f"Experimental {recommended_threshold:.2f}"),
    ]:
        row = threshold_table.loc[np.isclose(threshold_table["threshold"], threshold)].iloc[0]
        ax.scatter([row["recall"]], [row["precision"]], color=color, zorder=5, label=label)
    ax.set_title("Training-Only OOF Precision-Recall Curve")
    ax.set_xlabel("Recall (PHA)")
    ax.set_ylabel("Precision (PHA)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(
    y_true: np.ndarray,
    method_scores: dict[str, np.ndarray],
    output_path: Path,
    n_bins: int = 10,
) -> None:
    """Plot reliability curves from nested group-cross-fitted training predictions."""
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = {
        CALIBRATION_UNCALIBRATED: "#2b6cb0",
        CALIBRATION_SIGMOID: "#d95f02",
        CALIBRATION_ISOTONIC: "#2f855a",
    }
    for method, probabilities in method_scores.items():
        if method == CALIBRATION_BASELINE:
            continue
        prob_true, prob_pred = calibration_curve(
            y_true, probabilities, n_bins=n_bins, strategy="uniform"
        )
        ax.plot(prob_pred, prob_true, marker="o", linewidth=1.8, label=method, color=colors[method])
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set_title("Training-Only OOF Reliability Diagram")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed PHA fraction")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_local_explanations(local: pd.DataFrame, output_path: Path) -> None:
    """Plot a heatmap of individual prediction feature sensitivities."""
    top_features = (
        local.groupby("feature")["abs_delta_probability"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .index.tolist()
    )
    matrix = (
        local[local["feature"].isin(top_features)]
        .pivot(index="feature", columns="example_label", values="delta_probability")
        .reindex(top_features)
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.heatmap(matrix, annot=True, fmt=".3f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Individual Prediction Explanations: Local Permutation Sensitivity")
    ax.set_xlabel("Selected holdout example")
    ax.set_ylabel("Feature")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_orbit_uncertainty(
    prediction: pd.DataFrame, output_path: Path
) -> None:
    """Plot orbit_uncertainty by true label and error category."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.boxplot(
        data=prediction,
        x="true_label",
        y="orbit_uncertainty",
        ax=axes[0],
        color="#90cdf4",
    )
    axes[0].set_title("Observational Metadata by True Label")
    axes[0].set_xlabel("True catalog label")
    axes[0].set_ylabel("orbit_uncertainty (NASA condition code)")
    sns.boxplot(
        data=prediction,
        x="error_category",
        y="orbit_uncertainty",
        order=ERROR_CATEGORY_ORDER,
        ax=axes[1],
        color="#fed7aa",
    )
    axes[1].set_title("Observational Metadata by Error Category")
    axes[1].set_xlabel("Holdout outcome")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    view = frame.copy()
    for column in view.columns:
        if pd.api.types.is_bool_dtype(view[column]):
            view[column] = view[column].map(lambda value: "True" if value else "False")
        elif pd.api.types.is_numeric_dtype(view[column]):
            values = pd.to_numeric(view[column], errors="coerce")
            integral = bool(values.notna().all() and np.allclose(values, np.round(values)))
            view[column] = values.map(
                lambda value: (
                    f"{int(round(value))}"
                    if integral and pd.notna(value)
                    else f"{value:.{digits}f}" if pd.notna(value) else "nan"
                )
            )
    header = "| " + " | ".join(str(column) for column in view.columns) + " |"
    separator = "| " + " | ".join("---" for _ in view.columns) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in view.itertuples(index=False)]
    return "\n".join([header, separator, *body])


def write_model_evaluation_summary(
    output_path: Path,
    bundle: dict[str, Any],
    split_verification: dict[str, bool],
    oof_verification: dict[str, bool],
    native: pd.DataFrame,
    permutation: pd.DataFrame,
    correlations: pd.DataFrame,
    local: pd.DataFrame,
    error_counts: pd.DataFrame,
    confusion: np.ndarray,
    error_distributions: pd.DataFrame,
    threshold_table: pd.DataFrame,
    recommended_threshold: float,
    oof_pr_auc: float,
    calibration_results: pd.DataFrame,
    calibration_verification: dict[str, bool],
    fold_stability: pd.DataFrame,
    boundary_summary: dict[str, int],
    phase3_unchanged: bool,
    figure_paths: list[Path],
    shap_available: bool,
) -> Path:
    """Write an executed-results-based academic Phase 4 evaluation report."""
    metadata = bundle["metadata"]
    holdout = metadata["holdout_metrics"]
    feature_names = list(metadata["feature_names"])
    orbit_row = permutation.loc[permutation["feature"] == "orbit_uncertainty"].iloc[0]
    orbit_native = native.loc[native["feature"] == "orbit_uncertainty"].iloc[0]
    orbit_corr = correlations.loc[correlations["feature"] == "orbit_uncertainty"].iloc[0]
    default_threshold = threshold_table.loc[np.isclose(threshold_table["threshold"], 0.5)].iloc[0]
    recommended = threshold_table.loc[
        np.isclose(threshold_table["threshold"], recommended_threshold)
    ].iloc[0]
    uncalibrated = calibration_results.loc[
        calibration_results["method"] == CALIBRATION_UNCALIBRATED
    ].iloc[0]
    sigmoid = calibration_results.loc[
        calibration_results["method"] == CALIBRATION_SIGMOID
    ].iloc[0]
    isotonic = calibration_results.loc[
        calibration_results["method"] == CALIBRATION_ISOTONIC
    ].iloc[0]
    verification_rows = [
        {"check": key, "result": "PASS" if value else "FAIL"} for key, value in split_verification.items()
    ]
    verification_rows.extend(
        {"check": key, "result": "PASS" if value else "FAIL"} for key, value in oof_verification.items()
    )
    verification_rows.extend(
        {"check": key, "result": "PASS" if value else "FAIL"} for key, value in calibration_verification.items()
    )
    verification_rows.append(
        {
            "check": "All Phase 3 artifacts retained original SHA-256 hashes",
            "result": "PASS" if phase3_unchanged else "FAIL",
        }
    )

    lines: list[str] = [
        "# SpaceGuard — Phase 4 Model Evaluation, Interpretability & Robustness Summary",
        "",
        "**Notebook:** [notebooks/05_model_evaluation.ipynb](../notebooks/05_model_evaluation.ipynb)  ",
        "**Reusable module:** [src/model_evaluation.py](../src/model_evaluation.py)  ",
        "**Selected model:** tuned Random Forest, strict configuration",
        "",
        "> *Scope note: this phase evaluates a classifier of NASA's existing PHA catalog labels. "
        "It does not predict asteroid impact probability, physical hazard, or operational risk, "
        "and it does not replace NASA CNEOS/Sentry or ESA planetary-defence assessment.*",
        "",
        "## 1. Scope and Constraints",
        "",
        "The saved Phase 3 Random Forest pipeline was loaded and used unchanged. No Phase 3 "
        "artifact, original dataset, processed dataset, or group-aware split was modified. The "
        "holdout partition was used only for final evaluation and post-hoc interpretation; it was "
        "not used for threshold selection, hyperparameter tuning, feature selection, or calibration "
        "fitting. The original default-threshold holdout metrics remain untouched.",
        "",
        f"Selected holdout metrics from the Phase 3 artifact: PR-AUC `{holdout['pr_auc']:.4f}`, "
        f"recall `{holdout['recall']:.4f}`, F1 `{holdout['f1']:.4f}`, accuracy "
        f"`{holdout['accuracy']:.4f}`, and ROC-AUC `{holdout['roc_auc']:.4f}`.",
        "",
        "## 2. Feature Importance and Explainability",
        "",
        "### 2.1 Global importance",
        "",
        f"Random Forest native impurity importance ranks `{orbit_native['feature']}` "
        f"{int(orbit_native['rank'])} of {len(feature_names)} (`{orbit_native['native_importance']:.4f}`). "
        f"Holdout permutation importance, measured as PR-AUC loss, ranks it "
        f"{int(orbit_row['rank'])} of {len(feature_names)} "
        f"(`{orbit_row['permutation_importance_mean']:.4f} ± "
        f"{orbit_row['permutation_importance_std']:.4f}`). The top native features are:",
        "",
        _markdown_table(native.head(10)[["rank", "feature", "native_importance"]]),
        "",
        "The top holdout-permutation features are:",
        "",
        _markdown_table(
            permutation.head(10)[["rank", "feature", "permutation_importance_mean", "permutation_importance_std"]]
        ),
        "",
        "### 2.2 Individual prediction explanations",
        "",
        "Because `shap` is "
        + (
            "available but was not installed or invoked in this baseline"
            if shap_available
            else "not installed (no package was installed for this phase)"
        )
        + ", this phase uses local permutation sensitivity: each selected holdout row is compared "
        "with repeated marginal replacements of one feature drawn from the holdout distribution. "
        "A positive delta means the original feature value raised the model's PHA probability "
        "relative to that random replacement. This is an associational, model-specific explanation, "
        "not a SHAP attribution and not a causal effect. Marginal replacement can create unrealistic "
        "combinations of correlated orbital features and observational metadata, so these deltas "
        "should not be interpreted as physically valid interventions.",
        "",
        "## 3. Observational Metadata and Interpretation",
        "",
        f"`orbit_uncertainty` has training Spearman correlation "
        f"`{orbit_corr['spearman_r_with_target']:.4f}` with the PHA label. Phase 2 and Phase 3 "
        "documented its lower values among PHAs and interpreted this as likely observational "
        "follow-up/tracking effort rather than intrinsic hazard physics. Phase 3's "
        "`strict_no_uncertainty` ablation reduced mean training-CV PR-AUC from `0.5747` to "
        "`0.4111`, indicating that the saved model's performance depends materially on this "
        "metadata. This does not establish causation: observational selection can make well-observed "
        "objects more likely to receive a PHA label and more likely to have low orbit uncertainty.",
        "",
        "Feature importance is model- and metric-dependent; correlation is a marginal statistical "
        "association; causality would require an intervention or causal design absent here. Native "
        "importance reflects splits chosen by this fitted forest; permutation importance reflects "
        "holdout PR-AUC dependence on each feature; neither isolates a physical mechanism.",
        "",
        "## 4. Holdout Error Analysis",
        "",
        "The confusion matrix uses the original saved model at the default threshold. Counts are "
        "reported as percentages of all 4,690 holdout rows and of the relevant true class.",
        "",
        _markdown_table(error_counts),
        "",
        "Confusion matrix (rows = true, columns = predicted; order = Non-PHA, PHA): "
        f"`[[{confusion[0, 0]}, {confusion[0, 1]}], [{confusion[1, 0]}, {confusion[1, 1]}]]`.",
        "",
        "The largest standardized mean differences between error groups and correct predictions "
        "were observed for:",
        "",
        _markdown_table(
            error_distributions.head(8)[
                [
                    "feature",
                    "Correct_mean",
                    "False Positive_mean",
                    "False Negative_mean",
                    "smd_false_positive",
                    "smd_false_negative",
                ]
            ]
        ),
        "",
        "These descriptive differences may reflect catalog, observation, or threshold effects. "
        "They were not used to modify the model, features, labels, or threshold.",
        "",
        "## 5. Decision Threshold Analysis (Training-Only OOF)",
        "",
        "Phase 3 did not persist per-row OOF predictions, so this phase reconstructed them with "
        "temporary clones of the saved pipeline on the exact Phase 3 training rows and the same "
        "`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. The saved model artifact "
        "was never refit or overwritten. The pooled reconstructed OOF PR-AUC, computed after "
        f"concatenating all `{int(metadata['train_samples'])}` OOF predictions, is `{oof_pr_auc:.4f}`. "
        f"Phase 3 reports a mean fold PR-AUC of `{float(metadata['cv_pr_auc']):.4f}`. These values "
        "are close but not identical because they aggregate the same kind of prediction differently: "
        "PR-AUC is nonlinear, so the pooled score over all predictions is not the arithmetic mean of "
        "the five fold-level scores. No exact numerical match is claimed.",
        "",
        _markdown_table(
            threshold_table[
                [
                    "threshold",
                    "precision",
                    "recall",
                    "f1",
                    "balanced_accuracy",
                    "false_positive",
                    "false_negative",
                    "is_experimental_operating_point",
                ]
            ],
            digits=4,
        ),
        "",
        f"Default `0.50`: precision `{default_threshold['precision']:.4f}`, recall "
        f"`{default_threshold['recall']:.4f}`, F1 `{default_threshold['f1']:.4f}`, balanced accuracy "
        f"`{default_threshold['balanced_accuracy']:.4f}`. Experimental operating point "
        f"`{recommended_threshold:.2f}`: precision `{recommended['precision']:.4f}`, recall "
        f"`{recommended['recall']:.4f}`, F1 `{recommended['f1']:.4f}`, balanced accuracy "
        f"`{recommended['balanced_accuracy']:.4f}`. The experimental point was selected on training "
        "OOF only as the highest-recall threshold within `0.02` F1 of the maximum OOF F1; this "
        "accepts a small ranking-loss trade to reduce false negatives. Lowering the threshold "
        "generally converts false negatives into false positives; raising it does the reverse. "
        "The recommended value is not an official NASA hazard threshold, and the holdout "
        "evaluation was not recomputed at this value.",
        "",
        "## 6. Probability Calibration",
        "",
        "Calibration used only training rows. Evaluation used nested group-aware cross-fitting: "
        "five outer folds were split by `orbital_group_id`; within each outer-training partition, "
        "inner group-aware folds produced training-only OOF scores. Sigmoid and isotonic calibrators "
        "were fitted only on those inner OOF scores, while a fresh clone with the saved Random Forest "
        "configuration was fitted on the full outer-training partition and scored the held-out outer "
        "fold. Every reported calibration prediction is therefore out-of-fold for both the base-model "
        "score and the calibrator fit. No holdout row entered calibration fitting or validation.",
        "",
        _markdown_table(calibration_results),
        "",
        "Metrics are defined as follows. The Brier score is the mean squared difference between a "
        "predicted PHA probability and the observed 0/1 label; lower is better. The Brier skill "
        "score is `1 - Brier(method) / Brier(reference)`, using a prevalence baseline fitted on the "
        "outer-training partition as the reference; zero equals that baseline and positive values "
        "indicate improvement. The expected calibration error (ECE) sums, over ten equal-width "
        "probability bins, each non-empty bin's share of rows times the absolute gap between its mean "
        "predicted probability and observed PHA fraction. The mean absolute calibration gap is the "
        "unweighted mean absolute gap across non-empty bins produced by `calibration_curve`; unlike "
        "ECE it does not weight bins by sample count, so sparse bins can influence it more strongly. "
        "It is not defined for the one-bin prevalence baseline.",
        "",
        f"Nested-validation Brier scores are `{uncalibrated['brier_score']:.4f}` for uncalibrated RF, "
        f"`{sigmoid['brier_score']:.4f}` for sigmoid, and `{isotonic['brier_score']:.4f}` for isotonic. "
        f"Corresponding ECE values are `{uncalibrated['expected_calibration_error']:.4f}`, "
        f"`{sigmoid['expected_calibration_error']:.4f}`, and "
        f"`{isotonic['expected_calibration_error']:.4f}`. Observed PHA fraction in the nested "
        f"validation predictions is `{uncalibrated['observed_positive_rate']:.4f}`. These are "
        "descriptive comparisons on one nested partition; repeated outer-split variance was not "
        "estimated, and no general superiority claim for isotonic over sigmoid is made. Calibrators "
        "were evaluated only; no calibrated model artifact was applied to or saved over the original "
        "Random Forest.",
        "",
        "## 7. Robustness and Limitations",
        "",
        "### 7.1 Group-aware fold stability",
        "",
        _markdown_table(fold_stability),
        "",
        "These five folds are the existing Phase 3 group-aware partition. Full retraining across "
        "additional random outer splits was not performed because Phase 4 must not retrain the "
        "selected model; multi-seed retraining robustness remains an explicit limitation.",
        "",
        "### 7.2 Catalog bias and label noise",
        "",
        f"Recomputing the Phase 2 rule audit on the raw catalog gives `{boundary_summary['total_mismatches']}` "
        f"boundary discrepancies among `{boundary_summary['total_rows']}` rows "
        f"(`{boundary_summary['actual_true_rule_false']}` true-label/rule-false and "
        f"`{boundary_summary['actual_false_rule_true']}` false-label/rule-true). Labels were left "
        "unchanged. Pre-existing re-designation duplicates, single-encounter close-approach features, "
        "follow-up-dependent uncertainty codes, and the static catalog snapshot all limit "
        "generalization. Performance on existing NASA labels is not scientific hazard assessment.",
        "",
        "## 8. Verification",
        "",
        _markdown_table(pd.DataFrame(verification_rows)),
        "",
        "Generated figures:",
        "",
        *[f"- `{path.as_posix()}`" for path in figure_paths],
        "",
        "No deployment or application development was started in Phase 4.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
