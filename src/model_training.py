"""Reusable model training, group-aware CV evaluation, and plotting helpers for SpaceGuard."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import TARGET_COL, build_preprocessing_pipeline


METRIC_COLUMNS: list[str] = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
]


def create_group_train_test_split(
    df: pd.DataFrame,
    group_ids: pd.Series,
    target_col: str = TARGET_COL,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Create a reproducible ~80/20 group-aware train/test split using StratifiedGroupKFold."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y = df[target_col].astype(int).to_numpy()
    train_idx, test_idx = next(splitter.split(df, y, groups=group_ids))

    train_groups = set(group_ids.iloc[train_idx])
    test_groups = set(group_ids.iloc[test_idx])
    if not train_groups.isdisjoint(test_groups):
        raise AssertionError("Group leakage detected between train and test partitions!")

    split_labels = np.empty(len(df), dtype=object)
    split_labels[train_idx] = "train"
    split_labels[test_idx] = "test"

    split_meta = pd.DataFrame(
        {
            "row_index": np.arange(len(df)),
            "orbital_group_id": group_ids.to_numpy(),
            "split": split_labels,
            target_col: df[target_col].to_numpy(),
        }
    )
    return train_idx, test_idx, split_meta


def get_continuous_scores(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    """Extract continuous positive-class scores via predict_proba or decision_function."""
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(X)
        if probabilities.shape[1] > 1:
            return probabilities[:, 1]
        return np.full(len(X), float(estimator.classes_[0]))
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=float)
    return estimator.predict(X).astype(float)


def calculate_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute binary classification metrics for the positive PHA class (True)."""
    y_bin = np.asarray(y_true, dtype=int)
    pred_bin = np.asarray(y_pred, dtype=int)

    metrics = {
        "accuracy": float(accuracy_score(y_bin, pred_bin)),
        "balanced_accuracy": float(balanced_accuracy_score(y_bin, pred_bin)),
        "precision": float(precision_score(y_bin, pred_bin, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_bin, pred_bin, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_bin, pred_bin, pos_label=1, zero_division=0)),
    }

    if y_score is not None:
        scores = np.asarray(y_score, dtype=float)
        metrics["roc_auc"] = float(roc_auc_score(y_bin, scores))
        metrics["pr_auc"] = float(average_precision_score(y_bin, scores))
    else:
        metrics["roc_auc"] = np.nan
        metrics["pr_auc"] = np.nan

    return metrics


def create_model_pipelines(
    feature_names: list[str],
    encode_circular: bool = False,
    use_class_weight: bool = True,
    include_dummy: bool = False,
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Build unfitted sklearn Pipelines combining fold-safe preprocessing and estimators."""
    cw = "balanced" if use_class_weight else None

    specs: list[tuple[str, str, Any]] = []
    if include_dummy:
        specs.append(
            ("Dummy (Most Frequent)", "none", DummyClassifier(strategy="most_frequent"))
        )

    specs.extend(
        [
            (
                "Logistic Regression",
                "standard",
                LogisticRegression(max_iter=1000, class_weight=cw, random_state=random_state),
            ),
            (
                "Decision Tree",
                "none",
                DecisionTreeClassifier(
                    max_depth=12,
                    min_samples_leaf=10,
                    class_weight=cw,
                    random_state=random_state,
                ),
            ),
            (
                "Random Forest",
                "none",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=16,
                    min_samples_leaf=5,
                    class_weight=cw,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
            (
                "KNN",
                "standard",
                KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1),
            ),
            (
                "SVM (RBF)",
                "standard",
                SVC(kernel="rbf", C=1.0, class_weight=cw, random_state=random_state),
            ),
        ]
    )

    if importlib.util.find_spec("xgboost") is not None:
        from xgboost import XGBClassifier  # type: ignore[import-not-found]

        specs.append(
            (
                "XGBoost",
                "none",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            )
        )

    pipelines: dict[str, Pipeline] = {}
    for name, scaler_mode, estimator in specs:
        preproc = build_preprocessing_pipeline(
            feature_names=feature_names,
            apply_log1p=(scaler_mode != "none"),
            scaler=scaler_mode,
            encode_circular=encode_circular,
        )
        pipelines[name] = Pipeline(
            steps=[("preprocessor", preproc), ("classifier", estimator)]
        )
    return pipelines


def evaluate_models_cv(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    groups_train: pd.Series | np.ndarray,
    cv: StratifiedGroupKFold,
    config_label: str = "strict",
    collect_oof: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Evaluate pipelines with group-aware CV strictly on the training partition."""
    y_arr = np.asarray(y_train, dtype=int)
    groups_arr = np.asarray(groups_train)
    splits = list(cv.split(X_train, y_arr, groups=groups_arr))

    # Verify zero group leakage across every fold
    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        if not set(groups_arr[tr_idx]).isdisjoint(set(groups_arr[val_idx])):
            raise AssertionError(f"Group leakage detected inside CV fold {fold_idx}!")

    fold_rows: list[dict[str, Any]] = []
    oof_outputs: dict[str, dict[str, np.ndarray]] = {}

    for model_name, pipeline in pipelines.items():
        oof_pred = np.zeros(len(X_train), dtype=int)
        oof_score = np.zeros(len(X_train), dtype=float)

        for fold_idx, (tr_idx, val_idx) in enumerate(splits, start=1):
            fitted = clone(pipeline)
            fitted.fit(X_train.iloc[tr_idx], y_arr[tr_idx])

            X_val = X_train.iloc[val_idx]
            y_val = y_arr[val_idx]
            y_pred = fitted.predict(X_val).astype(int)
            y_score = get_continuous_scores(fitted, X_val)

            if collect_oof:
                oof_pred[val_idx] = y_pred
                oof_score[val_idx] = y_score

            fold_metrics = calculate_classification_metrics(y_val, y_pred, y_score)
            fold_rows.append(
                {
                    "configuration": config_label,
                    "model": model_name,
                    "fold": fold_idx,
                    **fold_metrics,
                }
            )

        if collect_oof:
            oof_outputs[model_name] = {"y_pred": oof_pred, "y_score": oof_score}

    fold_df = pd.DataFrame(fold_rows)
    summary_df = compare_model_performance(fold_df)
    return fold_df, summary_df, oof_outputs


def compare_model_performance(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-fold CV metrics into mean and std per configuration and model."""
    agg_dict = {metric: ["mean", "std"] for metric in METRIC_COLUMNS}
    grouped = fold_df.groupby(["configuration", "model"], as_index=False).agg(agg_dict)
    grouped.columns = [
        f"{col}_{stat}" if stat else col for col, stat in grouped.columns.to_flat_index()
    ]
    return grouped.sort_values(["configuration", "pr_auc_mean"], ascending=[True, False]).reset_index(
        drop=True
    )


def plot_confusion_matrix(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    title: str,
    ax: plt.Axes,
) -> None:
    """Plot a formatted binary confusion matrix for PHA classification."""
    cm = confusion_matrix(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Non-PHA (0)", "PHA (1)"],
        yticklabels=["Non-PHA (0)", "PHA (1)"],
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")


def plot_roc_pr_curves(
    y_true: np.ndarray | pd.Series,
    scores_by_model: dict[str, np.ndarray],
    title_prefix: str,
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot side-by-side ROC and Precision-Recall curves for multiple models."""
    y_bin = np.asarray(y_true, dtype=int)
    prevalence = float(y_bin.mean())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # ROC Curves
    for model_name, y_score in scores_by_model.items():
        fpr, tpr, _ = roc_curve(y_bin, y_score)
        auc_val = roc_auc_score(y_bin, y_score)
        axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{model_name} (AUC={auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Random (0.500)")
    axes[0].set_title(f"{title_prefix} — ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(True, alpha=0.3)

    # Precision-Recall Curves
    for model_name, y_score in scores_by_model.items():
        prec, rec, _ = precision_recall_curve(y_bin, y_score)
        ap_val = average_precision_score(y_bin, y_score)
        axes[1].plot(rec, prec, linewidth=1.8, label=f"{model_name} (AP={ap_val:.3f})")
    axes[1].axhline(
        prevalence,
        linestyle="--",
        color="gray",
        linewidth=1.0,
        label=f"Baseline ({prevalence:.3f})",
    )
    axes[1].set_title(f"{title_prefix} — Precision-Recall Curves")
    axes[1].set_xlabel("Recall (PHA)")
    axes[1].set_ylabel("Precision (PHA)")
    axes[1].legend(fontsize=8.5, loc="upper right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def save_model_artifact(
    fitted_pipeline: Pipeline,
    metadata: dict[str, Any],
    output_path: Path,
) -> Path:
    """Persist a complete fitted sklearn Pipeline and experiment metadata via joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": fitted_pipeline,
        "metadata": metadata,
    }
    joblib.dump(payload, output_path)
    return output_path


def describe_fitted_preprocessing(fitted_pipeline: Pipeline) -> dict[str, Any]:
    """Summarize the fitted preprocessing transformers of a complete pipeline."""
    column_transformer = fitted_pipeline.named_steps["preprocessor"]
    transformers: dict[str, Any] = {}
    for name, transformer, columns in column_transformer.transformers:
        entry: dict[str, Any] = {
            "transformer": type(transformer).__name__,
            "columns": list(columns),
        }
        if isinstance(transformer, Pipeline):
            entry["steps"] = [
                [step_name, type(step_obj).__name__]
                for step_name, step_obj in transformer.steps
            ]
            scaler = transformer.named_steps.get("scaler")
            if scaler is not None and hasattr(scaler, "mean_"):
                entry["n_fitted_scaled_features"] = len(scaler.mean_)
        elif hasattr(transformer, "mean_"):
            entry["n_fitted_scaled_features"] = len(transformer.mean_)
        transformers[name] = entry
    return {
        "transformers": transformers,
        "verbose_feature_names_out": bool(column_transformer.verbose_feature_names_out),
    }


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame as a compact GitHub-flavored Markdown table."""
    formatted = frame.copy()
    for column in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[column]):
            formatted[column] = formatted[column].map(
                lambda value: f"{value:.4f}" if pd.notna(value) else ""
            )
        else:
            formatted[column] = formatted[column].map(
                lambda value: str(value).replace("|", "\\|")
            )
    header = "| " + " | ".join(str(column) for column in formatted.columns) + " |"
    separator = "| " + " | ".join("---" for _ in formatted.columns) + " |"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in formatted.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *body])


def _cv_summary_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the most readable mean/std columns from a cross-validation summary."""
    columns: list[str] = []
    if "configuration" in frame.columns:
        columns.append("configuration")
    columns.append("model")
    columns.extend(
        [
            "precision_mean",
            "recall_mean",
            "f1_mean",
            "balanced_accuracy_mean",
            "roc_auc_mean",
            "pr_auc_mean",
            "pr_auc_std",
        ]
    )
    return frame[[column for column in columns if column in frame.columns]].copy()


def write_model_development_summary(
    output_path: Path,
    split_summary: pd.DataFrame,
    baseline_comparison: pd.DataFrame,
    imbalance_comparison: pd.DataFrame,
    ablation_comparison: pd.DataFrame,
    tuning_results: pd.DataFrame,
    holdout_results: pd.DataFrame,
    best_metadata: dict[str, Any],
    verification: dict[str, bool],
    xgboost_installed: bool,
    reporting_corrections: list[str] | None = None,
) -> Path:
    """Write an executed-results-based academic summary of Phase 3 experiments."""
    dummy_cv = baseline_comparison[
        baseline_comparison["model"] == "Dummy (Most Frequent)"
    ].iloc[0]

    pr_auc_leader = imbalance_comparison.sort_values("pr_auc_mean", ascending=False).iloc[0]
    weighted = imbalance_comparison[
        imbalance_comparison["configuration"] == "strict (class_weight=balanced)"
    ].set_index("model")
    unweighted = imbalance_comparison[
        imbalance_comparison["configuration"] == "strict (unweighted)"
    ].set_index("model")
    weighted_f1_leader = weighted.sort_values("f1_mean", ascending=False).iloc[0]
    recall_leader = weighted.sort_values("recall_mean", ascending=False).iloc[0]
    weighted_choice = weighted.sort_values("pr_auc_mean", ascending=False).iloc[0]
    unweighted_choice = unweighted.loc[weighted_choice.name]
    circular_mask = (ablation_comparison["configuration"] == "strict_circular_sincos") & (
        ablation_comparison["model"] == "Random Forest"
    )
    circular_rf = (
        ablation_comparison[circular_mask].iloc[0] if circular_mask.any() else None
    )
    holdout_accuracy_leader = holdout_results.sort_values("accuracy", ascending=False).iloc[0]

    ablation_best = ablation_comparison.loc[
        ablation_comparison.groupby("configuration")["pr_auc_mean"].idxmax()
    ].set_index("configuration")
    config_pairs = [
        ("diameter", "potentially target-proxy-contaminated diameter"),
        ("strict_no_approach", "event-specific close-approach removal"),
        ("strict_no_uncertainty", "follow-up-bias-associated metadata removal"),
        (
            "strict_no_approach_no_uncertainty",
            "close-approach and observational-metadata removal",
        ),
        ("strict_circular_sincos", "sine/cosine angular encoding"),
    ]

    best_tuning = tuning_results.iloc[0]
    best_params_md = str(best_tuning["best_params"]).replace("|", "\\|")
    dummy_holdout = holdout_results[
        holdout_results["model"] == "Dummy (Most Frequent)"
    ].iloc[0]
    best_holdout = holdout_results[
        holdout_results["model"] == best_metadata["selected_model_name"]
    ].iloc[0]

    lines: list[str] = [
        "# SpaceGuard — Phase 3 Model Development Summary",
        "",
        "**Notebook:** [notebooks/04_model_development.ipynb](../notebooks/04_model_development.ipynb)  ",
        "**Reusable modules:** [src/preprocessing.py](../src/preprocessing.py), "
        "[src/model_training.py](../src/model_training.py)",
        "",
        "> *Scope note: this academic classifier learns statistical patterns associated "
        "with existing NASA PHA catalog labels. It is not an impact-prediction system, "
        "does not estimate physical risk or impact probability, and does not replace "
        "NASA CNEOS/Sentry or ESA planetary-defence assessment.*",
        "",
        "## 1. Experimental Design",
        "",
        "The binary target is `is_potentially_hazardous`, with `True` as the positive "
        "PHA class. Direct target-defining variables (`minimum_orbit_intersection`, "
        "`absolute_magnitude_h`), `is_sentry`, identifiers, and catalog dates are "
        "excluded. A single group-aware `StratifiedGroupKFold` split reserves ~20% of "
        "rows as an untouched holdout test set; all training decisions use only the "
        "remaining ~80% through five-fold `StratifiedGroupKFold` on shared orbital "
        "group IDs. Because PHAs constitute only 10.57% of the catalog, recall, F1, "
        "balanced accuracy, ROC-AUC, and PR-AUC are prioritized over raw accuracy.",
        "",
        f"XGBoost was {'available and evaluated' if xgboost_installed else 'not installed, so it was not evaluated'}; "
        "no additional packages were installed.",
        "",
        "### Group-aware split",
        "",
        _markdown_table(split_summary),
        "",
        "## 2. Cross-Validation Benchmark (Training Partition Only)",
        "",
        "Every pipeline was refit inside each training fold; scaling, `log1p`, and "
        "circular encoding were therefore fitted without validation-fold information. "
        "The same five folds were reused for all models and configurations.",
        "",
        _markdown_table(_cv_summary_view(baseline_comparison)),
        "",
        f"The highest mean PR-AUC among Configuration A candidates was achieved by "
        f"**{pr_auc_leader['model']}** under `{pr_auc_leader['configuration']}` "
        f"(PR-AUC `{pr_auc_leader['pr_auc_mean']:.4f} ± {pr_auc_leader['pr_auc_std']:.4f}`), "
        f"whereas the class-weighted **{weighted_choice.name}** advanced for tuning had "
        f"PR-AUC `{weighted_choice['pr_auc_mean']:.4f} ± {weighted_choice['pr_auc_std']:.4f}`. "
        f"Relative to the unweighted {unweighted_choice.name} that led PR-AUC, the weighted "
        f"variant delivered recall `{weighted_choice['recall_mean']:.4f}` vs. "
        f"`{unweighted_choice['recall_mean']:.4f}` and F1 `{weighted_choice['f1_mean']:.4f}` "
        f"vs. `{unweighted_choice['f1_mean']:.4f}`; its PR-AUC deficit was only "
        f"`{pr_auc_leader['pr_auc_mean'] - weighted_choice['pr_auc_mean']:.4f}` with essentially "
        f"the same ROC-AUC (`{weighted_choice['roc_auc_mean']:.4f}` vs. "
        f"`{unweighted_choice['roc_auc_mean']:.4f}`). Because this academic task prioritizes "
        f"PHA recall and F1 over ranking alone, the weighted model was selected for tuning and "
        f"final evaluation; within the weighted models, {weighted_f1_leader.name} also had "
        f"the highest mean F1 (`{weighted_f1_leader['f1_mean']:.4f}`). The highest weighted "
        f"recall belonged to {recall_leader.name} "
        f"(`{recall_leader['recall_mean']:.4f}`), but its PR-AUC was "
        f"`{recall_leader['pr_auc_mean']:.4f}`, so no single metric determined the choice. "
        f"The most-frequent baseline reached accuracy `{dummy_cv['accuracy_mean']:.4f}` while "
        f"detecting no PHAs (recall and F1 = `0.0000`), illustrating why accuracy alone is not "
        "evidence of model superiority.",
        "",
        "## 3. Class-Imbalance Comparison",
        "",
        _markdown_table(_cv_summary_view(imbalance_comparison)),
        "",
    ]

    for model_name in sorted(set(weighted.index).intersection(unweighted.index)):
        w_row = weighted.loc[model_name]
        u_row = unweighted.loc[model_name]
        lines.append(
            f"- `{model_name}`: weighted minus unweighted PR-AUC = "
            f"`{w_row['pr_auc_mean'] - u_row['pr_auc_mean']:+.4f}`, "
            f"recall = `{w_row['recall_mean'] - u_row['recall_mean']:+.4f}`, "
            f"F1 = `{w_row['f1_mean'] - u_row['f1_mean']:+.4f}`; "
            f"KNN has no `class_weight` parameter and was evaluated once."
        )

    lines.extend(
        [
            "",
            "No SMOTE, oversampling, or undersampling was applied before splitting or "
            "to validation/test data. Future work may investigate resampling strictly "
            "inside training-fold pipelines (for example, `imblearn.pipeline.Pipeline`).",
            "",
            "## 4. Feature Configurations and Circular Encoding",
            "",
            _markdown_table(_cv_summary_view(ablation_comparison)),
            "",
        ]
    )

    if "strict" in ablation_best.index:
        strict_best = ablation_best.loc["strict"]
        for label, description in config_pairs:
            if label not in ablation_best.index:
                continue
            candidate = ablation_best.loc[label]
            lines.append(
                f"- **{label}** ({description}): best PR-AUC "
                f"`{candidate['pr_auc_mean']:.4f}` vs. strict "
                f"`{strict_best['pr_auc_mean']:.4f}` "
                f"(`{candidate['pr_auc_mean'] - strict_best['pr_auc_mean']:+.4f}`), "
                f"F1 `{candidate['f1_mean']:.4f}` vs. `{strict_best['f1_mean']:.4f}` "
                f"(`{candidate['f1_mean'] - strict_best['f1_mean']:+.4f}`)."
            )

    circular_notes: list[str] = []
    if circular_rf is not None:
        circular_notes = [
            f"`strict_circular_sincos` Random Forest achieved PR-AUC "
            f"`{circular_rf['pr_auc_mean']:.4f}` and F1 `{circular_rf['f1_mean']:.4f}` in "
            "training cross-validation only. This experiment was not evaluated on the final "
            "holdout test set, so its generalization performance remains unconfirmed.",
        ]

    lines.extend(
        [
            "",
            *circular_notes,
            "",
            "Configuration B (`diameter`) must be treated as a potentially "
            "target-proxy-contaminated experiment rather than a leakage-free configuration: "
            "`diameter_km_min` is deterministically derived from `absolute_magnitude_h`, "
            "which jointly defines the PHA label. Its elevated metrics are therefore not "
            "evidence of a deployable leakage-resistant model. Close-approach variables are "
            "event-specific measurements of one cataloged encounter rather than invariant "
            "asteroid properties, and `orbit_uncertainty` may reflect observational "
            "follow-up/tracking effort and catalog bias, so its association with PHA status "
            "must be interpreted cautiously.",
            "",
            "## 5. Hyperparameter Optimization",
            "",
            "The two class-weighted Configuration A models with the highest training-CV "
            "mean PR-AUC were tuned on training data only with group-aware five-fold CV, "
            "using `average_precision` (PR-AUC) as the selection metric because it "
            "emphasizes minority-class ranking and is not dominated by true negatives. "
            "Class-weighted Random Forest was preferred over the marginally higher-PR-AUC "
            "unweighted variant because its recall and F1 were substantially better, as "
            "documented in Section 2.",
            "",
            _markdown_table(tuning_results),
            "",
            f"Selected model: **{best_tuning['model']}** with best CV PR-AUC "
            f"`{best_tuning['tuned_cv_pr_auc']:.4f}` and parameters "
            f"`{best_params_md}`.",
            "",
            "Final candidates were restricted to the pre-specified primary "
            "leakage-resistant configuration. Exploratory ablations, including circular "
            "encoding, remain training-only evidence so that final selection is not "
            "driven by multiple comparisons and saved artifacts share one feature contract.",
            "",
            "## 6. Final Holdout Evaluation",
            "",
            "Selected models were fitted on the complete training partition and "
            "evaluated **once** on the untouched holdout partition at the default "
            "decision threshold. No holdout result was used to revise hyperparameters, "
            "features, or thresholds.",
            "",
            _markdown_table(holdout_results),
            "",
            f"The selected **{best_metadata['selected_model_name']}** achieved holdout "
            f"PR-AUC `{best_holdout['pr_auc']:.4f}`, recall `{best_holdout['recall']:.4f}`, "
            f"F1 `{best_holdout['f1']:.4f}`, and accuracy `{best_holdout['accuracy']:.4f}` "
            f"versus dummy baseline PR-AUC `{dummy_holdout['pr_auc']:.4f}`, recall "
            f"`{dummy_holdout['recall']:.4f}`, F1 `{dummy_holdout['f1']:.4f}`, and accuracy "
            f"`{dummy_holdout['accuracy']:.4f}`.",
            "",
            f"Accuracy was not used alone to claim superiority: {holdout_accuracy_leader['model']} "
            f"had the highest holdout accuracy (`{holdout_accuracy_leader['accuracy']:.4f}`) "
            f"but recall `{holdout_accuracy_leader['recall']:.4f}` and PR-AUC "
            f"`{holdout_accuracy_leader['pr_auc']:.4f}`, whereas the selected model detected "
            f"PHA cases with recall `{best_holdout['recall']:.4f}` and PR-AUC "
            f"`{best_holdout['pr_auc']:.4f}`. The dummy baseline's near-majority accuracy "
            "produced zero PHA detections.",
            "",
            "## 7. Reproducibility and Leakage Verification",
            "",
            _markdown_table(
                pd.DataFrame(
                    [
                        {"check": key, "result": "PASS" if bool(value) else "FAIL"}
                        for key, value in verification.items()
                    ]
                )
            ),
            "",
            "## 8. Post-Execution Reporting Corrections",
            "",
            *[
                line
                for correction in (
                    reporting_corrections or ["No post-execution reporting corrections were required."]
                )
                for line in (correction, "")
            ],
            "## 9. Limitations",
            "",
            "- Results are conditional on one group-aware outer split and "
            "`random_state=42`; a different split may yield different estimates.",
            "- PR-AUC depends on the 10.57% positive prevalence and does not by itself "
            "establish calibration or an operational decision threshold.",
            "- The holdout partition is a single catalog snapshot; temporal drift, "
            "observational selection effects, and label noise (47 boundary discrepancies "
            "documented in Phase 2) remain possible.",
            "- SVM scores are decision-function values rather than calibrated "
            "probabilities; PR-AUC and ROC-AUC use ranking only.",
            "- The circular-encoding improvement observed in training CV was not "
            "promoted to the holdout evaluation and therefore remains unconfirmed.",
            "- Predictive skill on NASA's existing labels is distinct from scientific "
            "hazard characterization or planetary-defence operations.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _parse_markdown_table(text: str, heading: str, next_heading: str) -> list[list[str]]:
    """Extract data rows from one Markdown table in a previously generated report."""
    section = text.split(heading, 1)[1].split(next_heading, 1)[0]
    rows: list[list[str]] = []
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        if cells and all(set(cell) <= set("- ") for cell in cells):
            continue
        rows.append(cells)
    return rows[1:] if rows else []


def apply_reporting_corrections(
    reports_dir: Path,
    figures_dir: Path,
    processed_dir: Path,
    models_dir: Path,
) -> dict[str, Any]:
    """Correct Phase 3 reporting artifacts from saved results without retraining."""
    comparison_path = reports_dir / "model_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    metric_cols = [
        column
        for column in comparison.columns
        if column.endswith(("_mean", "_std"))
    ]
    weighted_frame = comparison[
        comparison["configuration"] == "strict (class_weight=balanced)"
    ].set_index("model")
    alias_frame = comparison[
        (comparison["configuration"] == "strict")
        & (comparison["model"] != "Dummy (Most Frequent)")
    ].set_index("model")

    duplicate_models: list[str] = []
    for model_name, row in alias_frame.iterrows():
        if model_name in weighted_frame.index and np.allclose(
            row[metric_cols].to_numpy(dtype=float),
            weighted_frame.loc[model_name, metric_cols].to_numpy(dtype=float),
        ):
            duplicate_models.append(str(model_name))

    corrected = comparison[
        ~(
            (comparison["configuration"] == "strict")
            & (comparison["model"].isin(duplicate_models))
        )
    ].copy()
    dummy_mask = (corrected["configuration"] == "strict") & (
        corrected["model"] == "Dummy (Most Frequent)"
    )
    corrected.loc[dummy_mask, "configuration"] = "strict (dummy baseline)"
    corrected.to_csv(comparison_path, index=False)

    baseline_comparison = corrected[
        corrected["configuration"].isin(
            [
                "strict (dummy baseline)",
                "strict (class_weight=balanced)",
                "strict (unweighted)",
            ]
        )
    ].copy()
    imbalance_comparison = corrected[
        corrected["configuration"].isin(
            ["strict (class_weight=balanced)", "strict (unweighted)"]
        )
    ].copy()
    baseline_labels = {
        "strict",
        "strict (dummy baseline)",
        "strict (class_weight=balanced)",
        "strict (unweighted)",
    }
    ablation_models = set(
        corrected.loc[~corrected["configuration"].isin(baseline_labels), "model"].unique()
    )
    strict_alias = corrected[
        (corrected["configuration"] == "strict (class_weight=balanced)")
        & (corrected["model"].isin(ablation_models))
    ].copy()
    strict_alias["configuration"] = "strict"
    ablation_comparison = pd.concat(
        [strict_alias, corrected[~corrected["configuration"].isin(baseline_labels)]],
        ignore_index=True,
    )

    summary_path = reports_dir / "model_development_summary.md"
    summary_text = summary_path.read_text(encoding="utf-8")
    tuning_rows: list[dict[str, Any]] = []
    for cells in _parse_markdown_table(
        summary_text,
        "## 5. Hyperparameter Optimization",
        "## 6. Final Holdout Evaluation",
    ):
        if len(cells) >= 4:
            tuning_rows.append(
                {
                    "model": cells[0],
                    "untuned_cv_pr_auc": float(cells[1]),
                    "tuned_cv_pr_auc": float(cells[2]),
                    "best_params": ast.literal_eval(cells[3]),
                }
            )
    verification = {
        cells[0]: cells[1] == "PASS"
        for cells in _parse_markdown_table(
            summary_text,
            "## 7. Reproducibility and Leakage Verification",
            "## 8.",
        )
        if len(cells) >= 2
    }

    split_frame = pd.read_csv(processed_dir / "train_test_split_groups.csv")
    split_summary_rows: list[dict[str, Any]] = []
    for label, partition in [
        ("Train (80% target)", "train"),
        ("Holdout Test (20% target)", "test"),
    ]:
        part = split_frame[split_frame["split"] == partition]
        n_rows = len(part)
        n_pha = int(part[TARGET_COL].sum())
        split_summary_rows.append(
            {
                "partition": label,
                "samples": n_rows,
                "share_pct": round(n_rows / len(split_frame) * 100, 2),
                "unique_groups": int(part["orbital_group_id"].nunique()),
                "pha_true": n_pha,
                "pha_false": n_rows - n_pha,
                "pha_pct": round(n_pha / n_rows * 100, 2),
            }
        )
    split_summary = pd.DataFrame(split_summary_rows)

    best_metadata = joblib.load(models_dir / "spaceguard_best_model.joblib")["metadata"]
    holdout_results = pd.read_csv(reports_dir / "test_evaluation.csv")

    corrections: list[str] = []
    if duplicate_models:
        corrections.append(
            "A genuine reporting-generation bug was found in `model_comparison.csv`: "
            + ", ".join(f"**{name}**" for name in duplicate_models)
            + " appeared both as `strict (class_weight=balanced)` and as `strict` with "
            "bit-identical cross-validation metrics. The ablation loop re-evaluated the "
            "primary weighted strict configuration to obtain a comparison baseline, and "
            "the comparison CSV concatenated both views without deduplication."
        )
    corrections.extend(
        [
            "The three `strict` alias rows were removed from `model_comparison.csv`, and "
            "the dummy baseline row was relabeled `strict (dummy baseline)` to avoid "
            "confusing it with the removed alias. The `strict` rows retained in the "
            "Section 4 ablation table are an intentional baseline label for the same "
            "weighted strict measurements, not separate experiments.",
            "No fold measurement, split assignment, holdout result, or fitted artifact "
            "was changed. `cross_validation_results.csv`, `test_evaluation.csv`, and all "
            "model artifacts remain byte-identical to the executed run; corrected figures "
            "were replotted only from saved training-CV comparison data.",
            "No models were retrained, no thresholds were tuned, and the holdout partition "
            "was not used for any new experiment during this correction.",
        ]
    )

    write_model_development_summary(
        output_path=summary_path,
        split_summary=split_summary,
        baseline_comparison=baseline_comparison,
        imbalance_comparison=imbalance_comparison,
        ablation_comparison=ablation_comparison,
        tuning_results=pd.DataFrame(tuning_rows),
        holdout_results=holdout_results,
        best_metadata=best_metadata,
        verification=verification,
        xgboost_installed=importlib.util.find_spec("xgboost") is not None,
        reporting_corrections=corrections,
    )

    plot_frame = baseline_comparison.copy()

    def _display_label(row: pd.Series) -> str:
        if row["model"] == "Dummy (Most Frequent)":
            return "Dummy baseline"
        weight_label = (
            "weighted"
            if row["configuration"] == "strict (class_weight=balanced)"
            else "unweighted"
        )
        return f"{row['model']} ({weight_label})"

    plot_frame["display_model"] = plot_frame.apply(_display_label, axis=1)
    melted = plot_frame.melt(
        id_vars="display_model",
        value_vars=["precision_mean", "recall_mean", "f1_mean"],
        var_name="metric",
        value_name="score",
    )
    melted["metric"] = melted["metric"].str.replace("_mean", "", regex=False).str.upper()

    fig, ax = plt.subplots(figsize=(12, 5.4))
    sns.barplot(
        data=melted,
        x="display_model",
        y="score",
        hue="metric",
        palette=["#2b6cb0", "#d95f02", "#2f855a"],
        ax=ax,
    )
    ax.set_title("5-Fold Group CV: Precision, Recall and F1 (Configuration A)")
    ax.set_xlabel("Model and class-weight setting")
    ax.set_ylabel("Score (Positive Class: PHA)")
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()
    metrics_figure = figures_dir / "cv_metrics_comparison.png"
    fig.savefig(metrics_figure, dpi=150, bbox_inches="tight")
    plt.close(fig)

    pr_frame = plot_frame.sort_values("pr_auc_mean", ascending=True)
    bar_colors = [
        "#a0aec0"
        if configuration == "strict (dummy baseline)"
        else "#2b6cb0"
        if configuration == "strict (class_weight=balanced)"
        else "#d95f02"
        for configuration in pr_frame["configuration"]
    ]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.barh(
        pr_frame["display_model"],
        pr_frame["pr_auc_mean"],
        xerr=pr_frame["pr_auc_std"],
        color=bar_colors,
        capsize=4,
    )
    ax.set_title("5-Fold Group CV: PR-AUC by Class-Weight Setting (Configuration A)")
    ax.set_xlabel("PR-AUC (mean ± std across 5 folds)")
    ax.set_xlim(0, 1.0)
    for index, value in enumerate(pr_frame["pr_auc_mean"]):
        ax.text(value + 0.02, index, f"{value:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    pr_figure = figures_dir / "cv_pr_auc_comparison.png"
    fig.savefig(pr_figure, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "duplicate_models_removed": duplicate_models,
        "rows_before": len(comparison),
        "rows_after": len(corrected),
        "summary_path": str(summary_path),
        "figures_updated": [str(metrics_figure), str(pr_figure)],
    }
