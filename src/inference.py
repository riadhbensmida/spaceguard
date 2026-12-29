"""Model loading and prediction for SpaceGuard."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import (
    DEFAULT_DECISION_THRESHOLD,
    EXPECTED_FEATURES,
    MODEL_PATH,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
)
from src.validation import validate_input


class ModelLoadError(RuntimeError):
    """Raised when the saved model artifact cannot be loaded."""


def _resolve_model_path(model_path: str | Path | None = None) -> Path:
    path = Path(model_path) if model_path is not None else MODEL_PATH
    if not path.is_absolute():
        path = (Path(__file__).resolve().parents[1] / path).resolve()
    return path


@lru_cache(maxsize=4)
def load_model_artifact(model_path: str | Path | None = None) -> dict[str, Any]:
    """Load and minimally validate the saved model artifact."""
    path = _resolve_model_path(model_path)
    if not path.exists():
        raise ModelLoadError(
            f"Model artifact not found: {path}. "
            "Expected the tuned strict Random Forest artifact (spaceguard_best_model.joblib)."
        )
    try:
        artifact = joblib.load(path)
    except Exception as exc:  # pragma: no cover - defensive
        raise ModelLoadError(f"Failed to load model artifact: {path}") from exc

    if not isinstance(artifact, dict) or "pipeline" not in artifact or "metadata" not in artifact:
        raise ModelLoadError("Invalid model artifact: expected dict with 'pipeline' and 'metadata'.")
    pipeline = artifact["pipeline"]
    metadata = artifact["metadata"]
    if not hasattr(pipeline, "predict") or not hasattr(pipeline, "predict_proba"):
        raise ModelLoadError("Invalid pipeline: missing predict/predict_proba.")
    if not isinstance(metadata, dict) or "feature_names" not in metadata:
        raise ModelLoadError("Invalid artifact metadata: missing feature_names.")
    return artifact


def get_expected_features(artifact: dict[str, Any] | None = None) -> list[str]:
    art = artifact or load_model_artifact()
    features = art["metadata"].get("feature_names")
    if not isinstance(features, list) or not all(isinstance(f, str) for f in features):
        raise ModelLoadError("Artifact metadata feature_names must be a list of strings.")
    return list(features)


def build_input_frame(
    payload: dict[str, Any],
    expected_features: list[str] | None = None,
) -> pd.DataFrame:
    expected = list(expected_features or EXPECTED_FEATURES)
    cleaned = validate_input(payload, expected_features=expected)
    return pd.DataFrame([[cleaned[name] for name in expected]], columns=expected)


def predict(
    payload: dict[str, Any],
    *,
    model_path: str | Path | None = None,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> dict[str, Any]:
    """Validate input, run the saved pipeline, and return a structured result."""
    if not isinstance(threshold, (int, float)) or not (0.0 < float(threshold) < 1.0):
        raise ValueError("threshold must be a number between 0 and 1 (exclusive).")
    threshold = float(threshold)

    artifact = load_model_artifact(model_path)
    pipeline = artifact["pipeline"]
    metadata = artifact["metadata"]
    expected = get_expected_features(artifact)
    frame = build_input_frame(payload, expected_features=expected)

    probabilities = pipeline.predict_proba(frame)
    if probabilities.shape != (1, 2):
        raise ModelLoadError(f"Unexpected predict_proba shape: {probabilities.shape}")
    classes = list(getattr(pipeline, "classes_", [0, 1]))
    if 1 not in classes or 0 not in classes:
        raise ModelLoadError(f"Pipeline classes must include 0 and 1; got {classes}.")

    idx_non_pha = classes.index(0)
    idx_pha = classes.index(1)
    p_non_pha = float(probabilities[0, idx_non_pha])
    p_pha = float(probabilities[0, idx_pha])
    total = p_non_pha + p_pha
    if not (0.999 <= total <= 1.001):
        raise ModelLoadError(f"Class probabilities do not sum to 1: {total}")

    predicted_flag = p_pha >= threshold
    predicted_class = 1 if predicted_flag else 0
    result = {
        "predicted_class": predicted_class,
        "predicted_label": POSITIVE_LABEL if predicted_class == 1 else NEGATIVE_LABEL,
        "pha_probability": p_pha,
        "non_pha_probability": p_non_pha,
        "threshold": threshold,
        "threshold_is_default": abs(threshold - DEFAULT_DECISION_THRESHOLD) < 1e-12,
        "default_threshold": DEFAULT_DECISION_THRESHOLD,
        "model_name": metadata.get("selected_model_name", "Random Forest (Tuned)"),
        "configuration": metadata.get("configuration", "strict"),
        "feature_names": expected,
        "input_row": frame.iloc[0].to_dict(),
    }
    return result


def predict_from_frame(
    frame: pd.DataFrame,
    *,
    model_path: str | Path | None = None,
    threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> dict[str, Any]:
    """Convenience wrapper for a single-row DataFrame with exact columns."""
    if not isinstance(frame, pd.DataFrame) or len(frame) != 1:
        raise ValidationError("Input must be a single-row pandas DataFrame.")
    payload = frame.iloc[0].to_dict()
    return predict(payload, model_path=model_path, threshold=threshold)

