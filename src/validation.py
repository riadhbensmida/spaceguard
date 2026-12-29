"""Input validation for SpaceGuard inference."""

from __future__ import annotations

import math
from typing import Any

from src.config import EXPECTED_FEATURES, FEATURE_SCHEMA_BY_NAME


class ValidationError(ValueError):
    """Raised when user input is invalid for inference."""


def _coerce_number(name: str, value: Any) -> float:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        raise ValidationError(f"{name}: value is required.")
    if isinstance(value, bool):
        raise ValidationError(f"{name}: boolean values are not valid numeric inputs.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name}: must be a valid number.") from exc
    if not math.isfinite(number):
        raise ValidationError(f"{name}: infinite or NaN values are not allowed.")
    return number


def validate_feature_value(name: str, value: Any) -> int | float:
    if name not in FEATURE_SCHEMA_BY_NAME:
        raise ValidationError(f"Unexpected feature: {name}.")
    spec = FEATURE_SCHEMA_BY_NAME[name]
    number = _coerce_number(name, value)

    if spec["dtype"] == "int":
        if not number.is_integer():
            raise ValidationError(f"{name}: must be an integer (NASA orbit uncertainty code 0-9).")
        number = int(number)

    minimum = spec.get("min")
    maximum = spec.get("max")
    min_exclusive = spec.get("min_exclusive")
    max_exclusive = spec.get("max_exclusive")

    if minimum is not None and number < minimum:
        raise ValidationError(f"{name}: must be >= {minimum} {spec['unit']}.")
    if min_exclusive is not None and number <= min_exclusive:
        raise ValidationError(f"{name}: must be > {min_exclusive} {spec['unit']}.")
    if maximum is not None and number > maximum:
        raise ValidationError(f"{name}: must be <= {maximum} {spec['unit']}.")
    if max_exclusive is not None and number >= max_exclusive:
        raise ValidationError(f"{name}: must be < {max_exclusive} {spec['unit']}.")
    return number


def validate_input(payload: dict[str, Any], expected_features: list[str] | None = None) -> dict[str, int | float]:
    """Validate and return a clean feature dict in expected order."""
    if not isinstance(payload, dict):
        raise ValidationError("Input payload must be a dictionary of feature values.")

    expected = list(expected_features or EXPECTED_FEATURES)
    payload_keys = list(payload.keys())
    expected_set = set(expected)
    payload_set = set(payload_keys)

    missing = [name for name in expected if name not in payload_set]
    extra = [name for name in payload_keys if name not in expected_set]
    errors: list[str] = []
    if missing:
        errors.append(f"Missing required features: {missing}.")
    if extra:
        errors.append(f"Unexpected features: {extra}.")
    if len(payload_keys) != len(expected):
        errors.append(
            f"Expected exactly {len(expected)} features; received {len(payload_keys)}."
        )
    if errors:
        raise ValidationError(" ".join(errors))

    cleaned: dict[str, int | float] = {}
    for name in expected:
        cleaned[name] = validate_feature_value(name, payload[name])
    return cleaned

