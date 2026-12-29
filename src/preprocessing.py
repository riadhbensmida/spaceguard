"""Reusable data preprocessing utilities and feature configurations for SpaceGuard."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler


TARGET_COL = "is_potentially_hazardous"

# Identifiers, sequential orbit counters, and zero-variance constants (Section C)
IRRELEVANT_AND_CONSTANT_COLS: list[str] = [
    "neo_reference_id",
    "id",
    "name",
    "orbit_id",
    "orbiting_body",
    "equinox",
]

# Direct target-defining criteria and separate NASA monitoring flag (Section D)
DIRECT_LEAKAGE_COLS: list[str] = [
    "minimum_orbit_intersection",
    "absolute_magnitude_h",
]
SENTRY_COL = "is_sentry"

# Catalog dates and reference Julian epochs that reflect observation history/timing (Section G)
CATALOG_DATE_EPOCH_COLS: list[str] = [
    "close_approach_date",
    "epoch_date_close_approach",
    "orbit_determination_date",
    "epoch_osculation",
    "perihelion_time",
]

# Redundant unit conversions / upper-bound diameter duplicates (Sections E & F)
REDUNDANT_UNIT_COLS: list[str] = [
    "diameter_km_max",
    "diameter_m_min",
    "diameter_m_max",
    "diameter_miles_min",
    "diameter_miles_max",
    "diameter_feet_min",
    "diameter_feet_max",
    "velocity_kph",
    "miss_distance_lunar",
    "miss_distance_km",
    "miss_distance_miles",
]

# Scientific feature groups (Section G)
ORBITAL_FEATURES: list[str] = [
    "eccentricity",
    "semi_major_axis",
    "inclination",
    "ascending_node_longitude",
    "orbital_period",
    "perihelion_distance",
    "perihelion_argument",
    "aphelion_distance",
    "mean_anomaly",
    "mean_motion",
    "jupiter_tisserand_invariant",
]

CLOSE_APPROACH_FEATURES: list[str] = [
    "velocity_kps",
    "miss_distance_astronomical",
]

PHYSICAL_FEATURES: list[str] = [
    "diameter_km_min",
]

OBSERVATIONAL_METADATA_FEATURES: list[str] = [
    "orbit_uncertainty",
]

# Heavily right-skewed positive features (|skewness| > 1.0) suitable for log1p (Section H)
LOG1P_CANDIDATE_FEATURES: list[str] = [
    "diameter_km_min",
    "inclination",
    "orbital_period",
]

# Circular angular orbital elements measured in degrees [0, 360)
CIRCULAR_ANGLE_FEATURES: list[str] = [
    "ascending_node_longitude",
    "perihelion_argument",
    "mean_anomaly",
]

# Feature configurations exported in Phase 2 (Sections E, G, J)
FEATURE_CONFIGS: dict[str, list[str]] = {
    "strict": ORBITAL_FEATURES + CLOSE_APPROACH_FEATURES + OBSERVATIONAL_METADATA_FEATURES,
    "diameter": (
        PHYSICAL_FEATURES
        + ORBITAL_FEATURES
        + CLOSE_APPROACH_FEATURES
        + OBSERVATIONAL_METADATA_FEATURES
    ),
    "strict_no_approach": ORBITAL_FEATURES + OBSERVATIONAL_METADATA_FEATURES,
}

# Experimental ablation configurations excluding observational metadata (orbit_uncertainty)
ABLATION_FEATURE_CONFIGS: dict[str, list[str]] = {
    "strict_no_uncertainty": ORBITAL_FEATURES + CLOSE_APPROACH_FEATURES,
    "strict_no_approach_no_uncertainty": list(ORBITAL_FEATURES),
}

CONFIG_FILENAMES: dict[str, str] = {
    "strict": "spaceguard_strict.csv",
    "diameter": "spaceguard_diameter.csv",
    "strict_no_approach": "spaceguard_strict_no_approach.csv",
}


def load_raw_dataset(data_path: Path) -> pd.DataFrame:
    """Load the immutable raw SpaceGuard dataset from CSV."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Raw dataset not found at: {data_path}")
    return pd.read_csv(data_path)


def audit_target_rule_mismatches(
    df: pd.DataFrame,
    moid_threshold: float = 0.05,
    h_threshold: float = 22.0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compare stored PHA labels against the official (MOID <= 0.05 & H <= 22.0) rule."""
    official_rule = (
        (df["minimum_orbit_intersection"] <= moid_threshold)
        & (df["absolute_magnitude_h"] <= h_threshold)
    )
    mismatches = df[official_rule != df[TARGET_COL]].copy()
    mismatches["official_rule_pred"] = official_rule[official_rule != df[TARGET_COL]]

    summary = {
        "total_rows": len(df),
        "matches": int((official_rule == df[TARGET_COL]).sum()),
        "total_mismatches": len(mismatches),
        "actual_true_rule_false": int(((df[TARGET_COL] == True) & (~official_rule)).sum()),  # noqa: E712
        "actual_false_rule_true": int(((df[TARGET_COL] == False) & official_rule).sum()),  # noqa: E712
    }
    return mismatches, summary


def build_feature_dataset(
    df: pd.DataFrame,
    config_name: str,
    include_target: bool = True,
) -> pd.DataFrame:
    """Select the exact columns for a named SpaceGuard feature configuration."""
    if config_name not in FEATURE_CONFIGS:
        raise ValueError(
            f"Unknown config '{config_name}'. Available: {list(FEATURE_CONFIGS)}"
        )
    selected_cols = list(FEATURE_CONFIGS[config_name])
    if include_target:
        selected_cols.append(TARGET_COL)
    return df[selected_cols].copy()


def _circular_feature_names_out(_transformer: Any, input_features: Any) -> np.ndarray:
    """Return picklable sine/cosine feature names for FunctionTransformer."""
    names = [
        out_name
        for col in input_features
        for out_name in (f"{col}_sin", f"{col}_cos")
    ]
    return np.asarray(names, dtype=object)


def encode_circular_angles(
    df: pd.DataFrame,
    angle_cols: list[str] | None = None,
    drop_original: bool = True,
) -> pd.DataFrame:
    """Encode degree-based circular angles into continuous sine/cosine pairs.

    Preserves 0/360-degree wrap-around continuity for models sensitive to linear
    scaling or Euclidean distances.
    """
    cols = [c for c in (angle_cols or CIRCULAR_ANGLE_FEATURES) if c in df.columns]
    encoded = df.copy()
    for col in cols:
        radians = np.deg2rad(encoded[col].astype(float))
        encoded[f"{col}_sin"] = np.sin(radians)
        encoded[f"{col}_cos"] = np.cos(radians)
    if drop_original and cols:
        encoded = encoded.drop(columns=cols)
    return encoded


def compute_feature_group_ids(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    decimals: int = 10,
) -> pd.Series:
    """Generate deterministic SHA-256 group IDs from feature vectors for StratifiedGroupKFold.

    Rows sharing identical values across `feature_cols` receive the same group ID so
    re-designated or feature-identical asteroids stay in the same fold/split. The
    returned Series should be kept separate from model input features `X`.
    """
    cols = feature_cols if feature_cols is not None else [c for c in df.columns if c != TARGET_COL]

    def _hash_row(values: tuple[Any, ...]) -> str:
        formatted = "|".join(
            f"{float(v):.{decimals}f}" if isinstance(v, (int, float, np.number)) else str(v)
            for v in values
        )
        return hashlib.sha256(formatted.encode("utf-8")).hexdigest()[:16]

    hashes = [_hash_row(row) for row in df[cols].itertuples(index=False, name=None)]
    return pd.Series(hashes, index=df.index, name="feature_group_id")


def build_preprocessing_pipeline(
    feature_names: list[str],
    apply_log1p: bool = True,
    scaler: str = "standard",
    encode_circular: bool = False,
) -> ColumnTransformer:
    """Build an unfitted scikit-learn ColumnTransformer for Phase 3 training pipelines.

    Stateless log1p is assigned only to heavily right-skewed positive features present
    in `feature_names` when scaling is enabled (`scaler` in {'standard', 'robust'}).
    Use `scaler='none'` for tree-based models that do not require feature scaling.
    When `encode_circular=True`, degree-based circular features are transformed via
    sine/cosine encoding instead of linear scaling. Scalers remain unfitted here so
    they are fit strictly on training folds after splitting.
    """
    scaler_map: dict[str, Any] = {
        "standard": StandardScaler,
        "robust": RobustScaler,
        "none": None,
    }
    if scaler not in scaler_map:
        raise ValueError(f"Unsupported scaler '{scaler}'. Choose from {list(scaler_map)}.")

    scaler_cls = scaler_map[scaler]
    circular_cols = (
        [c for c in CIRCULAR_ANGLE_FEATURES if c in feature_names]
        if encode_circular
        else []
    )
    log_cols = (
        [c for c in LOG1P_CANDIDATE_FEATURES if c in feature_names]
        if (apply_log1p and scaler_cls is not None)
        else []
    )
    linear_cols = [c for c in feature_names if c not in log_cols and c not in circular_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if log_cols:
        log_pipe = Pipeline(
            steps=[
                (
                    "log1p",
                    FunctionTransformer(
                        np.log1p,
                        validate=False,
                        feature_names_out="one-to-one",
                    ),
                ),
                ("scaler", scaler_cls()),
            ]
        )
        transformers.append(("log1p_scaled", log_pipe, log_cols))

    if circular_cols:
        transformers.append(
            (
                "circular_sin_cos",
                FunctionTransformer(
                    encode_circular_angles,
                    kw_args={"angle_cols": circular_cols, "drop_original": True},
                    validate=False,
                    feature_names_out=_circular_feature_names_out,
                ),
                circular_cols,
            )
        )

    if linear_cols:
        step_name = "linear_scaled" if scaler_cls is not None else "passthrough_features"
        step_obj = scaler_cls() if scaler_cls is not None else "passthrough"
        transformers.append((step_name, step_obj, linear_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def validate_processed_dataset(
    processed_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    config_name: str,
) -> dict[str, Any]:
    """Run integrity checks on a processed dataset prior to Phase 3."""
    feature_cols = [c for c in processed_df.columns if c != TARGET_COL]
    forbidden_strict = set(
        IRRELEVANT_AND_CONSTANT_COLS
        + DIRECT_LEAKAGE_COLS
        + [SENTRY_COL]
        + CATALOG_DATE_EPOCH_COLS
        + REDUNDANT_UNIT_COLS
    )
    if config_name != "diameter":
        forbidden_strict.update(PHYSICAL_FEATURES)
    if config_name == "strict_no_approach":
        forbidden_strict.update(CLOSE_APPROACH_FEATURES)

    leaked_present = sorted(forbidden_strict.intersection(feature_cols))
    n_missing = int(processed_df.isna().sum().sum())
    num_df = processed_df.select_dtypes(include=[np.number])
    n_infinite = int(np.isinf(num_df.to_numpy()).sum()) if not num_df.empty else 0
    target_preserved = bool((processed_df[TARGET_COL].values == raw_df[TARGET_COL].values).all())
    feature_dups = int(processed_df.duplicated().sum())

    return {
        "config": config_name,
        "rows": len(processed_df),
        "cols": processed_df.shape[1],
        "n_features": len(feature_cols),
        "missing_values": n_missing,
        "infinite_values": n_infinite,
        "target_preserved": target_preserved,
        "forbidden_cols_present": leaked_present,
        "feature_duplicate_rows": feature_dups,
        "passed": (
            n_missing == 0
            and n_infinite == 0
            and target_preserved
            and len(leaked_present) == 0
            and len(processed_df) == len(raw_df)
        ),
    }


def save_processed_datasets(df: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    """Generate and save all three processed SpaceGuard dataset CSVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, Path] = {}
    for config_name, filename in CONFIG_FILENAMES.items():
        processed = build_feature_dataset(df, config_name=config_name, include_target=True)
        out_path = output_dir / filename
        processed.to_csv(out_path, index=False)
        saved_paths[config_name] = out_path
    return saved_paths
