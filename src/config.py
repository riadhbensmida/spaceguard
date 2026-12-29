"""Application configuration and feature schema for SpaceGuard."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ASSETS_DIR = PROJECT_ROOT / "assets"

MODEL_PATH = MODELS_DIR / "spaceguard_best_model.joblib"
STRICT_DATA_PATH = PROCESSED_DATA_DIR / "spaceguard_strict.csv"
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / "feature_importance.csv"
THRESHOLD_ANALYSIS_PATH = REPORTS_DIR / "threshold_analysis.csv"
CALIBRATION_RESULTS_PATH = REPORTS_DIR / "calibration_results.csv"
TEST_EVALUATION_PATH = REPORTS_DIR / "test_evaluation.csv"
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
CV_RESULTS_PATH = REPORTS_DIR / "cross_validation_results.csv"
ERROR_ANALYSIS_PATH = REPORTS_DIR / "error_analysis.csv"

CONFUSION_FIGURE = FIGURES_DIR / "phase4_holdout_confusion_matrix.png"
PR_CURVE_FIGURE = FIGURES_DIR / "phase4_training_oof_pr_curve.png"
ROC_PR_TEST_FIGURE = FIGURES_DIR / "test_roc_pr_curves.png"
CALIBRATION_FIGURE = FIGURES_DIR / "phase4_reliability_diagram.png"
FEATURE_IMPORTANCE_FIGURE = FIGURES_DIR / "phase4_global_feature_importance.png"
ORBIT_UNCERTAINTY_FIGURE = FIGURES_DIR / "phase4_orbit_uncertainty.png"
LOCAL_EXPLANATIONS_FIGURE = FIGURES_DIR / "phase4_local_explanations.png"

DEFAULT_DECISION_THRESHOLD = 0.5
EXPERIMENTAL_THRESHOLD = 0.40
EXPERIMENTAL_THRESHOLD_NOTE = (
    "Experimental operating point selected from training-only out-of-fold (OOF) "
    "analysis; not the saved classifier's default and not a NASA hazard threshold."
)

TARGET_NAME = "is_potentially_hazardous"
POSITIVE_LABEL = "Potentially Hazardous (PHA)"
NEGATIVE_LABEL = "Non-Hazardous (Non-PHA)"

FEATURE_SCHEMA = [
    {"name": "eccentricity", "label": "Eccentricity", "group": "Orbital shape and size", "unit": "dimensionless", "dtype": "float", "min": 0.0, "max": 1.0, "description": "Orbital shape (0 circular, closer to 1 highly elongated)."},
    {"name": "semi_major_axis", "label": "Semi-major axis", "group": "Orbital shape and size", "unit": "AU", "dtype": "float", "min_exclusive": 0.0, "max": 100.0, "description": "Half the longest diameter of the orbit."},
    {"name": "inclination", "label": "Inclination", "group": "Orbital orientation", "unit": "deg", "dtype": "float", "min": 0.0, "max": 180.0, "description": "Tilt of the orbit relative to Earth's orbital plane."},
    {"name": "ascending_node_longitude", "label": "Ascending node longitude", "group": "Orbital orientation", "unit": "deg", "dtype": "float", "min": 0.0, "max": 360.0, "description": "Where the orbit crosses the ecliptic plane going northward."},
    {"name": "orbital_period", "label": "Orbital period", "group": "Orbital shape and size", "unit": "days", "dtype": "float", "min_exclusive": 0.0, "max": 100000.0, "description": "Time to complete one orbit around the Sun."},
    {"name": "perihelion_distance", "label": "Perihelion distance", "group": "Orbital shape and size", "unit": "AU", "dtype": "float", "min_exclusive": 0.0, "max": 100.0, "description": "Closest distance to the Sun along the orbit."},
    {"name": "perihelion_argument", "label": "Perihelion argument", "group": "Orbital orientation", "unit": "deg", "dtype": "float", "min": 0.0, "max": 360.0, "description": "Orientation of perihelion within the orbital plane."},
    {"name": "aphelion_distance", "label": "Aphelion distance", "group": "Orbital shape and size", "unit": "AU", "dtype": "float", "min_exclusive": 0.0, "max": 200.0, "description": "Farthest distance from the Sun along the orbit."},
    {"name": "mean_anomaly", "label": "Mean anomaly", "group": "Orbital orientation", "unit": "deg", "dtype": "float", "min": 0.0, "max": 360.0, "description": "Position of the object along its orbit at the reference epoch."},
    {"name": "mean_motion", "label": "Mean motion", "group": "Orbital shape and size", "unit": "deg/day", "dtype": "float", "min_exclusive": 0.0, "max": 10.0, "description": "Average angular speed along the orbit."},
    {"name": "jupiter_tisserand_invariant", "label": "Jupiter Tisserand invariant", "group": "Orbital dynamics", "unit": "dimensionless", "dtype": "float", "min": -2.0, "max": 15.0, "description": "Dynamical parameter describing interaction with Jupiter's orbit."},
    {"name": "velocity_kps", "label": "Relative velocity", "group": "Close-approach context", "unit": "km/s", "dtype": "float", "min_exclusive": 0.0, "max": 200.0, "description": "Relative velocity at close approach (catalog close-approach field)."},
    {"name": "miss_distance_astronomical", "label": "Miss distance", "group": "Close-approach context", "unit": "AU", "dtype": "float", "min": 0.0, "max": 5.0, "description": "Miss distance at close approach in astronomical units."},
    {"name": "orbit_uncertainty", "label": "Orbit uncertainty", "group": "Observation metadata", "unit": "0-9 code", "dtype": "int", "min": 0, "max": 9, "description": "NASA orbit uncertainty code (0 very well known, 9 highly uncertain)."},
]

EXPECTED_FEATURES = [f["name"] for f in FEATURE_SCHEMA]
FEATURE_SCHEMA_BY_NAME = {f["name"]: f for f in FEATURE_SCHEMA}
FEATURE_GROUPS = [
    "Orbital shape and size",
    "Orbital orientation",
    "Orbital dynamics",
    "Close-approach context",
    "Observation metadata",
]

SCIENTIFIC_DISCLAIMER = (
    "SpaceGuard classifies objects according to NASA's existing Potentially "
    "Hazardous Asteroid (PHA) catalog label. It does not predict actual impact, "
    "collision probability, or physical hazard, and it does not replace NASA "
    "CNEOS/Sentry or professional orbital risk assessment."
)

PROBABILITY_DISCLAIMER_UNCALIBRATED = (
    "Displayed probabilities are the model's class scores from the saved pipeline. "
    "They are not guaranteed to be calibrated real-world probabilities."
)

