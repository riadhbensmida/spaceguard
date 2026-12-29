# SpaceGuard - Potentially Hazardous Asteroid Classification

SpaceGuard is an academic machine learning project that classifies near-Earth objects (NEOs) using NASA's existing **Potentially Hazardous Asteroid (PHA)** catalog label. It includes a reproducible data/ML workflow and a Streamlit dashboard for inference with the verified tuned Random Forest model.

> **Scientific disclaimer:** SpaceGuard predicts a catalog-label classification (PHA / non-PHA) from the provided features. It does **not** predict actual asteroid impacts, collision probability, or physical hazard, and it does **not** replace NASA CNEOS/Sentry, ESA NEOCC, or professional orbital risk assessment.

## What Phase 5 Adds

- A modular Streamlit app (`app/app.py`) for dashboard, classification, results, model insights, and project context.
- A tested inference/validation layer (`src/inference.py`, `src/validation.py`, `src/config.py`) that loads the saved model artifact and enforces the exact strict 14-feature schema.
- No retraining, no dataset changes, no threshold retuning, and no changes to protected Phase 3/4 artifacts.

## Selected Model (Verified)

- Artifact: `models/spaceguard_best_model.joblib` (same as `spaceguard_random_forest_tuned.joblib`)
- Pipeline: `ColumnTransformer` passthrough + `RandomForestClassifier` (saved sklearn Pipeline)
- Configuration: `strict` (14 features)
- Parameters: `n_estimators=350`, `min_samples_leaf=2`, `max_features=0.6`, `max_depth=None`, `class_weight='balanced'`, `random_state=42`
- Original Phase 3 holdout (default threshold 0.50): PR-AUC `0.6337`, Recall `0.7782`, F1 `0.6211`, Accuracy `0.8996`, ROC-AUC `0.9402`

The saved model metadata is the authoritative source for feature names/order and reported holdout metrics.

## Strict Input Features (Exact Order)

1. `eccentricity` (dimensionless)
2. `semi_major_axis` (AU)
3. `inclination` (deg)
4. `ascending_node_longitude` (deg)
5. `orbital_period` (days)
6. `perihelion_distance` (AU)
7. `perihelion_argument` (deg)
8. `aphelion_distance` (AU)
9. `mean_anomaly` (deg)
10. `mean_motion` (deg/day)
11. `jupiter_tisserand_invariant` (dimensionless)
12. `velocity_kps` (km/s)
13. `miss_distance_astronomical` (AU)
14. `orbit_uncertainty` (NASA 0-9 code)

The app validates missing/invalid/infinite/non-numeric/out-of-range values and only passes a validated single-row DataFrame with these exact columns to the saved pipeline.

## Project Structure

```text
spaceguard/
  app/
    app.py                  # Streamlit entry point
    pages/
      dashboard.py          # KPIs + project overview
      classify.py           # 14-feature input form + validation
      results.py            # Prediction probabilities/threshold explanation
      insights.py           # Phase 3/4 verified artifacts and charts
      about.py              # Methodology, limitations, ethics
  data/
    raw/                    # Original dataset (unchanged)
    processed/              # Processed datasets/splits (unchanged)
  models/
    spaceguard_best_model.joblib
  notebooks/                # Phase 1-5 notebooks (protected)
  reports/                  # Phase 2-4 reports/CSVs/figures (protected)
  src/
    config.py               # Paths, schema, constants
    validation.py           # Input validation
    inference.py            # Model loading + prediction
    visualization.py        # Plotly helpers
    preprocessing.py        # Phase 2 (protected)
    model_training.py       # Phase 3 (protected)
    model_evaluation.py     # Phase 4 (protected)
  tests/
    test_inference.py       # Inference/validation tests
  requirements.txt
  README.md
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the App

From the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

## Notes on Thresholds and Probabilities

- Default decision threshold: **0.50** (saved classifier default behavior).
- Experimental threshold **0.40** is shown only as an optional reference; it was selected from **training-only OOF** analysis in Phase 4 and is **not** the default.
- Probabilities are class scores from the saved pipeline and are **not guaranteed to be calibrated real-world probabilities**.

## Limitations

- Catalog-label classification only; not impact prediction.
- Class imbalance and label noise/boundary cases exist in the source catalog.
- `orbit_uncertainty` may encode observational follow-up bias.
- Feature importance is model-specific and not causal; correlated orbital features affect interpretation.

## Development / Verification

The Phase 5 implementation must not modify protected Phase 3/4 data, model, notebook, or report artifacts. Verify with SHA-256 comparisons before/after app changes.
