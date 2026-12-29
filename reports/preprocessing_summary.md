# SpaceGuard — Phase 2 Preprocessing Summary

**Project:** SpaceGuard — Potentially Hazardous Asteroid Classification Using Machine Learning  
**Raw Input:** `data/raw/spaceguard1.csv` (`23,447` rows × `41` columns, unmodified)  
**Notebook:** [notebooks/03_preprocessing.ipynb](../notebooks/03_preprocessing.ipynb)  
**Reusable Module:** [src/preprocessing.py](../src/preprocessing.py)

---

## 1. Columns Removed and Reasons

Every non-target column excluded from the strict modeling dataset (`26` of `40` non-target columns) falls into one of five documented categories:

| Category | Columns Excluded | Count | Reason for Exclusion |
| :--- | :--- | ---: | :--- |
| **Identifiers & Counters** | `neo_reference_id`, `id`, `name`, `orbit_id` | 4 | Unique catalog keys (`neo_reference_id == id`) or sequential orbit solution counters with no physical generalization value. |
| **Constant Columns** | `orbiting_body` (`'Earth'`), `equinox` (`'J2000'`) | 2 | Zero variance across all `23,447` rows. |
| **Direct Target Leakage** | `minimum_orbit_intersection`, `absolute_magnitude_h` | 2 | Jointly define the PHA target rule (`99.80%` match); excluding them prevents trivial label reconstruction. |
| **Separate Designation** | `is_sentry` | 1 | Independent NASA Sentry collision-monitoring flag (`1,123` of `1,127` Sentry objects are Non-PHAs), not a physical predictor. |
| **Catalog Dates & Epochs** | `close_approach_date`, `epoch_date_close_approach`, `orbit_determination_date`, `epoch_osculation`, `perihelion_time` | 5 | Raw date strings or Julian/Unix reference timestamps; `epoch_osculation == 2461000.5` for `89.16%` of rows, and `close_approach_date` embeds historical integration depth (mean year `1920.14` for PHAs vs. `1942.44` for Non-PHAs). |
| **Redundant Units & Bounds** | `diameter_km_max`, `diameter_m_min`, `diameter_m_max`, `diameter_miles_min`, `diameter_miles_max`, `diameter_feet_min`, `diameter_feet_max`, `velocity_kph`, `miss_distance_lunar`, `miss_distance_km`, `miss_distance_miles` | 11 | Exact linear scalar multiples (`r = 1.0000`) of `diameter_km_min`, `velocity_kps`, and `miss_distance_astronomical`. |
| **Physical Size Proxy** | `diameter_km_min` | 1 *(Configs A & C only)* | `log10(diameter_km_min)` correlates at `r = -1.000000` with `absolute_magnitude_h`; excluded in strict configurations, retained only in Configuration B. |

---

## 2. Features Retained in Each Configuration

All three processed datasets retain `is_potentially_hazardous` as the unchanged boolean target column:

1. **Configuration A — Strict Leakage-Resistant (`data/processed/spaceguard_strict.csv`) — 14 features:**
   - **Orbital characteristics (11):** `eccentricity`, `semi_major_axis`, `inclination`, `ascending_node_longitude`, `orbital_period`, `perihelion_distance`, `perihelion_argument`, `aphelion_distance`, `mean_anomaly`, `mean_motion`, `jupiter_tisserand_invariant`.
   - **Close-approach characteristics (2):** `velocity_kps`, `miss_distance_astronomical`.
   - **Observational metadata (1):** `orbit_uncertainty`.

2. **Configuration B — Diameter-Inclusive (`data/processed/spaceguard_diameter.csv`) — 15 features:**
   - **Physical characteristics (1):** `diameter_km_min`.
   - Plus all 14 features from Configuration A.

3. **Configuration C — Strict Without Close-Approach Variables (`data/processed/spaceguard_strict_no_approach.csv`) — 12 features:**
   - **Orbital characteristics (11)** + **Observational metadata (1):** `orbit_uncertainty`.
   - Excludes `velocity_kps` and `miss_distance_astronomical` to test purely intrinsic orbital predictability.

---

## 3. Transformations Applied or Postponed

- **Saved CSV State:** All CSVs in `data/processed/` are stored in clean, unscaled physical units with zero missing or infinite values so both tree-based and linear pipelines in Phase 3 remain fully leak-free.
- **Prepared Reproducible Pipeline (`build_preprocessing_pipeline()` in `src/preprocessing.py`):**
  - **Stateless `log1p` assigned only to heavily right-skewed positive features (`raw_skewness > 1.0`):**
    - `diameter_km_min`: skewness `+24.5579` → `+3.2408`
    - `inclination`: skewness `+1.7208` → `-0.2105`
    - `orbital_period`: skewness `+1.2087` → `+0.0769`
  - **Features intentionally excluded from `log1p`:** `jupiter_tisserand_invariant` (has a negative value `-0.24`), `perihelion_distance` (left-skewed `-0.6045`), circular angles (`|skewness| < 0.04`), and remaining features (`|skewness| < 0.90`).
- **Postponed Until After Splitting (Phase 3):**
  - `StandardScaler` / `RobustScaler` inside the `ColumnTransformer` remain **unfitted** in Phase 2 and must be fit strictly on training folds.
  - Class-imbalance strategies (class weights, random oversampling, SMOTE, random undersampling) are documented and **postponed** to Phase 3 cross-validation training folds.

---

## 4. Target-Label Inconsistencies (`47` Records)

Comparing `is_potentially_hazardous` against `(minimum_orbit_intersection <= 0.05) & (absolute_magnitude_h <= 22.0)` yields **`23,400 / 23,447` matches (`99.80%`)** and **`47` mismatches (`0.20%`)**:

- **`29` records with `Actual = True`, `Rule = False`:** `absolute_magnitude_h` ranges from `22.01` to `22.57`, and `minimum_orbit_intersection` ranges from `0.001431` to `0.042817 AU`.
- **`18` records with `Actual = False`, `Rule = True`:** `absolute_magnitude_h` ranges from `21.90` to `22.00`, and `minimum_orbit_intersection` ranges from `0.000485` to `0.046971 AU`.
- **Likely Causes:** All 47 discrepancies satisfy `MOID <= 0.05 AU` and cluster right on the `H = 22.0` boundary, consistent with catalog photometry updates where $H$ was revised slightly without retroactive PHA re-flagging, strict `< 22.0` vs. `<= 22.0` boundary handling, or higher-precision internal values before rounding.
- **Decision:** Original `is_potentially_hazardous` labels were **kept unchanged**.

---

## 5. Limitations and Potential Sources of Bias

1. **Diameter Proxy Leakage (Config B):** `diameter_km_min` is deterministically derived from `absolute_magnitude_h` (`r = -1.000000` in `log10` space), so Config B indirectly encodes half of the PHA definition.
2. **Close-Approach Event Dependency (Configs A & B):** `velocity_kps` and `miss_distance_astronomical` represent a single cataloged close approach rather than an invariant asteroid property.
3. **Observational Tracking Bias (`orbit_uncertainty`):** `orbit_uncertainty` correlates negatively with PHA status (`r = -0.3348`) because larger PHAs receive more follow-up observations; Phase 3 should test models with and without `orbit_uncertainty`.
4. **Pre-Existing Re-Designation Duplicates:** Dropping IDs and dates exposes `1` feature-identical pair in `spaceguard_strict.csv` (`(2021 JE4)` / `(2014 WL371)`) and `3` pairs in `spaceguard_strict_no_approach.csv` (adding `(1998 SH2)` / `875163 (1998 SH2)` and `(2023 UF14)` / `(2010 JP15)`). Phase 3 train/test splitting must group or deduplicate identical orbital vectors to prevent cross-split leakage.
5. **Multicollinearity:** Strong Keplerian correlations (`|r| >= 0.85` among `semi_major_axis`, `orbital_period`, `aphelion_distance`, `mean_motion`, and `jupiter_tisserand_invariant`) remain in the feature set for model-appropriate handling (e.g., regularization, VIF/feature pruning, or tree ensembles).

---

## 6. Final Dataset Shapes & Target Distributions

| Configuration | File | Shape | Missing | Infinite | Non-PHA (`False`) | PHA (`True`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A — Strict** | `data/processed/spaceguard_strict.csv` | `23,447 × 15` | `0` | `0` | `20,969` (`89.43%`) | `2,478` (`10.57%`) |
| **B — Diameter-Inclusive** | `data/processed/spaceguard_diameter.csv` | `23,447 × 16` | `0` | `0` | `20,969` (`89.43%`) | `2,478` (`10.57%`) |
| **C — Strict No-Approach** | `data/processed/spaceguard_strict_no_approach.csv` | `23,447 × 13` | `0` | `0` | `20,969` (`89.43%`) | `2,478` (`10.57%`) |
