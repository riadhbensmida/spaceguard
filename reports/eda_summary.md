# SpaceGuard — Phase 1 Exploratory Data Analysis Summary

**Project:** SpaceGuard — Potentially Hazardous Asteroid Classification Using Machine Learning  
**Dataset:** `data/raw/spaceguard1.csv`  
**Notebook:** [notebooks/02_eda.ipynb](../notebooks/02_eda.ipynb)

> *Educational Disclaimer: SpaceGuard is an academic Machine Learning project developed by second-year Data Science and AI engineering students. It does not replace official astronomical observations or planetary defense impact-risk assessments.*

---

## 1. Dataset Overview

- **Dimensions:** **23,447 observations** and **41 columns**.
- **Granularity:** One unique record per asteroid (`neo_reference_id`, `id`, and `name` each have 23,447 unique values).
- **Feature Groups:**
  - **Identifiers & Metadata:** `neo_reference_id`, `id`, `name`, `orbit_id`, `orbit_determination_date`, `orbit_uncertainty`, `epoch_osculation`, `equinox`, `orbiting_body`, `is_sentry`.
  - **Physical Characteristics:** `absolute_magnitude_h` and estimated diameter min/max in four units (`km`, `m`, `miles`, `feet` — 8 columns).
  - **Close-Approach Characteristics:** `close_approach_date` (`1900-01-01` to `2026-04-04`), `epoch_date_close_approach`, `velocity_kps`, `velocity_kph`, and `miss_distance` in four units (`astronomical`, `lunar`, `km`, `miles`).
  - **Orbital Parameters:** `minimum_orbit_intersection`, `eccentricity`, `semi_major_axis`, `inclination`, `ascending_node_longitude`, `orbital_period`, `perihelion_distance`, `perihelion_argument`, `aphelion_distance`, `perihelion_time`, `mean_anomaly`, `mean_motion`, `jupiter_tisserand_invariant`.
- **Target Variable:** `is_potentially_hazardous` (boolean).

---

## 2. Data Quality Findings

- **Missing Values:** **0** missing values across all 41 columns.
- **Infinite Values:** **0** infinite values across all 34 numerical columns.
- **Duplicates:** **0** fully duplicated rows and **0** duplicated identifiers (`neo_reference_id`, `id`, `name`). However, `neo_reference_id` and `id` are **100% identical** column-wise.
- **Constant Columns:** Two columns have zero variance (`nunique = 1`): `orbiting_body` (`'Earth'`) and `equinox` (`'J2000'`).
- **Negative & Zero Values Audit:**
  - All physical sizes, velocities, miss distances, orbital periods, semi-major axes, perihelion/aphelion distances, eccentricities, and inclinations have **0 negative** and **0 zero** values.
  - `epoch_date_close_approach` has **18,105 negative values**, which are valid Unix millisecond timestamps before `1970-01-01`.
  - `jupiter_tisserand_invariant` has **1 negative value** (`-0.24`, asteroid `(2020 BZ12)`), which is physically valid for a retrograde orbit (`inclination = 165.60°`).
  - `orbit_uncertainty` equals `0` in **7,371 rows**, representing NASA's highest orbital certainty code (`0` to `9` scale).
- **Important Caveat:** Completeness (0 missing values) does not imply modeling readiness—unit duplicates, constant columns, timestamp formats, and target-leakage variables remain present in the raw table.

---

## 3. Target Distribution

| Class | Count | Percentage |
| :--- | ---: | ---: |
| `False` (Non-PHA) | 20,969 | 89.43% |
| `True` (PHA) | 2,478 | 10.57% |

- **Class Imbalance Ratio:** **8.46 : 1** (`False : True`).
- **Majority-Class Baseline Accuracy:** **89.43%** (a naive classifier predicting only `False` achieves 89.43% accuracy with **0% Recall** on PHAs).
- **Evaluation Implication:** Accuracy alone is inadequate; Phase 3 modeling must emphasize **Recall**, **Precision**, **F1-score**, and **PR-AUC** for the minority `True` class.

---

## 4. Main EDA Observations

- **Skewness & Scale:**
  - `diameter_km_min` (`mean = 0.1457`, `median = 0.0609`, `max = 22.2103 km`) and `diameter_km_max` (`mean = 0.3259`, `median = 0.1362`, `max = 49.6638 km`) are extremely right-skewed (`skewness = 24.5579`).
  - `inclination` (`skewness = 1.7208`) and `orbital_period` (`skewness = 1.2087`) are also notably right-skewed.
  - `eccentricity` (`mean = 0.4015`, `median = 0.4008`) and `miss_distance_astronomical` (`mean = 0.2503`, `median = 0.2373 AU`, bounded in `[0.0004, 0.4999] AU`) are nearly symmetric.
  - `perihelion_distance` (`mean = 0.8838`, `median = 0.9253 AU`, `skewness = -0.6045`) is moderately left-skewed around ~1 AU.
- **Class Differences (Non-PHA vs. PHA):**
  - **Diameter (`diameter_km_min`):** Median **`0.2141 km`** for PHAs vs. **`0.0484 km`** for Non-PHAs (**~4.4x larger median**).
  - **Relative Velocity (`velocity_kps`):** Median **`17.0946 km/s`** for PHAs vs. **`12.9876 km/s`** for Non-PHAs.
  - **Miss Distance (`miss_distance_astronomical`):** Median **`0.1575 AU`** for PHAs vs. **`0.2505 AU`** for Non-PHAs.
  - **Eccentricity:** Median **`0.5508`** for PHAs vs. **`0.3826`** for Non-PHAs.
  - **Perihelion & Aphelion Distance:** PHAs have smaller perihelion distance (median **`0.8239`** vs. **`0.9405 AU`**) and larger aphelion distance (median **`2.6831`** vs. **`1.9320 AU`**).
  - **Semi-Major Axis, Orbital Period, & Inclination:** PHAs have higher medians (`1.7284` vs. `1.4288 AU`; `830.00` vs. `623.80 days`; `9.9503°` vs. `8.6220°`), with substantial class overlap.
- **Correlations (Excluding Identifiers):**
  - Exact unit duplicates yield `r = 1.00` across diameter (8 columns), velocity (2 columns), and miss-distance (4 columns) groups.
  - Strong orbital multicollinearity exists among `semi_major_axis`, `orbital_period`, `aphelion_distance`, `mean_motion`, and `jupiter_tisserand_invariant` (`|r| = 0.85` to `0.995`).
  - `absolute_magnitude_h` correlates positively with `orbit_uncertainty` (`r = +0.70`), reflecting higher orbital uncertainty for fainter/smaller objects.
  - Linear correlations with `is_potentially_hazardous` are strongest for `absolute_magnitude_h` (`-0.3439`), `orbit_uncertainty` (`-0.3348`), `eccentricity` (`+0.2394`), `minimum_orbit_intersection` (`-0.2085`), `diameter_km_min` (`+0.1981`), `velocity_kps` (`+0.1807`), and `perihelion_distance` (`-0.1717`).

---

## 5. Scientific & Methodological Considerations

1. **Target Leakage (`minimum_orbit_intersection`, `absolute_magnitude_h`):**
   - The official PHA screening rule `(minimum_orbit_intersection <= 0.05) & (absolute_magnitude_h <= 22.0)` matches **`23,400 / 23,447` labels (99.80%)**.
   - Both features participate directly in defining `is_potentially_hazardous` and must be **excluded** in our primary leakage-free ML experiment.
2. **Diameter Proxy Effect:**
   - `log10(diameter_km_min)` correlates with `absolute_magnitude_h` at **`r = -1.000000`** because NASA estimates diameters from $H$. Including diameter still provides a deterministic proxy for $H$, which should be evaluated explicitly in feature design.
3. **PHA vs. NASA Sentry:**
   - Out of `1,127` Sentry-monitored asteroids (`is_sentry = True`), **`1,123` are Non-PHAs** and only **`4` are PHAs**. PHA is a static geometric/size screening label, not an impact prediction; Sentry tracks modeled near-term impact probability (often for smaller objects with high orbital uncertainty).
4. **Close-Approach Event Dependency:**
   - `velocity_*`, `miss_distance_*`, `close_approach_date`, and `epoch_date_close_approach` describe a single cataloged close-approach event rather than purely time-invariant asteroid properties.

---

## 6. Potential Preprocessing & Modeling Challenges (Phase 2+)

- **Identifier & Constant Removal:** Drop `neo_reference_id`, `id`, `name`, `orbit_id` (if treated as identifier), `orbiting_body`, and `equinox`.
- **Leakage Prevention:** Exclude `minimum_orbit_intersection` and `absolute_magnitude_h` for the primary experiment, and carefully decide how to handle `diameter_*` (exact log-proxy of $H$) and `orbit_uncertainty` / `is_sentry` (observational metadata).
- **Redundancy & Multicollinearity Reduction:** Keep at most one measurement unit per physical/approach group and manage collinear Keplerian variables (`semi_major_axis`, `orbital_period`, `aphelion_distance`, `mean_motion`, `jupiter_tisserand_invariant`).
- **Skewness & Scaling:** Apply log transforms or robust scaling for heavily skewed positive variables (`diameter_*`, `orbital_period`, `inclination`) inside training-only pipelines to avoid data leakage.
- **Class Imbalance (8.46 : 1):** Use stratified train/validation/test splitting, class weights or resampling strictly inside cross-validation folds, and Recall/Precision/F1/PR-AUC metrics.

---

## Generated Figures (`reports/figures/`)

- `target_distribution.png`
- `univariate_distributions_part1.png`
- `univariate_distributions_part2.png`
- `bivariate_boxplots.png`
- `bivariate_violins.png`
- `bivariate_histograms.png`
- `bivariate_scatter_plots.png`
- `correlation_heatmap.png`
- `target_correlations.png`
