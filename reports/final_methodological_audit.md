# SpaceGuard — Phase 2 Final Methodological Audit

**Project:** SpaceGuard — Potentially Hazardous Asteroid Classification Using Machine Learning  
**Audited Artifacts:**
- Raw dataset: [data/raw/spaceguard1.csv](../data/raw/spaceguard1.csv) (unchanged, SHA-256: `9F4AD5EC3CCC5A1DD0EB9928B6FA96FF7D9173310E6B4C9D9DA58B048621F36D`)
- Processed datasets (unchanged):
  - `data/processed/spaceguard_strict.csv` (SHA-256: `849A4FA42F132D9034598F7E20A10AC71DD03771A9B843E70969824C1BBBD4C3`)
  - `data/processed/spaceguard_diameter.csv` (SHA-256: `0DB7D491133252AC326FC5D62122B5C3D630782E44615199C9750CF28FB19850`)
  - `data/processed/spaceguard_strict_no_approach.csv` (SHA-256: `A133DCA0FB4D1FE99DA9962B3A375C8869C20E56CED405270FE580C34B94C17F`)
- Preprocessing module: [src/preprocessing.py](../src/preprocessing.py)
- Preprocessing notebook: [notebooks/03_preprocessing.ipynb](../notebooks/03_preprocessing.ipynb)

---

## 1. Investigation of Feature-Identical Records & Phase 3 Grouping Strategy

### Findings Across the Three Processed Datasets

Using `compute_feature_group_ids()` on the feature columns (`X` excluding `is_potentially_hazardous`), we identified every group of feature-identical rows and matched them back to `data/raw/spaceguard1.csv`:

| Processed Dataset | Feature-Identical Rows | Identical Groups | Unique Groups | Conflicting Labels |
| :--- | ---: | ---: | ---: | ---: |
| `spaceguard_strict.csv` (`14` features) | `2` | `1` pair | `23,446` | `0` |
| `spaceguard_diameter.csv` (`15` features) | `0` | `0` | `23,447` | `0` |
| `spaceguard_strict_no_approach.csv` (`12` features) | `6` | `3` pairs | `23,444` | `0` |

### Corresponding Original Asteroid Records

1. **Pair 1 (`(2021 JE4)` / `(2014 WL371)`) — appears in `strict` (`cbad7efa4894f437`) and `strict_no_approach` (`40c37974caa40e37`):**
   - Row `6479`: `neo_reference_id = 54144915`, `name = (2021 JE4)`, `H = 20.25`, `MOID = 0.415052 AU`, `diameter_km_min = 0.236894`, `close_approach_date = 1905-10-19`, `velocity_kps = 14.664311`, `miss_distance_astronomical = 0.476282`, `is_potentially_hazardous = False`.
   - Row `6480`: `neo_reference_id = 54211782`, `name = (2014 WL371)`, `H = 20.26`, `MOID = 0.415052 AU`, `diameter_km_min = 0.235806`, `close_approach_date = 1905-10-19`, `velocity_kps = 14.664311`, `miss_distance_astronomical = 0.476282`, `is_potentially_hazardous = False`.
   - **Label consistency:** Consistent (`[False, False]`). Separated only in `spaceguard_diameter.csv` because `H` differs by `0.01`, shifting `diameter_km_min` slightly.

2. **Pair 2 (`(1998 SH2)` / `875163 (1998 SH2)`) — appears in `strict_no_approach` (`826d087e00cd1988`):**
   - Row `10482`: `neo_reference_id = 3014109`, `name = (1998 SH2)`, `H = 20.88`, `MOID = 0.019202 AU`, `close_approach_date = 1914-09-11`, `velocity_kps = 21.919082`, `miss_distance_astronomical = 0.113929`, `is_potentially_hazardous = True`.
   - Row `16151`: `neo_reference_id = 2875163`, `name = 875163 (1998 SH2)`, `H = 20.88`, `MOID = 0.019202 AU`, `close_approach_date = 1958-09-07`, `velocity_kps = 19.478934`, `miss_distance_astronomical = 0.038937`, `is_potentially_hazardous = True`.
   - **Label consistency:** Consistent (`[True, True]`).

3. **Pair 3 (`(2010 JP15)` / `(2023 UF14)`) — appears in `strict_no_approach` (`862a0797f8f6bfb5`):**
   - Row `11334`: `neo_reference_id = 54180486`, `name = (2010 JP15)`, `H = 18.86`, `MOID = 0.202568 AU`, `close_approach_date = 1935-01-25`, `velocity_kps = 21.876408`, `miss_distance_astronomical = 0.233436`, `is_potentially_hazardous = False`.
   - Row `10614`: `neo_reference_id = 54403395`, `name = (2023 UF14)`, `H = 18.86`, `MOID = 0.202568 AU`, `close_approach_date = 1916-02-09`, `velocity_kps = 26.137792`, `miss_distance_astronomical = 0.464548`, `is_potentially_hazardous = False`.
   - **Label consistency:** Consistent (`[False, False]`).

### Phase 3 Grouping Strategy

- No records were deleted from any processed CSV.
- `compute_feature_group_ids()` in [src/preprocessing.py](../src/preprocessing.py) generates a deterministic 16-character SHA-256 hash per feature vector (kept strictly separate from model inputs `X`).
- Using `ORBITAL_FEATURES` as the shared grouping key yields **`23,444` unique orbital groups** across all `23,447` rows, ensuring that all 3 linked/re-designated pairs remain in the same fold or split across every configuration (`strict`, `diameter`, `strict_no_approach`, and ablation subsets).
- In Phase 3, both holdout splitting and cross-validation should use **`StratifiedGroupKFold`** (e.g., `StratifiedGroupKFold(n_splits=5)` for outer test split + inner CV) passed `groups=orbital_group_ids`, preventing the same physical orbit from appearing in both training and evaluation sets.

---

## 2. Investigation of Circular Angular Features

### Observed Properties in `spaceguard1.csv`

| Feature | Min (°) | Max (°) | Rows `< 1°` | Rows `> 359°` |
| :--- | ---: | ---: | ---: | ---: |
| `ascending_node_longitude` | `0.030542` | `359.958995` | `84` | `69` |
| `perihelion_argument` | `0.038218` | `359.982754` | `63` | `70` |
| `mean_anomaly` | `0.013965` | `359.992508` | `66` | `65` |

### Why Direct `StandardScaler` Is Inappropriate

- Orbital angles are defined modulo `360°`. Two objects at `0.01°` and `359.99°` are separated by only **`0.02°`** on the circle, yet `StandardScaler` treats degrees as an unbounded linear axis and places them at opposite ends (`z`-score gap = **`3.3590`**).
- This artificial discontinuity distorts distances, linear coefficients, and gradient steps in Logistic Regression, SVMs, KNN, and neural networks, and forces tree models to split around `0° / 360°` artificially.

### Reusable Sine/Cosine Encoding

- Implemented `encode_circular_angles()` in [src/preprocessing.py](../src/preprocessing.py), mapping each degree angle $\theta$ to $(\sin(\theta_{\text{rad}}), \cos(\theta_{\text{rad}})) \in [-1, 1]^2$ and dropping the raw degree column.
- Verified on the full dataset (`23,447` rows):
  - For `(0.01° vs. 359.99°)`, the Euclidean distance in `(sin, cos)` space drops from `3.3590` (standardized degrees) to **`0.000349`**.
  - Unit-circle precision error $\max |\sin^2\theta + \cos^2\theta - 1|$ is **`2.22e-16`** for all three angles.
- Integrated via `encode_circular=True` in `build_preprocessing_pipeline()` (unfitted `ColumnTransformer`) so Phase 3 can benchmark linear scaling vs. `sin/cos` encoding without altering any saved CSVs in `data/processed/`.

---

## 3. Observational Metadata Ablation (`orbit_uncertainty`)

- `orbit_uncertainty` (NASA condition code `0–9`) correlates with `is_potentially_hazardous` at `r = -0.3348` (`median = 0` for PHAs vs. `5` for Non-PHAs) because larger PHAs receive more frequent follow-up observations.
- To test whether predictive performance relies disproportionately on tracking metadata rather than orbital mechanics, two additional ablation configurations are documented in `ABLATION_FEATURE_CONFIGS` inside [src/preprocessing.py](../src/preprocessing.py):
  1. **`strict_no_uncertainty` (`13` features):** `ORBITAL_FEATURES` (`11`) + `CLOSE_APPROACH_FEATURES` (`2`), excluding `orbit_uncertainty`.
  2. **`strict_no_approach_no_uncertainty` (`11` features):** `ORBITAL_FEATURES` (`11`) only—pure intrinsic orbital geometry without close-approach events or tracking metadata.
- No extra CSV files or models were created in Phase 2; Phase 3 can instantiate both ablations directly via `ABLATION_FEATURE_CONFIGS`.

---

## 4. Review of the 47 Target-Label Discrepancies

Section B of [notebooks/03_preprocessing.ipynb](../notebooks/03_preprocessing.ipynb) was updated to separate **verified facts** from **unconfirmed hypotheses**:

- **Verified Findings (Directly Observed in `data/raw/spaceguard1.csv`):**
  - `23,400 / 23,447` records (`99.80%`) match `(minimum_orbit_intersection <= 0.05) & (absolute_magnitude_h <= 22.0)`, while **`47` records (`0.20%`)** disagree.
  - **`29` records** have `is_potentially_hazardous = True` and `rule = False`: all 29 have `minimum_orbit_intersection <= 0.042817 AU` and `absolute_magnitude_h` in `[22.01, 22.57]`.
  - **`18` records** have `is_potentially_hazardous = False` and `rule = True`: all 18 have `minimum_orbit_intersection <= 0.046971 AU` and `absolute_magnitude_h` in `[21.90, 22.00]`.
- **Possible Explanations (Hypotheses Not Confirmable From This Static CSV Alone):**
  - Asynchronous catalog updates where photometric $H$ estimates were revised after the PHA flag was assigned.
  - Higher-precision internal $H$ or MOID values prior to decimal rounding in the exported CSV.
  - Strict `< 22.0` vs. `<= 22.0` boundary convention differences (relevant to `H == 22.00` rows, though `21.90–21.99` rows also occur).
- **Target Integrity:** Because none of these mechanisms can be confirmed without historical catalog logs, all original `is_potentially_hazardous` labels remain untouched.

---

## 5. Verification Summary

- Re-executed [notebooks/03_preprocessing.ipynb](../notebooks/03_preprocessing.ipynb) end-to-end (`11` code cells executed, `0` errors).
- Verified via SHA-256 checksums that `data/raw/spaceguard1.csv` and all three CSVs in `data/processed/` are byte-for-byte unchanged.
- No train/test splitting, resampling, or model training was executed.
