"""Streamlit page: Asteroid Classification."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_DECISION_THRESHOLD,
    EXPECTED_FEATURES,
    FEATURE_GROUPS,
    FEATURE_SCHEMA_BY_NAME,
    SCIENTIFIC_DISCLAIMER,
    STRICT_DATA_PATH,
    TARGET_NAME,
)
from src.inference import load_model_artifact, predict
from src.validation import ValidationError
from src.visualization import kpi_card_style


def _default_values():
    defaults = {name: 0.0 for name in EXPECTED_FEATURES}
    # sensible neutral defaults near dataset medians (not model tuning)
    defaults.update({
        "eccentricity": 0.4,
        "semi_major_axis": 1.5,
        "inclination": 10.0,
        "ascending_node_longitude": 180.0,
        "orbital_period": 700.0,
        "perihelion_distance": 0.9,
        "perihelion_argument": 180.0,
        "aphelion_distance": 2.2,
        "mean_anomaly": 180.0,
        "mean_motion": 0.6,
        "jupiter_tisserand_invariant": 4.6,
        "velocity_kps": 14.0,
        "miss_distance_astronomical": 0.25,
        "orbit_uncertainty": 3,
    })
    if STRICT_DATA_PATH.exists():
        try:
            df = pd.read_csv(STRICT_DATA_PATH)
            med = df[EXPECTED_FEATURES].median(numeric_only=True)
            for k in EXPECTED_FEATURES:
                if k in med and pd.notna(med[k]):
                    defaults[k] = float(med[k])
            defaults["orbit_uncertainty"] = int(round(defaults["orbit_uncertainty"]))
        except Exception:
            pass
    return defaults


def _load_example_rows():
    if not STRICT_DATA_PATH.exists():
        return {}
    df = pd.read_csv(STRICT_DATA_PATH)
    examples = {}
    non_pha = df[df[TARGET_NAME] == False]
    pha = df[df[TARGET_NAME] == True]
    if len(non_pha) > 0:
        examples["Typical non-PHA (dataset median-ish row)"] = non_pha.iloc[len(non_pha)//2]
    if len(pha) > 0:
        examples["Typical PHA (dataset example row)"] = pha.iloc[len(pha)//2]
    return examples


def _coerce_value(name, value):
    if FEATURE_SCHEMA_BY_NAME[name]["dtype"] == "int":
        return int(round(float(value)))
    return float(value)


def _apply_example():
    choice = st.session_state.get("example_choice", "Manual input")
    if choice == "Manual input":
        source = _default_values()
    else:
        row = _load_example_rows()[choice]
        source = {name: row[name] for name in EXPECTED_FEATURES}
    for name in EXPECTED_FEATURES:
        st.session_state[f"feat_{name}"] = _coerce_value(name, source[name])


def render():

    st.markdown(kpi_card_style(), unsafe_allow_html=True)
    st.title("Asteroid Classification")
    st.markdown(f"<div class='disclaimer'><strong>Scope:</strong> {SCIENTIFIC_DISCLAIMER}</div>", unsafe_allow_html=True)

    artifact = load_model_artifact()
    expected = artifact["metadata"]["feature_names"]
    defaults = _default_values()

    st.write(
        "Enter the 14 strict-configuration features expected by the saved model. "
        "Inputs are validated before prediction; invalid or missing values are not sent to the model."
    )

    examples = _load_example_rows()
    choice = "Manual input"
    if examples:
        choice = st.selectbox(
            "Optional: prefill with a real dataset example (for testing/demo)",
            ["Manual input"] + list(examples.keys()),
            key="example_choice",
            on_change=_apply_example,
        )
        if choice != "Manual input":
            row = examples[choice]
            for name in expected:
                defaults[name] = row[name]

    for name in expected:
        key = f"feat_{name}"
        if key not in st.session_state:
            st.session_state[key] = _coerce_value(name, defaults[name])

    with st.form("prediction_form"):

        values = {}
        for group in FEATURE_GROUPS:
            st.subheader(group)
            group_features = [n for n in expected if FEATURE_SCHEMA_BY_NAME[n]["group"] == group]
            cols = st.columns(2)
            for i, name in enumerate(group_features):
                spec = FEATURE_SCHEMA_BY_NAME[name]
                col = cols[i % 2]
                label = f"{spec['label']} ({spec['unit']})"
                help_text = spec["description"]
                key = f"feat_{name}"
                if spec["dtype"] == "int":
                    values[name] = col.number_input(
                        label,
                        min_value=int(spec["min"]),
                        max_value=int(spec["max"]),
                        value=None,

                        step=1,
                        help=help_text,
                        key=key,
                    )
                else:
                    min_value = float(spec["min"]) if "min" in spec else None
                    max_value = float(spec["max"]) if "max" in spec else None
                    # streamlit number_input needs min/max or None; use wide safe bounds
                    values[name] = col.number_input(
                        label,
                        min_value=min_value,
                        max_value=max_value,
                        value=None,

                        step=0.0001 if abs(float(defaults.get(name, 0.0))) < 10 else 0.1,
                        format="%.6f",
                        help=help_text,
                        key=key,
                    )

        submitted = st.form_submit_button("Run classification", type="primary", width='stretch')

    if submitted:
        try:
            result = predict(values, threshold=DEFAULT_DECISION_THRESHOLD)
            st.session_state["last_prediction"] = result
            st.session_state["last_input"] = values
            st.success("Prediction completed. Open the Prediction Results page for details.")
            st.json({
                "predicted_label": result["predicted_label"],
                "pha_probability": round(result["pha_probability"], 6),
                "non_pha_probability": round(result["non_pha_probability"], 6),
                "threshold": result["threshold"],
            })
        except ValidationError as exc:
            st.error(f"Input validation failed: {exc}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


render()

