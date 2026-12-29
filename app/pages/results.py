"""Streamlit page: Prediction Results."""

from __future__ import annotations

import streamlit as st

from src.config import (
    DEFAULT_DECISION_THRESHOLD,
    EXPERIMENTAL_THRESHOLD,
    EXPERIMENTAL_THRESHOLD_NOTE,
    PROBABILITY_DISCLAIMER_UNCALIBRATED,
    SCIENTIFIC_DISCLAIMER,
)
from src.visualization import kpi_card_style, probability_bar, probability_gauge, render_kpis


def render():
    st.markdown(kpi_card_style(), unsafe_allow_html=True)
    st.title("Prediction Results")
    st.markdown(f"<div class='disclaimer'><strong>Scope:</strong> {SCIENTIFIC_DISCLAIMER}</div>", unsafe_allow_html=True)

    result = st.session_state.get("last_prediction")
    if not result:
        st.info("No prediction yet. Go to 'Asteroid Classification' and submit a valid input.")
        return

    pred_label = result["predicted_label"]
    p_pha = result["pha_probability"]
    p_non = result["non_pha_probability"]
    default_threshold = result.get("default_threshold", DEFAULT_DECISION_THRESHOLD)

    kpis = [
        {"label": "Predicted class", "value": "PHA" if result["predicted_class"] == 1 else "Non-PHA", "note": pred_label},
        {"label": "PHA probability", "value": f"{p_pha:.2%}", "note": "Saved pipeline class score"},
        {"label": "Non-PHA probability", "value": f"{p_non:.2%}", "note": "Saved pipeline class score"},
        {"label": "Default threshold", "value": f"{default_threshold:.2f}", "note": "Saved classifier decision rule"},
    ]
    st.markdown(render_kpis(kpis), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(probability_gauge(p_pha, default_threshold), width='stretch')
    with c2:
        st.plotly_chart(probability_bar(p_pha, p_non), width='stretch')

    st.subheader("Decision details")
    st.write(
        f"The saved model assigns **{p_pha:.2%}** probability to the PHA class and **{p_non:.2%}** to the non-PHA class. "
        f"Using the default decision threshold of **{default_threshold:.2f}**, the predicted catalog label is **{pred_label}**."
    )
    st.warning(
        "This is a model prediction of an existing NASA PHA catalog label based on the provided features. "
        "It is not an asteroid impact probability, not a collision forecast, and not an operational hazard assessment."
    )
    st.info(PROBABILITY_DISCLAIMER_UNCALIBRATED)

    st.subheader("Optional experimental operating point (not default)")
    show_exp = st.checkbox(
        f"Show experimental threshold {EXPERIMENTAL_THRESHOLD:.2f} comparison (training OOF only)",
        value=False,
    )
    if show_exp:
        exp_pred = 1 if p_pha >= EXPERIMENTAL_THRESHOLD else 0
        exp_label = "Potentially Hazardous (PHA)" if exp_pred == 1 else "Non-Hazardous (Non-PHA)"
        st.markdown(f"**Experimental threshold:** {EXPERIMENTAL_THRESHOLD:.2f}")
        st.markdown(f"**Experimental-label outcome (for reference only):** {exp_label}")
        st.caption(EXPERIMENTAL_THRESHOLD_NOTE)
        st.caption(
            "The default 0.50 decision shown above remains the application's prediction. "
            "The 0.40 point is not applied as the default and was not selected using the holdout."
        )

    with st.expander("Input values used"):
        st.json(result.get("input_row", {}))


render()

