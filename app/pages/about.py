"""Streamlit page: About SpaceGuard."""

from __future__ import annotations

import streamlit as st

from src.config import SCIENTIFIC_DISCLAIMER
from src.visualization import kpi_card_style


def render():
    st.markdown(kpi_card_style(), unsafe_allow_html=True)
    st.title("About SpaceGuard")
    st.markdown(f"<div class='disclaimer'><strong>Scope:</strong> {SCIENTIFIC_DISCLAIMER}</div>", unsafe_allow_html=True)

    st.subheader("Project motivation")
    st.write(
        "SpaceGuard is an academic ML project that studies how orbital and close-approach features relate to "
        "NASA's Potentially Hazardous Asteroid (PHA) catalog label. It demonstrates an end-to-end scientific ML workflow: "
        "data audit, leakage-aware preprocessing, group-aware evaluation, calibration/threshold analysis, and deployment."
    )

    st.subheader("Methodology")
    st.markdown(
        "- **Data:** NASA/JPL-style NEO catalog data (strict processed configuration).\n"
        "- **Target:** existing `is_potentially_hazardous` catalog label (binary).\n"
        "- **Preprocessing:** strict leakage-resistant feature set (14 features); no target-defining features.\n"
        "- **Split:** stratified group-aware train/holdout by orbital proximity/grouping to reduce leakage.\n"
        "- **Model:** tuned Random Forest (`n_estimators=350`, `min_samples_leaf=2`, `max_features=0.6`, `max_depth=None`, `class_weight='balanced'`).\n"
        "- **Evaluation:** CV/holdout PR-AUC, recall, F1, ROC-AUC; Phase 4 error analysis, threshold analysis (OOF), nested calibration checks."
    )

    st.subheader("What SpaceGuard does / does not do")
    c1, c2 = st.columns(2)
    with c1:
        st.success("Does")
        st.markdown(
            "- Classifies an object as PHA/non-PHA **catalog label** given the 14 strict features.\n"
            "- Shows model probabilities and verified evaluation context.\n"
            "- Makes limitations visible."
        )
    with c2:
        st.error("Does not")
        st.markdown(
            "- Predict actual asteroid impact or collision probability.\n"
            "- Perform orbital mechanics simulation or physical risk assessment.\n"
            "- Replace NASA CNEOS/Sentry/ESA NEOCC or professional monitoring."
        )

    st.subheader("Known limitations")
    st.markdown(
        "- **Label is catalog-derived:** PHA is a rule-based catalog designation; the model learns label patterns, not impact physics.\n"
        "- **Class imbalance:** PHAs are a minority class (~10.6% in strict dataset).\n"
        "- **Observational bias:** `orbit_uncertainty` can reflect follow-up/tracking bias, not danger.\n"
        "- **Correlated features:** orbital variables are physically correlated; importance is not causal.\n"
        "- **No calibration guarantee:** raw RF probabilities are not guaranteed calibrated real-world probabilities.\n"
        "- **Threshold tradeoff:** lower threshold increases recall but also false positives (OOF analysis only)."
    )

    st.subheader("Ethical / scientific use")
    st.write(
        "Use this tool only for educational and research demonstration. Do not use it for public safety decisions, "
        "emergency response, or real-world impact-risk claims. For real asteroid risk assessment, consult official sources "
        "such as NASA CNEOS/Sentry."
    )


render()

