"""Streamlit page: Model Insights."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    CALIBRATION_FIGURE,
    CALIBRATION_RESULTS_PATH,
    CONFUSION_FIGURE,
    DEFAULT_DECISION_THRESHOLD,
    EXPERIMENTAL_THRESHOLD,
    FEATURE_IMPORTANCE_FIGURE,
    FEATURE_IMPORTANCE_PATH,
    LOCAL_EXPLANATIONS_FIGURE,
    ORBIT_UNCERTAINTY_FIGURE,
    PR_CURVE_FIGURE,
    ROC_PR_TEST_FIGURE,
    THRESHOLD_ANALYSIS_PATH,
)
from src.visualization import calibration_chart, feature_importance_chart, kpi_card_style, threshold_chart


def _safe_read_csv(path):
    return pd.read_csv(path) if path.exists() else None


def _show_image(path, caption):
    if path.exists():
        st.image(str(path), caption=caption, width='stretch')
    else:
        st.warning(f"Artifact not found: {path.name}")


def render():
    st.markdown(kpi_card_style(), unsafe_allow_html=True)
    st.title("Model Insights")
    st.write(
        "This page shows verified Phase 4 artifacts for the saved tuned Random Forest (strict configuration). "
        "No metrics are recomputed in the app."
    )

    tab1, tab2, tab3, tab4 = st.tabs(["Feature importance", "Confusion & curves", "Calibration", "Threshold analysis"])

    with tab1:
        fi = _safe_read_csv(FEATURE_IMPORTANCE_PATH)
        if fi is not None:
            st.plotly_chart(feature_importance_chart(fi), width='stretch')
            st.dataframe(fi, width='stretch', hide_index=True)
        _show_image(FEATURE_IMPORTANCE_FIGURE, "Global feature importance (Phase 4 figure)")
        _show_image(ORBIT_UNCERTAINTY_FIGURE, "Orbit uncertainty analysis (Phase 4 figure)")
        _show_image(LOCAL_EXPLANATIONS_FIGURE, "Local explanation examples (Phase 4 figure)")
        st.info(
            "Interpretation notes: feature importance is model- and data-specific, not causal. "
            "Permutation importance measures performance loss when a feature is shuffled and can be affected by correlated features. "
            "`orbit_uncertainty` is influential but may reflect observational follow-up / catalog quality bias rather than intrinsic physical hazard."
        )

    with tab2:
        _show_image(CONFUSION_FIGURE, "Holdout confusion matrix (default threshold)")
        c1, c2 = st.columns(2)
        with c1:
            _show_image(PR_CURVE_FIGURE, "Training OOF precision-recall curve (Phase 4)")
        with c2:
            _show_image(ROC_PR_TEST_FIGURE, "Test ROC/PR curves (Phase 3 artifact)")
        st.caption("Confusion matrix and test curves are existing Phase 3/4 artifacts. The OOF PR curve is training-only (no holdout).")

    with tab3:
        cal = _safe_read_csv(CALIBRATION_RESULTS_PATH)
        if cal is not None:
            st.plotly_chart(calibration_chart(cal), width='stretch')
            st.dataframe(cal, width='stretch', hide_index=True)
        _show_image(CALIBRATION_FIGURE, "Reliability / calibration diagram (nested CV, Phase 4)")
        st.caption(
            "Calibration was evaluated with nested group-aware cross-validation on training data only. "
            "The saved deployed model is the original uncalibrated Random Forest pipeline."
        )

    with tab4:
        th = _safe_read_csv(THRESHOLD_ANALYSIS_PATH)
        if th is not None:
            st.plotly_chart(threshold_chart(th, DEFAULT_DECISION_THRESHOLD, EXPERIMENTAL_THRESHOLD), width='stretch')
            st.dataframe(th, width='stretch', hide_index=True)
            st.warning(
                "Threshold analysis used training-only OOF predictions. Default app threshold remains 0.50. "
                "The 0.40 point is an experimental operating point, not a NASA hazard threshold and not selected on holdout."
            )
        else:
            st.warning("threshold_analysis.csv not found.")


render()

