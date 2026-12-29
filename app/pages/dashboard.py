"""Streamlit page: Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_DECISION_THRESHOLD,
    EXPERIMENTAL_THRESHOLD,
    SCIENTIFIC_DISCLAIMER,
    STRICT_DATA_PATH,
    TARGET_NAME,
)
from src.inference import load_model_artifact
from src.visualization import class_distribution_chart, kpi_card_style, render_kpis


def _load_dataset_stats():
    if not STRICT_DATA_PATH.exists():
        return None
    df = pd.read_csv(STRICT_DATA_PATH)
    total = len(df)
    pha = int((df[TARGET_NAME] == True).sum())
    non_pha = int((df[TARGET_NAME] == False).sum())
    return {"total": total, "pha": pha, "non_pha": non_pha, "pha_pct": pha / total * 100}


def render():
    st.markdown(kpi_card_style(), unsafe_allow_html=True)
    st.title("SpaceGuard")
    st.caption("Machine learning classification of NASA PHA catalog labels")
    st.markdown(f"<div class='disclaimer'><strong>Scope:</strong> {SCIENTIFIC_DISCLAIMER}</div>", unsafe_allow_html=True)

    artifact = load_model_artifact()
    meta = artifact["metadata"]
    holdout = meta.get("holdout_metrics", {})
    stats = _load_dataset_stats()

    kpis = []
    if stats:
        kpis.extend([
            {"label": "Dataset records", "value": f"{stats['total']:,}", "note": "Processed strict configuration"},
            {"label": "PHA records", "value": f"{stats['pha']:,}", "note": f"{stats['pha_pct']:.2f}% of dataset"},
            {"label": "Non-PHA records", "value": f"{stats['non_pha']:,}", "note": f"{100-stats['pha_pct']:.2f}% of dataset"},
        ])
    kpis.extend([
        {"label": "Selected model", "value": "Tuned Random Forest", "note": "Strict config, 14 features"},
        {"label": "Holdout PR-AUC", "value": f"{holdout.get('pr_auc', float('nan')):.4f}", "note": "Original Phase 3 holdout"},
        {"label": "Holdout Recall", "value": f"{holdout.get('recall', float('nan')):.4f}", "note": "Default threshold 0.50"},
    ])
    st.markdown(render_kpis(kpis), unsafe_allow_html=True)

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("What this application does")
        st.write(
            "SpaceGuard loads the verified Phase 3 tuned Random Forest pipeline and uses it to classify "
            "a near-Earth object as PHA or non-PHA based on the same strict 14-feature input schema used during training. "
            "The app provides a prediction, class probabilities, and verified model-evaluation context from Phase 4 artifacts."
        )
        st.write(
            "The default decision threshold is the classifier's standard 0.50 probability rule. "
            f"An experimental OOF-selected threshold ({EXPERIMENTAL_THRESHOLD:.2f}) is shown only as an optional reference; "
            "it does not replace the default decision."
        )
        st.markdown("**Model configuration (saved artifact)**")
        st.code(
            "RandomForestClassifier(n_estimators=350, min_samples_leaf=2, max_features=0.6,\n"
            "                       max_depth=None, class_weight='balanced', random_state=42)\n"
            "Config: strict | Features: 14 | Split: stratified group-aware train/holdout",
            language="text",
        )
    with right:
        if stats:
            st.plotly_chart(class_distribution_chart(stats["pha"], stats["non_pha"]), width='stretch')
        else:
            st.info("Processed strict dataset not found; dataset KPIs unavailable.")

    st.subheader("Verified holdout performance (Phase 3, unchanged)")
    perf = pd.DataFrame([{
        "Model": holdout.get("model", "Random Forest (Tuned)"),
        "PR-AUC": holdout.get("pr_auc"),
        "Recall": holdout.get("recall"),
        "F1": holdout.get("f1"),
        "Accuracy": holdout.get("accuracy"),
        "ROC-AUC": holdout.get("roc_auc"),
        "Balanced accuracy": holdout.get("balanced_accuracy"),
        "Precision": holdout.get("precision"),
    }])
    st.dataframe(perf, width='stretch', hide_index=True)
    st.caption("Metrics come from the saved Phase 3 model metadata / test evaluation artifacts. They were not recomputed in Phase 5.")


render()

