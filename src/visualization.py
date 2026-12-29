"""Shared plotting helpers for the SpaceGuard app."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def kpi_card_style() -> str:
    return """
<style>
.kpi-grid {display:grid; grid-template-columns: repeat(auto-fit,minmax(180px,1fr)); gap:14px; margin: 0.5rem 0 1rem 0;}
.kpi {background: linear-gradient(135deg,#121b2f 0%, #17243d 100%); border:1px solid #263552; border-radius:14px; padding:16px 16px 14px 16px; box-shadow:0 2px 10px rgba(0,0,0,0.25);}
.kpi .label {color:#9fb3d1; font-size:0.82rem; margin-bottom:6px; text-transform:uppercase; letter-spacing:0.04em;}
.kpi .value {color:#eef5ff; font-size:1.7rem; font-weight:700; line-height:1.1;}
.kpi .note {color:#8ea2c2; font-size:0.78rem; margin-top:8px;}
.disclaimer {background:#17243d; border-left:4px solid #7c8cff; padding:12px 14px; border-radius:8px; color:#d8e5f7; margin:0.5rem 0 1rem 0;}
.small-muted {color:#9fb3d1; font-size:0.9rem;}
</style>
"""


def render_kpis(items: list[dict[str, str]]) -> str:
    cards = []
    for item in items:
        note = f"<div class='note'>{item.get('note','')}</div>" if item.get("note") else ""
        cards.append(
            f"<div class='kpi'><div class='label'>{item['label']}</div>"
            f"<div class='value'>{item['value']}</div>{note}</div>"
        )
    return f"<div class='kpi-grid'>{''.join(cards)}</div>"


def class_distribution_chart(pha_count: int, non_pha_count: int):
    df = pd.DataFrame(
        {"Class": ["Non-PHA (False)", "PHA (True)"], "Count": [non_pha_count, pha_count]}
    )
    fig = px.bar(
        df,
        x="Class",
        y="Count",
        color="Class",
        color_discrete_map={"Non-PHA (False)": "#3b82c4", "PHA (True)": "#d95f6a"},
        text="Count",
        title="Class Distribution (Strict Dataset)",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6eefc",
        showlegend=False,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig.update_traces(textposition="outside")
    return fig


def probability_gauge(pha_probability: float, threshold: float):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pha_probability * 100,
            number={"suffix": "%", "font": {"color": "#eef5ff", "size": 42}},
            title={"text": "PHA class probability", "font": {"color": "#d8e5f7", "size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#9fb3d1"},
                "bar": {"color": "#7c8cff"},
                "bgcolor": "#0e1626",
                "steps": [
                    {"range": [0, threshold * 100], "color": "#1f4b5f"},
                    {"range": [threshold * 100, 100], "color": "#6b2f45"},
                ],
                "threshold": {
                    "line": {"color": "#ffffff", "width": 4},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#e6eefc",
        height=320,
        margin=dict(l=30, r=30, t=50, b=10),
    )
    return fig


def probability_bar(pha_probability: float, non_pha_probability: float):
    df = pd.DataFrame(
        {
            "Class": ["Non-PHA", "PHA"],
            "Probability": [non_pha_probability, pha_probability],
        }
    )
    fig = px.bar(
        df,
        x="Class",
        y="Probability",
        color="Class",
        color_discrete_map={"Non-PHA": "#3b82c4", "PHA": "#d95f6a"},
        text=df["Probability"].map(lambda v: f"{v:.2%}"),
        range_y=[0, 1],
        title="Class Probability",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6eefc",
        showlegend=False,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig.update_traces(textposition="outside")
    return fig


def feature_importance_chart(df: pd.DataFrame, top_n: int = 14):
    view = df.nsmallest(top_n, "permutation_rank").sort_values("permutation_importance_mean", ascending=True)
    fig = px.bar(
        view,
        x="permutation_importance_mean",
        y="feature",
        orientation="h",
        error_x="permutation_importance_std",
        title="Permutation Importance (Holdout, PR-AUC loss)",
        labels={"permutation_importance_mean": "Mean PR-AUC decrease", "feature": "Feature"},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6eefc",
        margin=dict(l=20, r=20, t=50, b=20),
        height=520,
    )
    fig.update_traces(marker_color="#7c8cff")
    return fig


def threshold_chart(df: pd.DataFrame, default_threshold: float, experimental_threshold: float):
    fig = go.Figure()
    for col, color in [("precision", "#60a5fa"), ("recall", "#f59e7a"), ("f1", "#7dd3a8")]:
        fig.add_trace(go.Scatter(x=df["threshold"], y=df[col], mode="lines+markers", name=col, line=dict(color=color)))
    fig.add_vline(x=default_threshold, line_dash="dash", line_color="#ffffff", annotation_text="Default 0.50")
    fig.add_vline(x=experimental_threshold, line_dash="dot", line_color="#f2c14e", annotation_text="Experimental 0.40")
    fig.update_layout(
        title="Threshold Analysis (Training OOF only)",
        xaxis_title="Threshold",
        yaxis_title="Score",
        yaxis_range=[0, 1],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6eefc",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def calibration_chart(df: pd.DataFrame):
    view = df.copy()
    fig = px.bar(
        view,
        x="method",
        y=["brier_score", "expected_calibration_error"],
        barmode="group",
        title="Calibration Metrics (Nested CV, lower is better)",
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e6eefc",
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis_title="",
    )
    return fig

