"""SpaceGuard Streamlit application entry point."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path


def _suppress_win_connection_reset() -> None:
    """Suppress harmless WinError 10054 ConnectionResetError from Proactor loop."""
    if sys.platform != "win32":
        return
    _default = asyncio.BaseEventLoop.default_exception_handler

    def _handler(self: asyncio.BaseEventLoop, context: dict) -> None:
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
            return
        _default(self, context)

    asyncio.BaseEventLoop.default_exception_handler = _handler  # type: ignore[assignment]


_suppress_win_connection_reset()

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.config import SCIENTIFIC_DISCLAIMER  # noqa: E402


st.set_page_config(
    page_title="SpaceGuard",
    page_icon="☄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.stApp {background: linear-gradient(180deg, #0b1220 0%, #101a2d 100%); color: #e6eefc;}
[data-testid="stSidebar"] {background: #0f1830; border-right: 1px solid #22314f;}
[data-testid="stSidebar"] * {color: #dce8f8;}
h1,h2,h3 {color: #f3f7ff;}
.block-container {padding-top: 1.8rem;}
div[data-testid="stMetric"] {background:#121b2f; border:1px solid #263552; border-radius:12px; padding:10px;}
</style>
""",
    unsafe_allow_html=True,
)

PAGES = [
    st.Page(
        "pages/dashboard.py",
        title="Dashboard",
        icon=":material/space_dashboard:",
        url_path="dashboard",
        default=True,
    ),
    st.Page(
        "pages/classify.py",
        title="Asteroid Classification",
        icon=":material/public:",
        url_path="classify",
    ),
    st.Page(
        "pages/results.py",
        title="Prediction Results",
        icon=":material/analytics:",
        url_path="results",
    ),
    st.Page(
        "pages/insights.py",
        title="Model Insights",
        icon=":material/insights:",
        url_path="insights",
    ),
    st.Page(
        "pages/about.py",
        title="About SpaceGuard",
        icon=":material/info:",
        url_path="about",
    ),
]


def main() -> None:
    st.sidebar.markdown("## ☄️ SpaceGuard")
    st.sidebar.caption("PHA catalog-label classifier (academic)")
    current_page = st.navigation(PAGES, position="sidebar", expanded=True)
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model:** Tuned Random Forest (strict)")
    st.sidebar.markdown("**Decision threshold:** 0.50 (default)")
    st.sidebar.markdown("**Experimental OOF point:** 0.40 (reference only)")
    st.sidebar.markdown("---")
    st.sidebar.caption(SCIENTIFIC_DISCLAIMER)
    current_page.run()


main()
