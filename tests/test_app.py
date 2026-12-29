"""Streamlit AppTest suite for the SpaceGuard multi-page application."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
PAGE_SPECS = [
    ("pages/dashboard.py", "SpaceGuard"),
    ("pages/classify.py", "Asteroid Classification"),
    ("pages/results.py", "Prediction Results"),
    ("pages/insights.py", "Model Insights"),
    ("pages/about.py", "About SpaceGuard"),
]


class TestSpaceGuardApp(unittest.TestCase):
    def test_dashboard_and_sidebar_render_without_exceptions(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Dashboard raised exception: {at.exception}")
        self.assertEqual([t.value for t in at.title], ["SpaceGuard"])
        sidebar_markdown = "\n".join(m.value for m in at.sidebar.markdown)
        self.assertIn("SpaceGuard", sidebar_markdown)
        self.assertIn("Tuned Random Forest", sidebar_markdown)

    def test_all_five_pages_navigate_cleanly(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

        for page_rel_path, expected_title in PAGE_SPECS:
            at.switch_page(page_rel_path).run()
            self.assertFalse(
                at.exception,
                f"Page '{page_rel_path}' raised exception: {at.exception}",
            )
            self.assertIn(expected_title, [t.value for t in at.title])

    def test_classification_submission_populates_results_page(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        at.switch_page("pages/classify.py").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.button), 1)

        at.button[0].click().run()
        self.assertFalse(at.exception, f"Classification submit raised exception: {at.exception}")
        self.assertGreaterEqual(len(at.success), 1)

        at.switch_page("pages/results.py").run()
        self.assertFalse(at.exception, f"Prediction Results raised exception: {at.exception}")
        self.assertEqual([t.value for t in at.title], ["Prediction Results"])
        self.assertIn("last_prediction", at.session_state)


if __name__ == "__main__":
    unittest.main()
