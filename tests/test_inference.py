"""Tests for SpaceGuard inference and validation layers."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import pandas as pd

from src import config
from src.inference import build_input_frame, get_expected_features, load_model_artifact, predict
from src.validation import ValidationError, validate_input


class TestModelLoading(unittest.TestCase):
    def test_loads_saved_artifact(self):
        artifact = load_model_artifact()
        self.assertIn("pipeline", artifact)
        self.assertIn("metadata", artifact)
        self.assertTrue(hasattr(artifact["pipeline"], "predict_proba"))

    def test_expected_features_match_saved_metadata(self):
        artifact = load_model_artifact()
        expected = get_expected_features(artifact)
        self.assertEqual(expected, config.EXPECTED_FEATURES)
        self.assertEqual(expected, artifact["metadata"]["feature_names"])
        self.assertEqual(len(expected), 14)

    def test_missing_artifact_raises(self):
        from src.inference import ModelLoadError

        with self.assertRaises(ModelLoadError):
            load_model_artifact("models/does_not_exist.joblib")


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.valid = {
            "eccentricity": 0.4,
            "semi_major_axis": 1.5,
            "inclination": 10.0,
            "ascending_node_longitude": 120.0,
            "orbital_period": 700.0,
            "perihelion_distance": 0.9,
            "perihelion_argument": 80.0,
            "aphelion_distance": 2.1,
            "mean_anomaly": 45.0,
            "mean_motion": 0.5,
            "jupiter_tisserand_invariant": 4.5,
            "velocity_kps": 14.0,
            "miss_distance_astronomical": 0.2,
            "orbit_uncertainty": 3,
        }

    def test_valid_input_passes_and_preserves_order(self):
        cleaned = validate_input(self.valid)
        self.assertEqual(list(cleaned.keys()), config.EXPECTED_FEATURES)

    def test_missing_value_rejected(self):
        bad = dict(self.valid)
        bad["eccentricity"] = None
        with self.assertRaises(ValidationError):
            validate_input(bad)

    def test_nan_rejected(self):
        bad = dict(self.valid)
        bad["velocity_kps"] = math.nan
        with self.assertRaises(ValidationError):
            validate_input(bad)

    def test_infinite_rejected(self):
        bad = dict(self.valid)
        bad["velocity_kps"] = math.inf
        with self.assertRaises(ValidationError):
            validate_input(bad)

    def test_wrong_feature_count_rejected(self):
        bad = dict(self.valid)
        del bad["mean_motion"]
        with self.assertRaises(ValidationError):
            validate_input(bad)

    def test_extra_feature_rejected(self):
        bad = dict(self.valid)
        bad["extra"] = 1.0
        with self.assertRaises(ValidationError):
            validate_input(bad)

    def test_non_numeric_rejected(self):
        bad = dict(self.valid)
        bad["semi_major_axis"] = "abc"
        with self.assertRaises(ValidationError):
            validate_input(bad)

    def test_out_of_range_rejected(self):
        bad = dict(self.valid)
        bad["eccentricity"] = 1.5
        with self.assertRaises(ValidationError):
            validate_input(bad)

    def test_orbit_uncertainty_must_be_integer_code(self):
        bad = dict(self.valid)
        bad["orbit_uncertainty"] = 2.5
        with self.assertRaises(ValidationError):
            validate_input(bad)

    def test_build_input_frame_column_order(self):
        frame = build_input_frame(self.valid)
        self.assertEqual(list(frame.columns), config.EXPECTED_FEATURES)
        self.assertEqual(len(frame), 1)


class TestPrediction(unittest.TestCase):
    def setUp(self):
        self.sample = {
            "eccentricity": 0.4,
            "semi_major_axis": 1.5,
            "inclination": 10.0,
            "ascending_node_longitude": 120.0,
            "orbital_period": 700.0,
            "perihelion_distance": 0.9,
            "perihelion_argument": 80.0,
            "aphelion_distance": 2.1,
            "mean_anomaly": 45.0,
            "mean_motion": 0.5,
            "jupiter_tisserand_invariant": 4.5,
            "velocity_kps": 14.0,
            "miss_distance_astronomical": 0.2,
            "orbit_uncertainty": 3,
        }

    def test_predict_returns_valid_structure(self):
        result = predict(self.sample)
        self.assertIn(result["predicted_class"], [0, 1])
        self.assertIn(result["predicted_label"], [config.POSITIVE_LABEL, config.NEGATIVE_LABEL])
        self.assertTrue(0.0 <= result["pha_probability"] <= 1.0)
        self.assertTrue(0.0 <= result["non_pha_probability"] <= 1.0)
        self.assertAlmostEqual(result["pha_probability"] + result["non_pha_probability"], 1.0, places=6)
        self.assertEqual(result["threshold"], config.DEFAULT_DECISION_THRESHOLD)
        self.assertTrue(result["threshold_is_default"])
        self.assertEqual(result["feature_names"], config.EXPECTED_FEATURES)

    def test_prediction_consistent_with_threshold(self):
        result = predict(self.sample, threshold=0.5)
        expected = 1 if result["pha_probability"] >= 0.5 else 0
        self.assertEqual(result["predicted_class"], expected)

    def test_invalid_input_blocked_before_prediction(self):
        bad = dict(self.sample)
        bad["orbit_uncertainty"] = math.inf
        with self.assertRaises(ValidationError):
            predict(bad)

    def test_pipeline_consistency_with_direct_call(self):
        artifact = load_model_artifact()
        pipeline = artifact["pipeline"]
        frame = build_input_frame(self.sample)
        direct = pipeline.predict_proba(frame)[0]
        result = predict(self.sample)
        classes = list(pipeline.classes_)
        self.assertAlmostEqual(result["non_pha_probability"], float(direct[classes.index(0)]), places=10)
        self.assertAlmostEqual(result["pha_probability"], float(direct[classes.index(1)]), places=10)

    def test_representative_rows_from_processed_dataset(self):
        data_path = Path(config.STRICT_DATA_PATH)
        if not data_path.exists():
            self.skipTest("Processed strict dataset not available")
        df = pd.read_csv(data_path)
        # representative rows: one PHA, one non-PHA, one median-ish
        pha = df[df[config.TARGET_NAME] == True].iloc[0]
        non_pha = df[df[config.TARGET_NAME] == False].iloc[0]
        mid = df.iloc[len(df) // 2]
        for row in [pha, non_pha, mid]:
            payload = {name: row[name] for name in config.EXPECTED_FEATURES}
            result = predict(payload)
            self.assertIn(result["predicted_class"], [0, 1])
            self.assertAlmostEqual(
                result["pha_probability"] + result["non_pha_probability"], 1.0, places=6
            )

    def test_build_frame_rejects_wrong_columns(self):
        bad = dict(self.sample)
        bad.pop("mean_motion")
        with self.assertRaises(ValidationError):
            build_input_frame(bad)


if __name__ == "__main__":
    unittest.main()
