from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raman_hsp70.data import MapSpectrum, PairedSample
from raman_hsp70.models import CenterLateFusionClassifier, PLSDAClassifier


class DummyEstimator:
    def __init__(self, classes, predictions, probabilities):
        self.classes_ = np.array(classes, dtype=object)
        self._predictions = np.array(predictions, dtype=object)
        self._probabilities = np.array(probabilities, dtype=np.float32)

    def predict(self, X):
        return self._predictions[: len(X)]

    def predict_proba(self, X):
        return self._probabilities[: len(X)]


def _paired_sample() -> PairedSample:
    center1500 = MapSpectrum(
        path="center1500.txt",
        expected_center="1500",
        detected_center="1500",
        wave=np.array([934.0, 933.0, 932.0], dtype=np.float32),
        intensity=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        pixel_count=1,
        n_waves=3,
        x_count=1,
        y_count=1,
    )
    center2900 = MapSpectrum(
        path="center2900.txt",
        expected_center="2900",
        detected_center="2900",
        wave=np.array([2462.0, 2461.0, 2460.0], dtype=np.float32),
        intensity=np.array([3.0, 2.0, 1.0], dtype=np.float32),
        pixel_count=1,
        n_waves=3,
        x_count=1,
        y_count=1,
    )
    return PairedSample(
        sample_id="g:sample",
        label="control",
        group_id="g",
        record_id="cortex_control_map",
        anatomy="cortex",
        brain_region="cortex",
        center1500=center1500,
        center2900=center2900,
    )


class PLSDAClassifierTests(unittest.TestCase):
    def test_predict_proba_is_normalized(self):
        X = np.array(
            [
                [0.0, 0.0, 0.2],
                [0.2, 0.1, 0.0],
                [0.1, 0.3, 0.1],
                [1.0, 1.1, 0.9],
                [1.2, 0.8, 1.0],
                [0.9, 1.0, 1.2],
                [2.0, 2.1, 1.9],
                [2.2, 1.8, 2.0],
                [1.9, 2.0, 2.2],
            ],
            dtype=np.float32,
        )
        y = np.array(
            ["control", "control", "control", "endo", "endo", "endo", "exo", "exo", "exo"],
            dtype=object,
        )
        model = PLSDAClassifier(n_components=2).fit(X, y)
        probabilities = model.predict_proba(X)
        self.assertEqual(probabilities.shape, (9, 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(9), atol=1e-6)


class CenterLateFusionClassifierTests(unittest.TestCase):
    def test_single_center_predict_uses_estimator_prediction(self):
        sample = _paired_sample()
        bundle = CenterLateFusionClassifier(
            {
                "2900": DummyEstimator(
                    classes=["control", "endo", "exo"],
                    predictions=["control"],
                    probabilities=[[0.2, 0.1, 0.7]],
                )
            }
        )
        prediction = bundle.predict([sample])
        self.assertEqual(prediction.tolist(), ["control"])

    def test_tie_break_uses_probabilities_for_voted_classes(self):
        sample = _paired_sample()
        bundle = CenterLateFusionClassifier(
            {
                "1500": DummyEstimator(
                    classes=["control", "endo", "exo"],
                    predictions=["control"],
                    probabilities=[[0.45, 0.40, 0.15]],
                ),
                "2900": DummyEstimator(
                    classes=["control", "endo", "exo"],
                    predictions=["endo"],
                    probabilities=[[0.20, 0.60, 0.20]],
                ),
            }
        )
        prediction = bundle.predict([sample])
        probabilities = bundle.predict_proba([sample])
        self.assertEqual(prediction.tolist(), ["endo"])
        np.testing.assert_allclose(probabilities[0], np.array([0.325, 0.5, 0.175], dtype=np.float32), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
