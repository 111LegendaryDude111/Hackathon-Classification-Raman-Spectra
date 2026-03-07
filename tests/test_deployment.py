from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raman_hsp70.data import CenterSample
from raman_hsp70.deployment import SingleSpectrumClassifier, parse_single_spectrum_txt


class DummyEstimator:
    def __init__(self, classes, predictions, probabilities):
        self.classes_ = np.array(classes, dtype=object)
        self._predictions = np.array(predictions, dtype=object)
        self._probabilities = np.array(probabilities, dtype=np.float32)

    def predict(self, X):
        return self._predictions[: len(X)]

    def predict_proba(self, X):
        return self._probabilities[: len(X)]


def _write_spectrum(path: Path, rows: list[tuple[float, ...]], header: str) -> None:
    path.write_text(
        header + "\n" + "\n".join("\t".join(str(value) for value in row) for row in rows) + "\n",
        encoding="utf-8",
    )


class ParseSingleSpectrumTests(unittest.TestCase):
    def test_parse_two_column_spectrum_detects_center(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            spectrum_path = Path(tmp_dir) / "sample_center1500.txt"
            _write_spectrum(
                spectrum_path,
                [
                    (2000.0, 10.0),
                    (1999.0, 11.0),
                    (1998.0, 12.0),
                ],
                "#Wave\t#Intensity",
            )
            sample = parse_single_spectrum_txt(spectrum_path)
        self.assertIsInstance(sample, CenterSample)
        self.assertEqual(sample.center, "1500")
        self.assertEqual(sample.spectrum.pixel_count, 1)
        np.testing.assert_allclose(sample.spectrum.intensity, np.array([10.0, 11.0, 12.0], dtype=np.float32))

    def test_parse_four_column_map_aggregates_pixels(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            spectrum_path = Path(tmp_dir) / "sample_center2900.txt"
            _write_spectrum(
                spectrum_path,
                [
                    (0.0, 0.0, 2901.0, 1.0),
                    (0.0, 0.0, 2900.0, 3.0),
                    (1.0, 0.0, 2901.0, 5.0),
                    (1.0, 0.0, 2900.0, 7.0),
                ],
                "#X\t#Y\t#Wave\t#Intensity",
            )
            sample = parse_single_spectrum_txt(spectrum_path, aggregation="median")
        self.assertEqual(sample.center, "2900")
        self.assertEqual(sample.spectrum.pixel_count, 2)
        np.testing.assert_allclose(sample.spectrum.wave, np.array([2901.0, 2900.0], dtype=np.float32))
        np.testing.assert_allclose(sample.spectrum.intensity, np.array([3.0, 5.0], dtype=np.float32))

    def test_parse_two_column_repeated_blocks_aggregates_rows(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            spectrum_path = Path(tmp_dir) / "stacked_center1500.txt"
            _write_spectrum(
                spectrum_path,
                [
                    (2000.0, 1.0),
                    (1999.0, 3.0),
                    (2000.0, 5.0),
                    (1999.0, 7.0),
                ],
                "#Wave\t#Intensity",
            )
            sample = parse_single_spectrum_txt(spectrum_path, aggregation="median")
        self.assertEqual(sample.center, "1500")
        self.assertEqual(sample.spectrum.pixel_count, 2)
        np.testing.assert_allclose(sample.spectrum.wave, np.array([2000.0, 1999.0], dtype=np.float32))
        np.testing.assert_allclose(sample.spectrum.intensity, np.array([3.0, 5.0], dtype=np.float32))


class SingleSpectrumClassifierTests(unittest.TestCase):
    def test_classifier_routes_predictions_by_center(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            low_path = Path(tmp_dir) / "low.txt"
            high_path = Path(tmp_dir) / "high.txt"
            _write_spectrum(low_path, [(2000.0, 1.0), (1999.0, 2.0)], "#Wave\t#Intensity")
            _write_spectrum(high_path, [(2901.0, 3.0), (2900.0, 4.0)], "#Wave\t#Intensity")
            low_sample = parse_single_spectrum_txt(low_path)
            high_sample = parse_single_spectrum_txt(high_path)
        bundle = SingleSpectrumClassifier(
            {
                "1500": DummyEstimator(
                    classes=["control", "endo", "exo"],
                    predictions=["endo"],
                    probabilities=[[0.1, 0.8, 0.1]],
                ),
                "2900": DummyEstimator(
                    classes=["control", "endo", "exo"],
                    predictions=["exo"],
                    probabilities=[[0.2, 0.2, 0.6]],
                ),
            }
        )
        predictions = bundle.predict([low_sample, high_sample])
        probabilities = bundle.predict_proba([low_sample, high_sample])
        self.assertEqual(predictions.tolist(), ["endo", "exo"])
        np.testing.assert_allclose(probabilities[0], np.array([0.1, 0.8, 0.1], dtype=np.float32))
        np.testing.assert_allclose(probabilities[1], np.array([0.2, 0.2, 0.6], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
