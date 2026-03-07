from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raman_hsp70.data import CenterSample, MapSpectrum
from raman_hsp70.preprocessing import CenterMetadataFeatureExtractor, FeatureAxis, align_to_grid


class DummyExtractor:
    def fit(self, X, y=None):
        self.feature_axis_ = FeatureAxis(
            wavenumbers=np.array([1.0, 2.0], dtype=np.float32),
            regions=np.array(["dummy", "dummy"], dtype=object),
        )
        return self

    def transform(self, X):
        return np.ones((len(X), 2), dtype=np.float32)

    def get_feature_axis(self):
        return self.feature_axis_


def _center_sample(brain_region: str) -> CenterSample:
    spectrum = MapSpectrum(
        path="dummy.txt",
        expected_center="1500",
        detected_center="1500",
        wave=np.array([934.0, 933.0, 932.0], dtype=np.float32),
        intensity=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        pixel_count=1,
        n_waves=3,
        x_count=1,
        y_count=1,
    )
    return CenterSample(
        sample_id=f"g:{brain_region}:1500",
        pair_sample_id=f"g:{brain_region}",
        label="control",
        group_id="g",
        record_id=f"{brain_region}_control_map",
        anatomy=brain_region,
        brain_region=brain_region,
        center="1500",
        spectrum=spectrum,
    )


class AlignToGridTests(unittest.TestCase):
    def test_align_to_grid_accepts_ascending_input(self):
        wave = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        intensity = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        target = np.array([1.5, 2.5], dtype=np.float32)
        aligned = align_to_grid(wave, intensity, target)
        np.testing.assert_allclose(aligned, np.array([15.0, 25.0], dtype=np.float32))

    def test_align_to_grid_accepts_descending_input(self):
        wave = np.array([3.0, 2.0, 1.0], dtype=np.float32)
        intensity = np.array([30.0, 20.0, 10.0], dtype=np.float32)
        target = np.array([1.5, 2.5], dtype=np.float32)
        aligned = align_to_grid(wave, intensity, target)
        np.testing.assert_allclose(aligned, np.array([15.0, 25.0], dtype=np.float32))

    def test_align_to_grid_rejects_non_monotonic_input(self):
        wave = np.array([1.0, 3.0, 2.0], dtype=np.float32)
        intensity = np.array([10.0, 30.0, 20.0], dtype=np.float32)
        target = np.array([2.0], dtype=np.float32)
        with self.assertRaises(ValueError):
            align_to_grid(wave, intensity, target)


class MetadataExtractorTests(unittest.TestCase):
    def test_unseen_brain_region_raises(self):
        extractor = CenterMetadataFeatureExtractor(DummyExtractor()).fit([_center_sample("cortex")])
        with self.assertRaises(ValueError):
            extractor.transform([_center_sample("striatum")])


if __name__ == "__main__":
    unittest.main()
