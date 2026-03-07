from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.signal import medfilt, savgol_filter
from scipy.sparse.linalg import spsolve
from sklearn.base import BaseEstimator, TransformerMixin

from .config import GridConfig, PreprocessingConfig
from .data import CenterSample, PairedSample


@dataclass(frozen=True)
class FeatureAxis:
    wavenumbers: np.ndarray
    regions: np.ndarray


def _als_baseline(y: np.ndarray, lam: float, p: float, n_iter: int) -> np.ndarray:
    length = y.shape[0]
    diff = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(length - 2, length), format="csc")
    penalty = lam * (diff.T @ diff)
    weights = np.ones(length, dtype=np.float64)
    baseline = y.astype(np.float64, copy=True)
    for _ in range(n_iter):
        weight_matrix = sparse.spdiags(weights, 0, length, length)
        baseline = spsolve(weight_matrix + penalty, weights * y)
        weights = p * (y > baseline) + (1.0 - p) * (y <= baseline)
    return baseline.astype(np.float32)


def _airpls_baseline(y: np.ndarray, lam: float, n_iter: int) -> np.ndarray:
    length = y.shape[0]
    diff = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(length - 2, length), format="csc")
    penalty = lam * (diff.T @ diff)
    weights = np.ones(length, dtype=np.float64)
    baseline = y.astype(np.float64, copy=True)
    for iteration in range(1, n_iter + 1):
        weight_matrix = sparse.spdiags(weights, 0, length, length)
        baseline = spsolve(weight_matrix + penalty, weights * y)
        residual = y - baseline
        negative = residual < 0
        if not np.any(negative):
            break
        sum_negative = np.abs(residual[negative]).sum()
        if sum_negative <= 1e-12:
            break
        weights[:] = 0.0
        weights[negative] = np.exp(iteration * np.abs(residual[negative]) / sum_negative)
        peak_weight = float(np.max(weights[negative])) if np.any(negative) else 1.0
        weights[0] = peak_weight
        weights[-1] = peak_weight
    return baseline.astype(np.float32)


def build_fixed_grids(grid: GridConfig) -> tuple[np.ndarray, np.ndarray]:
    fingerprint = np.arange(
        grid.fingerprint_min,
        grid.fingerprint_max + grid.fingerprint_step / 2.0,
        grid.fingerprint_step,
        dtype=np.float32,
    )
    high = np.arange(
        grid.high_min,
        grid.high_max + grid.high_step / 2.0,
        grid.high_step,
        dtype=np.float32,
    )
    return fingerprint, high


def align_to_grid(wave: np.ndarray, intensity: np.ndarray, target_grid: np.ndarray) -> np.ndarray:
    wave = np.asarray(wave, dtype=np.float32)
    intensity = np.asarray(intensity, dtype=np.float32)
    if wave.ndim != 1 or intensity.ndim != 1:
        raise ValueError("Wavenumbers and intensities must be 1D arrays.")
    if wave.shape[0] != intensity.shape[0]:
        raise ValueError("Wavenumbers and intensities must have the same length.")
    if wave.shape[0] == 0:
        raise ValueError("Spectrum is empty.")
    diffs = np.diff(wave)
    if np.all(diffs > 0):
        ordered_wave = wave
        ordered_intensity = intensity
    elif np.all(diffs < 0):
        ordered_wave = wave[::-1]
        ordered_intensity = intensity[::-1]
    else:
        raise ValueError("Wavenumbers must be strictly monotonic for interpolation.")
    return np.interp(target_grid, ordered_wave, ordered_intensity).astype(np.float32)


def despike_signal(y: np.ndarray, preprocessing: PreprocessingConfig) -> np.ndarray:
    window = max(3, int(preprocessing.despike_window) | 1)
    median_filtered = medfilt(y, kernel_size=window)
    residual = y - median_filtered
    mad = np.median(np.abs(residual - np.median(residual)))
    if mad <= 1e-12:
        return y.copy()
    zscore = 0.6745 * residual / mad
    cleaned = y.copy()
    mask = np.abs(zscore) > preprocessing.despike_zscore_threshold
    cleaned[mask] = median_filtered[mask]
    return cleaned


def baseline_signal(
    y: np.ndarray,
    preprocessing: PreprocessingConfig,
    baseline_method_override: str | None = None,
) -> np.ndarray:
    method = baseline_method_override or preprocessing.baseline_method
    if method == "airpls":
        return _airpls_baseline(
            y=y,
            lam=preprocessing.baseline_lambda,
            n_iter=preprocessing.baseline_iterations,
        )
    if method == "als":
        return _als_baseline(
            y=y,
            lam=preprocessing.baseline_lambda,
            p=preprocessing.baseline_p,
            n_iter=preprocessing.baseline_iterations,
        )
    raise ValueError(f"Unsupported baseline method: {method}")


def sg_feature_block(
    corrected: np.ndarray,
    target_grid: np.ndarray,
    preprocessing: PreprocessingConfig,
    derivative_mode: str = "none",
) -> np.ndarray:
    if preprocessing.savgol_window <= 1:
        if derivative_mode != "none":
            raise ValueError("Savitzky-Golay derivatives require savgol_window > 1.")
        return corrected.astype(np.float32)
    delta = float(target_grid[1] - target_grid[0]) if target_grid.shape[0] > 1 else 1.0
    modes = {
        "none": [0],
        "first": [1],
        "second": [2],
        "concat": [0, 1, 2],
    }
    if derivative_mode not in modes:
        raise ValueError(f"Unsupported derivative mode: {derivative_mode}")
    blocks = [
        savgol_filter(
            corrected,
            window_length=preprocessing.savgol_window,
            polyorder=preprocessing.savgol_polyorder,
            deriv=deriv,
            delta=delta,
            mode="interp",
        ).astype(np.float32)
        for deriv in modes[derivative_mode]
    ]
    return np.concatenate(blocks).astype(np.float32)


def prepare_region(
    wave: np.ndarray,
    intensity: np.ndarray,
    target_grid: np.ndarray,
    preprocessing: PreprocessingConfig,
    derivative_mode: str = "none",
    baseline_method_override: str | None = None,
) -> np.ndarray:
    aligned = align_to_grid(wave, intensity, target_grid)
    despiked = despike_signal(aligned, preprocessing)
    baseline = baseline_signal(despiked, preprocessing, baseline_method_override)
    corrected = despiked - baseline
    return sg_feature_block(
        corrected=corrected,
        target_grid=target_grid,
        preprocessing=preprocessing,
        derivative_mode=derivative_mode,
    )


def _normalize_from_grids(
    vector: np.ndarray,
    method: str,
    grids: tuple[np.ndarray, ...],
    peak_reference_cm1: float,
    peak_window_cm1: float,
    peak_grid_index: int = 0,
) -> np.ndarray:
    eps = 1e-8
    if method == "snv":
        mean = float(vector.mean())
        std = float(vector.std(ddof=0))
        if not np.isfinite(std) or std <= eps:
            std = 1.0
        return ((vector - mean) / std).astype(np.float32)

    if method == "l2":
        scale = float(np.linalg.norm(vector))
    elif method == "area":
        scale = 0.0
        offset = 0
        for grid in grids:
            next_offset = offset + grid.shape[0]
            scale += float(np.trapezoid(np.abs(vector[offset:next_offset]), grid))
            offset = next_offset
    elif method == "peak":
        reference_grid = grids[peak_grid_index]
        offset = int(sum(grid.shape[0] for grid in grids[:peak_grid_index]))
        segment = vector[offset : offset + reference_grid.shape[0]]
        mask = (reference_grid >= peak_reference_cm1 - peak_window_cm1) & (
            reference_grid <= peak_reference_cm1 + peak_window_cm1
        )
        if np.any(mask):
            scale = float(np.max(np.abs(segment[mask])))
        else:
            scale = float(np.linalg.norm(vector))
    else:
        raise ValueError(f"Unsupported normalization method: {method}")

    if not np.isfinite(scale) or scale <= eps:
        scale = float(np.linalg.norm(vector))
    if not np.isfinite(scale) or scale <= eps:
        scale = 1.0
    return (vector / scale).astype(np.float32)


def normalize_vector(
    vector: np.ndarray,
    method: str,
    fingerprint_grid: np.ndarray,
    high_grid: np.ndarray,
    peak_reference_cm1: float,
    peak_window_cm1: float,
) -> np.ndarray:
    return _normalize_from_grids(
        vector=vector,
        method=method,
        grids=(fingerprint_grid, high_grid),
        peak_reference_cm1=peak_reference_cm1,
        peak_window_cm1=peak_window_cm1,
        peak_grid_index=0,
    )


def center_grid(center: str, grid: GridConfig) -> tuple[np.ndarray, str]:
    if center == "1500":
        return (
            np.arange(
                grid.fingerprint_min,
                grid.fingerprint_max + grid.fingerprint_step / 2.0,
                grid.fingerprint_step,
                dtype=np.float32,
            ),
            "fingerprint",
        )
    if center == "2900":
        return (
            np.arange(
                grid.high_min,
                grid.high_max + grid.high_step / 2.0,
                grid.high_step,
                dtype=np.float32,
            ),
            "high_wavenumber",
        )
    raise ValueError(f"Unsupported center: {center}")


def normalize_single_vector(
    vector: np.ndarray,
    method: str,
    target_grid: np.ndarray,
    peak_reference_cm1: float,
    peak_window_cm1: float,
) -> np.ndarray:
    return _normalize_from_grids(
        vector=vector,
        method=method,
        grids=(target_grid,),
        peak_reference_cm1=peak_reference_cm1,
        peak_window_cm1=peak_window_cm1,
        peak_grid_index=0,
    )


def _feature_value(feature_map: dict[float, np.ndarray], center: float, index: int) -> float:
    values = feature_map.get(center)
    if values is None or index >= values.shape[0]:
        return 0.0
    return float(values[index])


def _safe_ratio(numerator: float, denominator: float, eps: float = 1e-6) -> float:
    if not np.isfinite(denominator) or abs(denominator) <= eps:
        scale = eps if denominator >= 0 else -eps
    else:
        scale = denominator
    return float(numerator / scale)


def _linear_crossing(x0: float, y0: float, x1: float, y1: float, y_target: float) -> float:
    if abs(y1 - y0) <= 1e-12:
        return x0
    weight = (y_target - y0) / (y1 - y0)
    return x0 + weight * (x1 - x0)


def _fwhm(grid: np.ndarray, values: np.ndarray, peak_idx: int) -> float:
    peak_height = float(values[peak_idx])
    if not np.isfinite(peak_height) or peak_height <= 0.0:
        return 0.0
    half_height = peak_height / 2.0

    left_idx = peak_idx
    while left_idx > 0 and values[left_idx] > half_height:
        left_idx -= 1
    right_idx = peak_idx
    while right_idx < values.shape[0] - 1 and values[right_idx] > half_height:
        right_idx += 1

    if left_idx == peak_idx or right_idx == peak_idx:
        return 0.0
    left_x = _linear_crossing(
        x0=float(grid[left_idx]),
        y0=float(values[left_idx]),
        x1=float(grid[left_idx + 1]),
        y1=float(values[left_idx + 1]),
        y_target=half_height,
    )
    right_x = _linear_crossing(
        x0=float(grid[right_idx - 1]),
        y0=float(values[right_idx - 1]),
        x1=float(grid[right_idx]),
        y1=float(values[right_idx]),
        y_target=half_height,
    )
    return max(0.0, float(right_x - left_x))


def _window_features(
    values: np.ndarray,
    grid: np.ndarray,
    center: float,
    window_cm1: float,
    include_fwhm: bool,
) -> np.ndarray:
    mask = (grid >= center - window_cm1) & (grid <= center + window_cm1)
    feature_count = 5 if include_fwhm else 4
    if not np.any(mask):
        return np.zeros(feature_count, dtype=np.float32)

    window_grid = grid[mask]
    window_values = values[mask]
    max_idx = int(np.argmax(window_values))
    features = [
        float(window_values[max_idx]),
        float(window_values.mean()),
        float(np.trapezoid(window_values, window_grid)),
        float(window_grid[max_idx]),
    ]
    if include_fwhm:
        features.append(_fwhm(window_grid, window_values, max_idx))
    return np.array(features, dtype=np.float32)


class RamanFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        grid: GridConfig,
        preprocessing: PreprocessingConfig,
    ) -> None:
        self.grid = grid
        self.preprocessing = preprocessing

    def fit(self, X: list[PairedSample], y: np.ndarray | None = None) -> "RamanFeatureExtractor":
        self.fingerprint_grid_, self.high_grid_ = build_fixed_grids(self.grid)
        self.feature_axis_ = FeatureAxis(
            wavenumbers=np.concatenate([self.fingerprint_grid_, self.high_grid_]),
            regions=np.concatenate(
                [
                    np.repeat("fingerprint", self.fingerprint_grid_.shape[0]),
                    np.repeat("high_wavenumber", self.high_grid_.shape[0]),
                ]
            ),
        )
        return self

    def transform(self, X: list[PairedSample]) -> np.ndarray:
        rows = [self._transform_sample(sample) for sample in X]
        return np.vstack(rows).astype(np.float32)

    def get_feature_axis(self) -> FeatureAxis:
        return self.feature_axis_

    def _transform_sample(self, sample: PairedSample) -> np.ndarray:
        fingerprint = prepare_region(
            wave=sample.center1500.wave,
            intensity=sample.center1500.intensity,
            target_grid=self.fingerprint_grid_,
            preprocessing=self.preprocessing,
        )
        high = prepare_region(
            wave=sample.center2900.wave,
            intensity=sample.center2900.intensity,
            target_grid=self.high_grid_,
            preprocessing=self.preprocessing,
        )
        combined = np.concatenate([fingerprint, high]).astype(np.float32)
        return normalize_vector(
            vector=combined,
            method=self.preprocessing.normalization,
            fingerprint_grid=self.fingerprint_grid_,
            high_grid=self.high_grid_,
            peak_reference_cm1=self.preprocessing.peak_reference_cm1,
            peak_window_cm1=self.preprocessing.peak_window_cm1,
        )


class ExperimentalRamanFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        grid: GridConfig,
        preprocessing: PreprocessingConfig,
        derivative_mode: str = "none",
        normalization_override: str | None = None,
        baseline_method_override: str | None = None,
    ) -> None:
        self.grid = grid
        self.preprocessing = preprocessing
        self.derivative_mode = derivative_mode
        self.normalization_override = normalization_override
        self.baseline_method_override = baseline_method_override

    def fit(self, X: list[PairedSample], y: np.ndarray | None = None) -> "ExperimentalRamanFeatureExtractor":
        self.fingerprint_grid_, self.high_grid_ = build_fixed_grids(self.grid)
        return self

    def transform(self, X: list[PairedSample]) -> np.ndarray:
        rows = [self._transform_sample(sample) for sample in X]
        return np.vstack(rows).astype(np.float32)

    def _transform_sample(self, sample: PairedSample) -> np.ndarray:
        fingerprint = prepare_region(
            wave=sample.center1500.wave,
            intensity=sample.center1500.intensity,
            target_grid=self.fingerprint_grid_,
            preprocessing=self.preprocessing,
            derivative_mode=self.derivative_mode,
            baseline_method_override=self.baseline_method_override,
        )
        high = prepare_region(
            wave=sample.center2900.wave,
            intensity=sample.center2900.intensity,
            target_grid=self.high_grid_,
            preprocessing=self.preprocessing,
            derivative_mode=self.derivative_mode,
            baseline_method_override=self.baseline_method_override,
        )
        combined = np.concatenate([fingerprint, high]).astype(np.float32)
        normalization = self.normalization_override or self.preprocessing.normalization
        if self.derivative_mode != "none" and normalization in {"area", "peak"}:
            normalization = "l2"
        return normalize_vector(
            vector=combined,
            method=normalization,
            fingerprint_grid=self.fingerprint_grid_,
            high_grid=self.high_grid_,
            peak_reference_cm1=self.preprocessing.peak_reference_cm1,
            peak_window_cm1=self.preprocessing.peak_window_cm1,
        )


class PeakFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        grid: GridConfig,
        preprocessing: PreprocessingConfig,
        normalization_override: str = "snv",
        baseline_method_override: str | None = None,
        window_cm1: float = 10.0,
        fingerprint_peaks: tuple[float, ...] = (1070.0, 1128.0, 1295.0, 1440.0, 1450.0, 1650.0),
        high_peaks: tuple[float, ...] = (2850.0, 2930.0),
        include_fwhm: bool = False,
    ) -> None:
        self.grid = grid
        self.preprocessing = preprocessing
        self.normalization_override = normalization_override
        self.baseline_method_override = baseline_method_override
        self.window_cm1 = window_cm1
        self.fingerprint_peaks = fingerprint_peaks
        self.high_peaks = high_peaks
        self.include_fwhm = include_fwhm

    def fit(self, X: list[PairedSample], y: np.ndarray | None = None) -> "PeakFeatureExtractor":
        self.fingerprint_grid_, self.high_grid_ = build_fixed_grids(self.grid)
        self.fingerprint_peaks_ = np.array(self.fingerprint_peaks, dtype=np.float32)
        self.high_peaks_ = np.array(self.high_peaks, dtype=np.float32)
        return self

    def transform(self, X: list[PairedSample]) -> np.ndarray:
        rows = [self._transform_sample(sample) for sample in X]
        return np.vstack(rows).astype(np.float32)

    def _transform_sample(self, sample: PairedSample) -> np.ndarray:
        fingerprint = prepare_region(
            wave=sample.center1500.wave,
            intensity=sample.center1500.intensity,
            target_grid=self.fingerprint_grid_,
            preprocessing=self.preprocessing,
            baseline_method_override=self.baseline_method_override,
        )
        high = prepare_region(
            wave=sample.center2900.wave,
            intensity=sample.center2900.intensity,
            target_grid=self.high_grid_,
            preprocessing=self.preprocessing,
            baseline_method_override=self.baseline_method_override,
        )
        combined = np.concatenate([fingerprint, high]).astype(np.float32)
        normalized = normalize_vector(
            vector=combined,
            method=self.normalization_override,
            fingerprint_grid=self.fingerprint_grid_,
            high_grid=self.high_grid_,
            peak_reference_cm1=self.preprocessing.peak_reference_cm1,
            peak_window_cm1=self.preprocessing.peak_window_cm1,
        )
        fingerprint_norm = normalized[: self.fingerprint_grid_.shape[0]]
        high_norm = normalized[self.fingerprint_grid_.shape[0] :]

        fingerprint_windows = {
            float(center): _window_features(
                fingerprint_norm,
                self.fingerprint_grid_,
                float(center),
                self.window_cm1,
                self.include_fwhm,
            )
            for center in self.fingerprint_peaks_
        }
        high_windows = {
            float(center): _window_features(
                high_norm,
                self.high_grid_,
                float(center),
                self.window_cm1,
                self.include_fwhm,
            )
            for center in self.high_peaks_
        }

        peak_rows = [fingerprint_windows[float(center)] for center in self.fingerprint_peaks_]
        peak_rows.extend(high_windows[float(center)] for center in self.high_peaks_)
        feature_vector = np.concatenate(peak_rows).astype(np.float32)

        derived = np.array(
            [
                self._safe_ratio(self._feature_value(high_windows, 2930.0, 0), self._feature_value(high_windows, 2850.0, 0)),
                self._safe_ratio(self._feature_value(fingerprint_windows, 1650.0, 0), self._feature_value(high_windows, 2930.0, 0)),
                self._safe_ratio(self._feature_value(fingerprint_windows, 1295.0, 0), self._feature_value(fingerprint_windows, 1440.0, 0)),
                self._safe_ratio(self._feature_value(high_windows, 2930.0, 2), self._feature_value(high_windows, 2850.0, 2)),
                self._safe_ratio(self._feature_value(fingerprint_windows, 1650.0, 2), self._feature_value(high_windows, 2930.0, 2)),
                self._safe_ratio(self._feature_value(fingerprint_windows, 1295.0, 2), self._feature_value(fingerprint_windows, 1440.0, 2)),
            ],
            dtype=np.float32,
        )
        return np.concatenate([feature_vector, derived]).astype(np.float32)

    @staticmethod
    def _feature_value(feature_map: dict[float, np.ndarray], center: float, index: int) -> float:
        return _feature_value(feature_map, center, index)

    @staticmethod
    def _safe_ratio(numerator: float, denominator: float, eps: float = 1e-6) -> float:
        return _safe_ratio(numerator, denominator, eps)


class CenterRamanFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        grid: GridConfig,
        preprocessing: PreprocessingConfig,
        center: str,
    ) -> None:
        self.grid = grid
        self.preprocessing = preprocessing
        self.center = center

    def fit(self, X: list[CenterSample], y: np.ndarray | None = None) -> "CenterRamanFeatureExtractor":
        self.target_grid_, self.region_name_ = center_grid(self.center, self.grid)
        self.feature_axis_ = FeatureAxis(
            wavenumbers=self.target_grid_.copy(),
            regions=np.repeat(self.region_name_, self.target_grid_.shape[0]),
        )
        return self

    def transform(self, X: list[CenterSample]) -> np.ndarray:
        rows = [self._transform_sample(sample) for sample in X]
        return np.vstack(rows).astype(np.float32)

    def get_feature_axis(self) -> FeatureAxis:
        return self.feature_axis_

    def _transform_sample(self, sample: CenterSample) -> np.ndarray:
        if sample.center != self.center:
            raise ValueError(f"Expected center {self.center}, got {sample.center} for {sample.sample_id}")
        transformed = prepare_region(
            wave=sample.spectrum.wave,
            intensity=sample.spectrum.intensity,
            target_grid=self.target_grid_,
            preprocessing=self.preprocessing,
        )
        return normalize_single_vector(
            vector=transformed,
            method=self.preprocessing.normalization,
            target_grid=self.target_grid_,
            peak_reference_cm1=self.preprocessing.peak_reference_cm1,
            peak_window_cm1=self.preprocessing.peak_window_cm1,
        )


class CenterMetadataFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, base_extractor: CenterRamanFeatureExtractor) -> None:
        self.base_extractor = base_extractor

    def fit(self, X: list[CenterSample], y: np.ndarray | None = None) -> "CenterMetadataFeatureExtractor":
        self.base_extractor_ = self.base_extractor.fit(X, y)
        self.brain_regions_ = np.array(sorted({sample.brain_region for sample in X}), dtype=object)
        self.spectral_feature_count_ = self.base_extractor_.get_feature_axis().wavenumbers.shape[0]
        axis = self.base_extractor_.get_feature_axis()
        self.feature_axis_ = FeatureAxis(
            wavenumbers=np.concatenate(
                [
                    axis.wavenumbers,
                    np.full(self.brain_regions_.shape[0], np.nan, dtype=np.float32),
                ]
            ),
            regions=np.concatenate(
                [
                    axis.regions,
                    np.repeat("metadata", self.brain_regions_.shape[0]),
                ]
            ),
        )
        return self

    def transform(self, X: list[CenterSample]) -> np.ndarray:
        spectral = self.base_extractor_.transform(X)
        metadata = np.zeros((len(X), self.brain_regions_.shape[0]), dtype=np.float32)
        region_to_index = {region: idx for idx, region in enumerate(self.brain_regions_)}
        for row_idx, sample in enumerate(X):
            column_idx = region_to_index.get(sample.brain_region)
            if column_idx is None:
                raise ValueError(
                    f"Encountered unseen brain_region '{sample.brain_region}' for sample {sample.sample_id}. "
                    f"Known brain regions: {self.brain_regions_.tolist()}"
                )
            metadata[row_idx, column_idx] = 1.0
        return np.hstack([spectral, metadata]).astype(np.float32)

    def get_feature_axis(self) -> FeatureAxis:
        return self.feature_axis_


class CenterPeakFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        grid: GridConfig,
        preprocessing: PreprocessingConfig,
        center: str,
        normalization_override: str = "snv",
        baseline_method_override: str | None = None,
        window_cm1: float = 10.0,
        peaks: tuple[float, ...] = (),
        include_fwhm: bool = False,
        ratio_pairs: tuple[tuple[float, float, str], ...] = (),
    ) -> None:
        self.grid = grid
        self.preprocessing = preprocessing
        self.center = center
        self.normalization_override = normalization_override
        self.baseline_method_override = baseline_method_override
        self.window_cm1 = window_cm1
        self.peaks = peaks
        self.include_fwhm = include_fwhm
        self.ratio_pairs = ratio_pairs

    def fit(self, X: list[CenterSample], y: np.ndarray | None = None) -> "CenterPeakFeatureExtractor":
        self.target_grid_, self.region_name_ = center_grid(self.center, self.grid)
        self.peaks_ = np.array(self.peaks, dtype=np.float32)
        self.window_feature_count_ = 5 if self.include_fwhm else 4
        return self

    def transform(self, X: list[CenterSample]) -> np.ndarray:
        rows = [self._transform_sample(sample) for sample in X]
        return np.vstack(rows).astype(np.float32)

    def _transform_sample(self, sample: CenterSample) -> np.ndarray:
        if sample.center != self.center:
            raise ValueError(f"Expected center {self.center}, got {sample.center} for {sample.sample_id}")
        transformed = prepare_region(
            wave=sample.spectrum.wave,
            intensity=sample.spectrum.intensity,
            target_grid=self.target_grid_,
            preprocessing=self.preprocessing,
            baseline_method_override=self.baseline_method_override,
        )
        normalized = normalize_single_vector(
            vector=transformed,
            method=self.normalization_override,
            target_grid=self.target_grid_,
            peak_reference_cm1=self.preprocessing.peak_reference_cm1,
            peak_window_cm1=self.preprocessing.peak_window_cm1,
        )
        peak_windows = {
            float(center): _window_features(
                normalized,
                self.target_grid_,
                float(center),
                self.window_cm1,
                self.include_fwhm,
            )
            for center in self.peaks_
        }
        feature_vector = np.concatenate(
            [peak_windows[float(center)] for center in self.peaks_]
        ).astype(np.float32)
        ratios = np.array(
            [
                self._safe_ratio(
                    self._feature_value(peak_windows, numerator, 0),
                    self._feature_value(peak_windows, denominator, 0),
                )
                for numerator, denominator, _ in self.ratio_pairs
            ],
            dtype=np.float32,
        )
        return np.concatenate([feature_vector, ratios]).astype(np.float32)

    @staticmethod
    def _feature_value(feature_map: dict[float, np.ndarray], center: float, index: int) -> float:
        return _feature_value(feature_map, center, index)

    @staticmethod
    def _safe_ratio(numerator: float, denominator: float, eps: float = 1e-6) -> float:
        return _safe_ratio(numerator, denominator, eps)


class CenterMetadataPeakFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, base_extractor: CenterPeakFeatureExtractor) -> None:
        self.base_extractor = base_extractor

    def fit(self, X: list[CenterSample], y: np.ndarray | None = None) -> "CenterMetadataPeakFeatureExtractor":
        self.base_extractor_ = self.base_extractor.fit(X, y)
        self.brain_regions_ = np.array(sorted({sample.brain_region for sample in X}), dtype=object)
        self.spectral_feature_count_ = (
            self.base_extractor_.transform(X[:1]).shape[1] if len(X) > 0 else 0
        )
        return self

    def transform(self, X: list[CenterSample]) -> np.ndarray:
        spectral = self.base_extractor_.transform(X)
        metadata = np.zeros((len(X), self.brain_regions_.shape[0]), dtype=np.float32)
        region_to_index = {region: idx for idx, region in enumerate(self.brain_regions_)}
        for row_idx, sample in enumerate(X):
            column_idx = region_to_index.get(sample.brain_region)
            if column_idx is None:
                raise ValueError(
                    f"Encountered unseen brain_region '{sample.brain_region}' for sample {sample.sample_id}. "
                    f"Known brain regions: {self.brain_regions_.tolist()}"
                )
            metadata[row_idx, column_idx] = 1.0
        return np.hstack([spectral, metadata]).astype(np.float32)
