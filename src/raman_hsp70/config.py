from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GridConfig:
    fingerprint_min: float
    fingerprint_max: float
    fingerprint_step: float
    high_min: float
    high_max: float
    high_step: float


@dataclass(frozen=True)
class PreprocessingConfig:
    aggregation: str
    baseline_method: str
    baseline_lambda: float
    baseline_p: float
    baseline_iterations: int
    savgol_window: int
    savgol_polyorder: int
    despike_window: int
    despike_zscore_threshold: float
    normalization: str
    peak_reference_cm1: float
    peak_window_cm1: float


@dataclass(frozen=True)
class CVConfig:
    outer_splits: int
    inner_splits: int
    primary_metric: str


@dataclass(frozen=True)
class CNNConfig:
    @dataclass(frozen=True)
    class AugmentationConfig:
        enabled: bool
        shift_max_bins: int
        noise_std: float
        baseline_max_scale: float
        baseline_order: int
        same_class_mixup_prob: float
        same_class_mixup_alpha: float

    enabled: bool
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    patience: int
    dropout: float
    channels: list[int]
    kernel_sizes: list[int]
    augmentation: AugmentationConfig


@dataclass(frozen=True)
class ProjectConfig:
    seed: int
    data_dir: str
    artifact_dir: str
    brain_regions: list[str] | None
    active_centers: list[str] | None
    grid: GridConfig
    preprocessing: PreprocessingConfig
    cv: CVConfig
    cnn: CNNConfig
    logreg_grid: dict[str, list[Any]]
    rf_grid: dict[str, list[Any]]
    svm_grid: list[dict[str, list[Any]]]
    plsda_grid: dict[str, list[Any]]


def _coerce_path(path: str | Path) -> Path:
    return path if isinstance(path, Path) else Path(path)


def load_config(path: str | Path) -> ProjectConfig:
    config_path = _coerce_path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return ProjectConfig(
        seed=raw["seed"],
        data_dir=raw["data_dir"],
        artifact_dir=raw["artifact_dir"],
        brain_regions=raw.get("brain_regions"),
        active_centers=raw.get("active_centers"),
        grid=GridConfig(**raw["grid"]),
        preprocessing=PreprocessingConfig(**raw["preprocessing"]),
        cv=CVConfig(**raw["cv"]),
        cnn=CNNConfig(
            augmentation=CNNConfig.AugmentationConfig(**raw["cnn"]["augmentation"]),
            **{key: value for key, value in raw["cnn"].items() if key != "augmentation"},
        ),
        logreg_grid=raw["logreg_grid"],
        rf_grid=raw["rf_grid"],
        svm_grid=raw["svm_grid"],
        plsda_grid=raw["plsda_grid"],
    )
