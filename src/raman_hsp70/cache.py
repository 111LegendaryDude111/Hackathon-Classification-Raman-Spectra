from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .config import ProjectConfig
from .data import build_dataset

_VALID_LABELS = {"control", "endo", "exo"}


def dataset_cache_path(config: ProjectConfig, project_root: str | Path) -> Path:
    return Path(project_root) / config.artifact_dir / "data" / "dataset_cache.joblib"


def is_valid_dataset_cache(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    samples = payload.get("samples")
    manifest = payload.get("manifest")
    if not samples or manifest is None or not isinstance(manifest, pd.DataFrame):
        return False
    if not hasattr(samples[0], "brain_region") or "brain_region" not in manifest.columns:
        return False
    if "label" not in manifest.columns:
        return False
    return set(manifest["label"].unique()).issubset(_VALID_LABELS)


def load_or_build_dataset_cache(config: ProjectConfig, project_root: str | Path):
    cache_path = dataset_cache_path(config, project_root)
    if cache_path.exists():
        cached = joblib.load(cache_path)
        if is_valid_dataset_cache(cached):
            return cached["samples"], cached["manifest"], cached["qc_summary"]
    samples, manifest, qc_summary = build_dataset(
        Path(project_root) / config.data_dir,
        aggregation=config.preprocessing.aggregation,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"samples": samples, "manifest": manifest, "qc_summary": qc_summary},
        cache_path,
    )
    return samples, manifest, qc_summary
