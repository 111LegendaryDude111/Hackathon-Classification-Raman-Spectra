from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MapSpectrum:
    path: str
    expected_center: str
    detected_center: str
    wave: np.ndarray
    intensity: np.ndarray
    pixel_count: int
    n_waves: int
    x_count: int
    y_count: int


@dataclass(frozen=True)
class PairedSample:
    sample_id: str
    label: str
    group_id: str
    record_id: str
    anatomy: str
    brain_region: str
    center1500: MapSpectrum
    center2900: MapSpectrum


@dataclass(frozen=True)
class CenterSample:
    sample_id: str
    pair_sample_id: str
    label: str
    group_id: str
    record_id: str
    anatomy: str
    brain_region: str
    center: str
    spectrum: MapSpectrum


def _expected_center_from_name(path: Path) -> str:
    if "center1500" in path.name:
        return "1500"
    if "center2900" in path.name:
        return "2900"
    return "unknown"


def _detected_center_from_wave(wave: np.ndarray) -> str:
    return "2900" if float(np.nanmax(wave)) > 2500.0 else "1500"


def _record_id_from_path(path: Path) -> str:
    stem = path.stem.replace("_Average", "")
    stem = stem.replace("center1500_", "")
    stem = stem.replace("center2900_", "")
    return stem


def _anatomy_from_record_id(record_id: str, label: str) -> str:
    token = f"_{label}_"
    prefix, separator, _ = record_id.partition(token)
    if not separator or not prefix:
        raise ValueError(f"Unable to parse anatomy from record_id={record_id!r} with label={label!r}")
    return prefix


def _brain_region_from_anatomy(anatomy: str) -> str:
    return re.sub(r"_(left|right)$", "", anatomy)


def _read_map_file(path: Path, aggregation: str) -> MapSpectrum:
    raw = np.loadtxt(path, skiprows=1, usecols=(0, 1, 2, 3), dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 4:
        raise ValueError(f"Unexpected shape for {path}: {raw.shape}")
    coord_changes = np.flatnonzero(np.any(np.diff(raw[:, :2], axis=0) != 0.0, axis=1))
    n_waves = int(coord_changes[0] + 1) if coord_changes.size else int(raw.shape[0])
    if raw.shape[0] % n_waves != 0:
        raise ValueError(f"Unable to reshape {path} into map spectra")
    pixel_count = int(raw.shape[0] // n_waves)
    wave = raw[:n_waves, 2].astype(np.float32, copy=True)
    intensity_matrix = raw[:, 3].reshape(pixel_count, n_waves)
    if aggregation == "median":
        intensity = np.median(intensity_matrix, axis=0).astype(np.float32)
    elif aggregation == "mean":
        intensity = intensity_matrix.mean(axis=0).astype(np.float32)
    else:
        raise ValueError(f"Unsupported aggregation strategy: {aggregation}")
    coords = raw[::n_waves, :2]
    detected_center = _detected_center_from_wave(wave)
    return MapSpectrum(
        path=str(path),
        expected_center=_expected_center_from_name(path),
        detected_center=detected_center,
        wave=wave,
        intensity=intensity,
        pixel_count=pixel_count,
        n_waves=n_waves,
        x_count=int(np.unique(coords[:, 0]).size),
        y_count=int(np.unique(coords[:, 1]).size),
    )


def build_dataset(data_dir: str | Path, aggregation: str = "median") -> tuple[list[PairedSample], pd.DataFrame, dict]:
    root = Path(data_dir)
    buckets: dict[tuple[str, str, str], dict[str, Path]] = {}
    average_files: list[str] = []
    for path in sorted(root.rglob("*.txt")):
        if "Average" in path.name:
            average_files.append(str(path))
            continue
        relative_parts = path.relative_to(root).parts
        if len(relative_parts) < 3:
            raise ValueError(f"Unexpected dataset layout for {path}")
        label = relative_parts[0]
        group_id = relative_parts[1]
        record_id = _record_id_from_path(path)
        buckets.setdefault((label, group_id, record_id), {})[_expected_center_from_name(path)] = path

    manifest_rows: list[dict] = []
    anomalies: dict[str, list[dict]] = {
        "average_files": [{"path": item} for item in average_files],
        "incomplete_pairs": [],
        "center_mismatches": [],
    }
    paired_samples: list[PairedSample] = []

    for (label, group_id, record_id), center_map in sorted(buckets.items()):
        if set(center_map) != {"1500", "2900"}:
            anomalies["incomplete_pairs"].append(
                {
                    "label": label,
                    "group_id": group_id,
                    "record_id": record_id,
                    "available_centers": sorted(center_map),
                }
            )
            continue
        center1500 = _read_map_file(center_map["1500"], aggregation=aggregation)
        center2900 = _read_map_file(center_map["2900"], aggregation=aggregation)
        mismatched = [
            spectrum
            for spectrum in (center1500, center2900)
            if spectrum.expected_center != spectrum.detected_center
        ]
        if mismatched:
            anomalies["center_mismatches"].append(
                {
                    "label": label,
                    "group_id": group_id,
                    "record_id": record_id,
                    "details": [
                        {
                            "path": item.path,
                            "expected_center": item.expected_center,
                            "detected_center": item.detected_center,
                            "wave_min": float(item.wave.min()),
                            "wave_max": float(item.wave.max()),
                        }
                        for item in mismatched
                    ],
                }
            )
            continue
        sample = PairedSample(
            sample_id=f"{group_id}:{record_id}",
            label=label,
            group_id=group_id,
            record_id=record_id,
            anatomy=_anatomy_from_record_id(record_id, label),
            brain_region=_brain_region_from_anatomy(_anatomy_from_record_id(record_id, label)),
            center1500=center1500,
            center2900=center2900,
        )
        paired_samples.append(sample)
        manifest_rows.append(
            {
                "sample_id": sample.sample_id,
                "label": sample.label,
                "group_id": sample.group_id,
                "record_id": sample.record_id,
                "anatomy": sample.anatomy,
                "brain_region": sample.brain_region,
                "center1500_path": sample.center1500.path,
                "center2900_path": sample.center2900.path,
                "pixel_count": sample.center1500.pixel_count,
                "x_count": sample.center1500.x_count,
                "y_count": sample.center1500.y_count,
                "wave1500_min": float(sample.center1500.wave.min()),
                "wave1500_max": float(sample.center1500.wave.max()),
                "wave2900_min": float(sample.center2900.wave.min()),
                "wave2900_max": float(sample.center2900.wave.max()),
            }
        )

    manifest = pd.DataFrame(manifest_rows).sort_values(["label", "group_id", "record_id"]).reset_index(drop=True)
    qc_summary = summarize_dataset(paired_samples, manifest, anomalies)
    return paired_samples, manifest, qc_summary


def summarize_dataset(samples: Iterable[PairedSample], manifest: pd.DataFrame, anomalies: dict) -> dict:
    sample_list = list(samples)
    if not sample_list:
        return {
            "n_samples": 0,
            "n_groups": 0,
            "labels": {},
            "groups_per_label": {},
            "brain_regions": {},
            "brain_regions_per_label": {},
            "anomalies": anomalies,
        }
    labels = manifest["label"].value_counts().sort_index().to_dict()
    groups_per_label = manifest.groupby("label")["group_id"].nunique().sort_index().to_dict()
    brain_regions = manifest["brain_region"].value_counts().sort_index().to_dict()
    brain_regions_per_label = (
        manifest.groupby(["label", "brain_region"])["sample_id"]
        .count()
        .rename("n_samples")
        .reset_index()
        .sort_values(["brain_region", "label"])
        .to_dict(orient="records")
    )
    return {
        "n_samples": len(sample_list),
        "n_groups": int(manifest["group_id"].nunique()),
        "labels": labels,
        "groups_per_label": groups_per_label,
        "brain_regions": brain_regions,
        "brain_regions_per_label": brain_regions_per_label,
        "pixel_count_unique": sorted({sample.center1500.pixel_count for sample in sample_list}),
        "map_shape_unique": sorted(
            {
                f"{sample.center1500.x_count}x{sample.center1500.y_count}"
                for sample in sample_list
            }
        ),
        "wave1500_intersection": [
            float(max(sample.center1500.wave.min() for sample in sample_list)),
            float(min(sample.center1500.wave.max() for sample in sample_list)),
        ],
        "wave2900_intersection": [
            float(max(sample.center2900.wave.min() for sample in sample_list)),
            float(min(sample.center2900.wave.max() for sample in sample_list)),
        ],
        "anomalies": anomalies,
    }


def explode_center_samples(samples: Iterable[PairedSample]) -> list[CenterSample]:
    center_samples: list[CenterSample] = []
    for sample in samples:
        for center, spectrum in (("1500", sample.center1500), ("2900", sample.center2900)):
            center_samples.append(
                CenterSample(
                    sample_id=f"{sample.sample_id}:center{center}",
                    pair_sample_id=sample.sample_id,
                    label=sample.label,
                    group_id=sample.group_id,
                    record_id=sample.record_id,
                    anatomy=sample.anatomy,
                    brain_region=sample.brain_region,
                    center=center,
                    spectrum=spectrum,
                )
            )
    return center_samples
