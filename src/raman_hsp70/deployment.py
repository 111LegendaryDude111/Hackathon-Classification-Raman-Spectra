from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import balanced_accuracy_score, f1_score

from .config import ProjectConfig
from .data import CenterSample, MapSpectrum


def _expected_center_from_name(path: Path) -> str:
    if "center1500" in path.name:
        return "1500"
    if "center2900" in path.name:
        return "2900"
    return "unknown"


def detect_center_from_wave(wave: np.ndarray) -> str:
    return "2900" if float(np.nanmax(wave)) > 2500.0 else "1500"


def _load_text_matrix(path: Path) -> np.ndarray:
    raw = np.genfromtxt(path, comments="#", dtype=np.float32, invalid_raise=False)
    if raw.size == 0:
        raise ValueError(f"Spectrum file {path} is empty or unreadable.")
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2D numeric table in {path}, got shape={raw.shape}.")
    if raw.shape[1] == 0:
        raise ValueError(f"Spectrum file {path} does not contain numeric columns.")
    finite_mask = np.all(np.isfinite(raw), axis=1)
    raw = raw[finite_mask]
    if raw.size == 0:
        raise ValueError(f"Spectrum file {path} does not contain finite numeric rows.")
    return raw.astype(np.float32, copy=False)


def _aggregate_map_rows(raw: np.ndarray, aggregation: str) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    if raw.shape[1] < 4:
        raise ValueError(f"Expected at least 4 columns for Raman map input, got {raw.shape[1]}.")
    matrix = raw[:, :4]
    coord_changes = np.flatnonzero(np.any(np.diff(matrix[:, :2], axis=0) != 0.0, axis=1))
    n_waves = int(coord_changes[0] + 1) if coord_changes.size else int(matrix.shape[0])
    if n_waves <= 0 or matrix.shape[0] % n_waves != 0:
        raise ValueError("Unable to reshape Raman map rows into individual spectra.")
    pixel_count = int(matrix.shape[0] // n_waves)
    wave = matrix[:n_waves, 2].astype(np.float32, copy=True)
    intensity_matrix = matrix[:, 3].reshape(pixel_count, n_waves)
    if aggregation == "median":
        intensity = np.median(intensity_matrix, axis=0).astype(np.float32)
    elif aggregation == "mean":
        intensity = intensity_matrix.mean(axis=0).astype(np.float32)
    else:
        raise ValueError(f"Unsupported aggregation strategy: {aggregation}")
    coords = matrix[::n_waves, :2]
    return (
        wave,
        intensity,
        pixel_count,
        int(np.unique(coords[:, 0]).size),
        int(np.unique(coords[:, 1]).size),
    )


def _aggregate_two_column_rows(raw: np.ndarray, aggregation: str) -> tuple[np.ndarray, np.ndarray, int]:
    wave = raw[:, 0].astype(np.float32, copy=True)
    intensity = raw[:, 1].astype(np.float32, copy=True)
    diffs = np.diff(wave)
    if np.all(diffs > 0) or np.all(diffs < 0):
        return wave, intensity, 1
    restart_candidates = np.flatnonzero(np.isclose(wave[1:], wave[0], atol=1e-4, rtol=0.0)) + 1
    if restart_candidates.size == 0:
        raise ValueError(
            "Single-spectrum text input must contain a strictly monotonic Raman axis, "
            "or repeated full spectra stacked one after another."
        )
    n_waves = int(restart_candidates[0])
    if n_waves <= 0 or wave.shape[0] % n_waves != 0:
        raise ValueError("Unable to infer repeated spectrum blocks from two-column input.")
    pixel_count = int(wave.shape[0] // n_waves)
    wave_blocks = wave.reshape(pixel_count, n_waves)
    if not np.allclose(wave_blocks, wave_blocks[0], atol=1e-4, rtol=0.0):
        raise ValueError("Two-column input contains non-monotonic or inconsistent Raman axes across blocks.")
    intensity_blocks = intensity.reshape(pixel_count, n_waves)
    if aggregation == "median":
        collapsed = np.median(intensity_blocks, axis=0).astype(np.float32)
    elif aggregation == "mean":
        collapsed = intensity_blocks.mean(axis=0).astype(np.float32)
    else:
        raise ValueError(f"Unsupported aggregation strategy: {aggregation}")
    return wave_blocks[0].astype(np.float32, copy=True), collapsed, pixel_count


def parse_single_spectrum_txt(
    path: str | Path,
    aggregation: str = "median",
) -> CenterSample:
    path_obj = Path(path)
    raw = _load_text_matrix(path_obj)
    if raw.shape[1] == 2:
        wave, intensity, pixel_count = _aggregate_two_column_rows(raw, aggregation=aggregation)
        x_count = 1
        y_count = 1
    elif raw.shape[1] >= 4:
        wave, intensity, pixel_count, x_count, y_count = _aggregate_map_rows(raw, aggregation=aggregation)
    else:
        raise ValueError(
            f"Unsupported spectrum format in {path_obj}: expected either 2 columns "
            "(wave, intensity) or at least 4 columns (X, Y, wave, intensity), got {raw.shape[1]}."
        )
    detected_center = detect_center_from_wave(wave)
    expected_center = _expected_center_from_name(path_obj)
    if expected_center != "unknown" and expected_center != detected_center:
        raise ValueError(
            f"Filename suggests center{expected_center}, but Raman range looks like center{detected_center} "
            f"for {path_obj}."
        )
    spectrum = MapSpectrum(
        path=str(path_obj),
        expected_center=expected_center,
        detected_center=detected_center,
        wave=wave,
        intensity=intensity,
        pixel_count=pixel_count,
        n_waves=int(wave.shape[0]),
        x_count=x_count,
        y_count=y_count,
    )
    sample_id = path_obj.stem
    return CenterSample(
        sample_id=sample_id,
        pair_sample_id=sample_id,
        label="unknown",
        group_id="inference",
        record_id=sample_id,
        anatomy="unknown",
        brain_region="unknown",
        center=detected_center,
        spectrum=spectrum,
    )


class SingleSpectrumClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, estimators_by_center: dict[str, BaseEstimator]) -> None:
        self.estimators_by_center = estimators_by_center
        class_names = sorted(
            {
                class_name
                for estimator in estimators_by_center.values()
                for class_name in estimator.classes_
            }
        )
        self.classes_ = np.array(class_names, dtype=object)
        self.supported_centers = tuple(sorted(estimators_by_center))

    def fit(self, X, y=None):  # pragma: no cover - wrapper is created from fitted estimators.
        return self

    def _route(self, X: list[CenterSample]) -> tuple[np.ndarray, np.ndarray]:
        samples = list(X)
        unsupported = sorted({sample.center for sample in samples if sample.center not in self.estimators_by_center})
        if unsupported:
            raise ValueError(
                f"Received unsupported centers: {unsupported}. "
                f"Supported centers: {list(self.supported_centers)}"
            )
        probabilities = np.zeros((len(samples), self.classes_.shape[0]), dtype=np.float32)
        predictions = np.empty(len(samples), dtype=object)
        class_to_index = {class_name: idx for idx, class_name in enumerate(self.classes_)}
        for center, estimator in self.estimators_by_center.items():
            subset_indices = [idx for idx, sample in enumerate(samples) if sample.center == center]
            if not subset_indices:
                continue
            subset = [samples[idx] for idx in subset_indices]
            center_probs = estimator.predict_proba(subset)
            center_preds = estimator.predict(subset)
            aligned = np.zeros((len(subset), self.classes_.shape[0]), dtype=np.float32)
            for source_idx, class_name in enumerate(estimator.classes_):
                aligned[:, class_to_index[class_name]] = center_probs[:, source_idx]
            for row_idx, sample_idx in enumerate(subset_indices):
                probabilities[sample_idx] = aligned[row_idx]
                predictions[sample_idx] = center_preds[row_idx]
        return probabilities, predictions

    def predict_proba(self, X: list[CenterSample]) -> np.ndarray:
        probabilities, _ = self._route(X)
        return probabilities

    def predict(self, X: list[CenterSample]) -> np.ndarray:
        _, predictions = self._route(X)
        return predictions


def combine_deployment_predictions(best_results_by_center: dict[str, dict]) -> pd.DataFrame:
    frames = []
    for center, result in sorted(best_results_by_center.items()):
        frame = result["oof_predictions"].copy()
        frame["center"] = str(center)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["fold", "center", "sample_id"]).reset_index(drop=True)


def summarize_deployment_predictions(predictions: pd.DataFrame, primary_metric: str) -> dict:
    if predictions.empty:
        return {
            "primary_metric": primary_metric,
            "mean_balanced_accuracy": np.nan,
            "std_balanced_accuracy": np.nan,
            "mean_macro_f1": np.nan,
            "std_macro_f1": np.nan,
            "oof_balanced_accuracy": np.nan,
            "oof_macro_f1": np.nan,
            "class_names": [],
        }
    fold_metrics = pd.DataFrame(
        [
            {
                "fold": fold_idx,
                "balanced_accuracy": float(balanced_accuracy_score(frame["label"], frame["prediction"])),
                "macro_f1": float(f1_score(frame["label"], frame["prediction"], average="macro")),
            }
            for fold_idx, frame in predictions.groupby("fold", sort=True)
        ]
    )
    return {
        "primary_metric": primary_metric,
        "mean_balanced_accuracy": float(fold_metrics["balanced_accuracy"].mean()),
        "std_balanced_accuracy": float(fold_metrics["balanced_accuracy"].std(ddof=0)),
        "mean_macro_f1": float(fold_metrics["macro_f1"].mean()),
        "std_macro_f1": float(fold_metrics["macro_f1"].std(ddof=0)),
        "oof_balanced_accuracy": float(balanced_accuracy_score(predictions["label"], predictions["prediction"])),
        "oof_macro_f1": float(f1_score(predictions["label"], predictions["prediction"], average="macro")),
        "class_names": sorted(predictions["label"].unique().tolist()),
    }


def summarize_deployment_by_center(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for center, frame in predictions.groupby("center", sort=True):
        rows.append(
            {
                "center": center,
                "n_samples": int(frame.shape[0]),
                "n_groups": int(frame["group_id"].nunique()),
                "balanced_accuracy": float(balanced_accuracy_score(frame["label"], frame["prediction"])),
                "macro_f1": float(f1_score(frame["label"], frame["prediction"], average="macro")),
            }
        )
    return pd.DataFrame(rows).sort_values("center").reset_index(drop=True)


def build_deployment_model_summary(
    center_results: dict[str, dict[str, dict]],
    best_model_names_by_center: dict[str, str],
) -> pd.DataFrame:
    rows: list[dict] = []
    for center, model_results in sorted(center_results.items()):
        for model_name, result in sorted(model_results.items()):
            summary = result["summary"]
            rows.append(
                {
                    "center": center,
                    "model": model_name,
                    "is_best_for_center": model_name == best_model_names_by_center[center],
                    "mean_balanced_accuracy": summary["mean_balanced_accuracy"],
                    "std_balanced_accuracy": summary["std_balanced_accuracy"],
                    "mean_macro_f1": summary["mean_macro_f1"],
                    "std_macro_f1": summary["std_macro_f1"],
                    "oof_balanced_accuracy": summary["oof_balanced_accuracy"],
                    "oof_macro_f1": summary["oof_macro_f1"],
                    "final_best_score": result["final_best_score"],
                    "final_best_params": json.dumps(result["final_best_params"], ensure_ascii=False, sort_keys=True),
                }
            )
    return pd.DataFrame(rows).sort_values(["center", "is_best_for_center", "mean_balanced_accuracy"], ascending=[True, False, False]).reset_index(drop=True)


def save_deployment_outputs(
    center_results: dict[str, dict[str, dict]],
    best_results_by_center: dict[str, dict],
    best_model_names_by_center: dict[str, str],
    bundle_summary: dict,
    artifact_paths: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_summary = build_deployment_model_summary(center_results, best_model_names_by_center)
    predictions = combine_deployment_predictions(best_results_by_center)
    center_summary = summarize_deployment_by_center(predictions)
    best_models = pd.DataFrame(
        [
            {
                "center": center,
                "best_model_name": best_model_names_by_center[center],
                "final_best_params": json.dumps(
                    center_results[center][best_model_names_by_center[center]]["final_best_params"],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
            for center in sorted(best_model_names_by_center)
        ]
    )
    model_summary.to_csv(artifact_paths["metrics"] / "deployment_model_summary.csv", index=False)
    center_summary.to_csv(artifact_paths["metrics"] / "deployment_center_summary.csv", index=False)
    best_models.to_csv(artifact_paths["metrics"] / "deployment_best_models_by_center.csv", index=False)
    predictions.to_csv(artifact_paths["predictions"] / "deployment_oof_predictions.csv", index=False)
    with (artifact_paths["reports"] / "deployment_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(bundle_summary, handle, indent=2, ensure_ascii=False)
    return model_summary, center_summary, predictions


def write_deployment_summary_report(
    qc_summary: dict,
    best_model_names_by_center: dict[str, str],
    center_summary: pd.DataFrame,
    bundle_summary: dict,
    config: ProjectConfig,
    artifact_paths: dict[str, Path],
) -> None:
    centers = sorted(best_model_names_by_center)
    lines = [
        "# Organizer-compatible deployment summary",
        "",
        "## Interface",
        "",
        "- Input: single Raman spectrum `.txt`.",
        "- Accepted text layout: either `wave intensity` or `X Y wave intensity`.",
        "- Brain-region metadata is not required during inference.",
        f"- Active centers: {', '.join(f'center{center}' for center in centers)}.",
        "",
        "## Dataset",
        "",
        f"- Paired samples available for training: {qc_summary['n_samples']}",
        f"- Biological groups: {qc_summary['n_groups']}",
        f"- Labels: {qc_summary['labels']}",
        "",
        "## Best deployment bundle",
        "",
        *[
            f"- center{center}: {best_model_names_by_center[center]}"
            for center in centers
        ],
        f"- Mean balanced accuracy: {bundle_summary['mean_balanced_accuracy']:.4f} ± {bundle_summary['std_balanced_accuracy']:.4f}",
        f"- Mean macro-F1: {bundle_summary['mean_macro_f1']:.4f} ± {bundle_summary['std_macro_f1']:.4f}",
        f"- OOF balanced accuracy: {bundle_summary['oof_balanced_accuracy']:.4f}",
        f"- OOF macro-F1: {bundle_summary['oof_macro_f1']:.4f}",
        "",
        "## By center",
        "",
    ]
    for _, row in center_summary.iterrows():
        lines.append(
            f"- center{row['center']}: n={int(row['n_samples'])}, groups={int(row['n_groups'])}, "
            f"balanced accuracy={row['balanced_accuracy']:.4f}, macro-F1={row['macro_f1']:.4f}"
        )
    lines.extend(
        [
            "",
            "## Preprocessing",
            "",
            f"- Baseline: {config.preprocessing.baseline_method}",
            f"- Savitzky-Golay window: {config.preprocessing.savgol_window}",
            f"- Normalization: {config.preprocessing.normalization}",
            f"- Despike window: {config.preprocessing.despike_window}",
        ]
    )
    with (artifact_paths["reports"] / "deployment_summary.md").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def build_single_spectrum_output_row(
    sample: CenterSample,
    prediction: str,
    probabilities: np.ndarray,
    class_names: np.ndarray,
) -> dict[str, object]:
    row: dict[str, object] = {
        "path": sample.spectrum.path,
        "sample_id": sample.sample_id,
        "center": sample.center,
        "prediction": prediction,
        "status": "ok",
        "wave_min": float(np.nanmin(sample.spectrum.wave)),
        "wave_max": float(np.nanmax(sample.spectrum.wave)),
        "n_waves": int(sample.spectrum.n_waves),
        "pixel_count": int(sample.spectrum.pixel_count),
    }
    for class_name, score in zip(class_names, probabilities, strict=True):
        row[f"proba_{class_name}"] = float(score)
    return row
