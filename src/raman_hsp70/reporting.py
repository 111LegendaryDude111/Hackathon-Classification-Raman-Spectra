from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from .config import ProjectConfig
from .data import PairedSample


def prepare_artifact_dirs(artifact_dir: str | Path) -> dict[str, Path]:
    root = Path(artifact_dir)
    paths = {
        "root": root,
        "data": root / "data",
        "figures": root / "figures",
        "metrics": root / "metrics",
        "models": root / "models",
        "predictions": root / "predictions",
        "reports": root / "reports",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def save_qc_outputs(manifest: pd.DataFrame, qc_summary: dict, artifact_paths: dict[str, Path]) -> None:
    manifest.to_csv(artifact_paths["data"] / "manifest.csv", index=False)
    with (artifact_paths["data"] / "qc_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(qc_summary, handle, indent=2, ensure_ascii=False)


def _fixed_grids(config: ProjectConfig) -> tuple[np.ndarray, np.ndarray]:
    fingerprint = np.arange(
        config.grid.fingerprint_min,
        config.grid.fingerprint_max + config.grid.fingerprint_step / 2.0,
        config.grid.fingerprint_step,
    )
    high = np.arange(
        config.grid.high_min,
        config.grid.high_max + config.grid.high_step / 2.0,
        config.grid.high_step,
    )
    return fingerprint, high


def plot_raw_spectra(samples: list[PairedSample], artifact_paths: dict[str, Path], config: ProjectConfig) -> None:
    fingerprint_grid, high_grid = _fixed_grids(config)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
    for label in sorted({sample.label for sample in samples}):
        label_samples = [sample for sample in samples if sample.label == label]
        for sample in label_samples[:5]:
            axes[0].plot(
                fingerprint_grid,
                np.interp(fingerprint_grid, sample.center1500.wave[::-1], sample.center1500.intensity[::-1]),
                alpha=0.18,
            )
            axes[1].plot(
                high_grid,
                np.interp(high_grid, sample.center2900.wave[::-1], sample.center2900.intensity[::-1]),
                alpha=0.18,
            )
        mean_fingerprint = np.mean(
            [
                np.interp(fingerprint_grid, sample.center1500.wave[::-1], sample.center1500.intensity[::-1])
                for sample in label_samples
            ],
            axis=0,
        )
        mean_high = np.mean(
            [
                np.interp(high_grid, sample.center2900.wave[::-1], sample.center2900.intensity[::-1])
                for sample in label_samples
            ],
            axis=0,
        )
        axes[0].plot(fingerprint_grid, mean_fingerprint, linewidth=2.2, label=label)
        axes[1].plot(high_grid, mean_high, linewidth=2.2, label=label)
    axes[0].set_title("Raw / aggregated spectra: center1500")
    axes[1].set_title("Raw / aggregated spectra: center2900")
    for axis in axes:
        axis.set_xlabel("Raman shift, cm$^{-1}$")
        axis.set_ylabel("Intensity, a.u.")
        axis.legend()
        axis.grid(alpha=0.2)
    fig.savefig(artifact_paths["figures"] / "eda_raw_spectra.png", dpi=200)
    plt.close(fig)


def plot_preprocessed_means(
    wavenumbers: np.ndarray,
    class_means: dict[str, np.ndarray],
    ranges_df: pd.DataFrame,
    artifact_paths: dict[str, Path],
    center: str,
) -> None:
    fig, ax = plt.subplots(figsize=(15, 5), constrained_layout=True)
    for label, mean_curve in class_means.items():
        ax.plot(wavenumbers, mean_curve, linewidth=2.0, label=label)
    for _, row in ranges_df.head(10).iterrows():
        ax.axvspan(row["start_cm1"], row["end_cm1"], color="gold", alpha=0.15)
    ax.set_title(f"Preprocessed class means with stable informative ranges: center{center}")
    ax.set_xlabel("Raman shift, cm$^{-1}$")
    ax.set_ylabel("Normalized intensity")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(artifact_paths["figures"] / f"preprocessed_class_means_center{center}.png", dpi=200)
    plt.close(fig)


def plot_confusion_matrices(
    best_results_by_center: dict[str, dict],
    fusion_summary: dict,
    artifact_paths: dict[str, Path],
) -> None:
    panels = [(f"center{center}", result) for center, result in sorted(best_results_by_center.items())]
    panels.append(
        (
            "late_fusion",
            {
                "confusion_matrix": np.array(fusion_summary["confusion_matrix"]),
                "class_names": fusion_summary["class_names"],
            },
        )
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), constrained_layout=True)
    if len(panels) == 1:
        axes = [axes]
    for axis, (panel_name, result) in zip(axes, panels, strict=True):
        display = ConfusionMatrixDisplay(
            confusion_matrix=result["confusion_matrix"],
            display_labels=result["class_names"],
        )
        display.plot(ax=axis, colorbar=False, cmap="Blues")
        axis.set_title(panel_name)
    fig.savefig(artifact_paths["figures"] / "confusion_matrices.png", dpi=200)
    plt.close(fig)


def save_model_outputs(
    center_results: dict[str, dict[str, dict]],
    best_results_by_center: dict[str, dict],
    fusion_predictions: pd.DataFrame,
    fusion_summary: dict,
    brain_region_summary: pd.DataFrame,
    focus_region_summary: pd.DataFrame,
    artifact_paths: dict[str, Path],
) -> None:
    summary_rows = []
    for center, model_results in sorted(center_results.items()):
        for model_name, result in model_results.items():
            result["fold_metrics"].to_csv(
                artifact_paths["metrics"] / f"center{center}_{model_name}_fold_metrics.csv",
                index=False,
            )
            result["oof_predictions"].to_csv(
                artifact_paths["predictions"] / f"center{center}_{model_name}_oof_predictions.csv",
                index=False,
            )
            summary = result["summary"]
            summary_rows.append(
                {
                    "center": center,
                    "model": model_name,
                    "mean_balanced_accuracy": summary["mean_balanced_accuracy"],
                    "std_balanced_accuracy": summary["std_balanced_accuracy"],
                    "mean_macro_f1": summary["mean_macro_f1"],
                    "std_macro_f1": summary["std_macro_f1"],
                    "oof_balanced_accuracy": summary["oof_balanced_accuracy"],
                    "oof_macro_f1": summary["oof_macro_f1"],
                }
            )
    pd.DataFrame(summary_rows).sort_values(
        ["center", "mean_balanced_accuracy"],
        ascending=[True, False],
    ).to_csv(artifact_paths["metrics"] / "model_summary.csv", index=False)

    fusion_predictions.to_csv(
        artifact_paths["predictions"] / "best_classical_model_oof_predictions.csv",
        index=False,
    )
    brain_region_summary.to_csv(
        artifact_paths["metrics"] / "brain_region_summary.csv",
        index=False,
    )
    focus_region_summary.to_csv(
        artifact_paths["metrics"] / "focus_region_summary.csv",
        index=False,
    )
    with (artifact_paths["reports"] / "fusion_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(fusion_summary, handle, indent=2, ensure_ascii=False)
    best_rows = [
        {
            "center": center,
            "best_model_name": result["name"],
            "mean_balanced_accuracy": result["summary"]["mean_balanced_accuracy"],
            "oof_balanced_accuracy": result["summary"]["oof_balanced_accuracy"],
        }
        for center, result in sorted(best_results_by_center.items())
    ]
    pd.DataFrame(best_rows).to_csv(artifact_paths["metrics"] / "best_models_by_center.csv", index=False)


def write_summary_report(
    qc_summary: dict,
    center_results: dict[str, dict[str, dict]],
    best_model_names_by_center: dict[str, str],
    fusion_summary: dict,
    brain_region_summary: pd.DataFrame,
    focus_region_summary: pd.DataFrame,
    ranges_by_center: dict[str, pd.DataFrame],
    permutation_targets: dict[str, str],
    dependency_status: dict[str, dict[str, str | bool]],
    config: ProjectConfig,
    artifact_paths: dict[str, Path],
) -> None:
    active_centers = sorted(center_results)
    production_strategy = (
        "Single-center production model."
        if len(active_centers) == 1
        else "Hard vote of center-specific predictions with probability-based tie-break."
    )
    lines = [
        "# Raman HSP70 classification report",
        "",
        "## Dataset",
        f"- Paired samples used: {qc_summary['n_samples']}",
        f"- Biological groups: {qc_summary['n_groups']}",
        f"- Class distribution: {qc_summary['labels']}",
        f"- Brain regions: {qc_summary['brain_regions']}",
        f"- Active brain-region filter: {qc_summary.get('brain_region_filter', 'all')}",
        f"- Active center filter: {qc_summary.get('active_centers', active_centers)}",
        f"- Excluded average files: {len(qc_summary['anomalies']['average_files'])}",
        f"- Incomplete pairs: {len(qc_summary['anomalies']['incomplete_pairs'])}",
        f"- Center mismatches: {len(qc_summary['anomalies']['center_mismatches'])}",
        "",
        "## Strategy",
        f"- Active centers: {', '.join(f'center{center}' for center in active_centers)}.",
        "- `center1500` and `center2900` are never concatenated into a single feature vector.",
        "- Canonical `brain_region` is added as explicit metadata, while `left/right` is ignored.",
        f"- Final production strategy: {production_strategy}",
        "",
        "## Preprocessing",
        f"- Map aggregation: {config.preprocessing.aggregation}",
        f"- Baseline: {config.preprocessing.baseline_method} (lambda={config.preprocessing.baseline_lambda}, iterations={config.preprocessing.baseline_iterations})",
        f"- Savitzky-Golay: window={config.preprocessing.savgol_window}, polyorder={config.preprocessing.savgol_polyorder}",
        f"- Despike: median window={config.preprocessing.despike_window}, z-threshold={config.preprocessing.despike_zscore_threshold}",
        f"- Normalization: {config.preprocessing.normalization}",
        "",
        "## Center-specific models",
    ]
    for center, model_results in sorted(center_results.items()):
        lines.append(f"### center{center}")
        for model_name, result in model_results.items():
            summary = result["summary"]
            lines.extend(
                [
                    f"- {model_name}: mean bal. acc. {summary['mean_balanced_accuracy']:.4f} ± {summary['std_balanced_accuracy']:.4f}, OOF bal. acc. {summary['oof_balanced_accuracy']:.4f}, OOF macro-F1 {summary['oof_macro_f1']:.4f}",
                ]
            )
        lines.append(f"- Best model for center{center}: {best_model_names_by_center[center]}")
        lines.append(f"- Permutation importance computed from: {permutation_targets[center]}")
        lines.append("")
    lines.extend(
        [
            "## Production model",
            f"- Mean balanced accuracy: {fusion_summary['mean_balanced_accuracy']:.4f} ± {fusion_summary['std_balanced_accuracy']:.4f}",
            f"- Mean macro-F1: {fusion_summary['mean_macro_f1']:.4f} ± {fusion_summary['std_macro_f1']:.4f}",
            f"- OOF balanced accuracy: {fusion_summary['oof_balanced_accuracy']:.4f}",
            f"- OOF macro-F1: {fusion_summary['oof_macro_f1']:.4f}",
            "",
            "## Brain-region breakdown",
        ]
    )
    for _, row in brain_region_summary.iterrows():
        lines.append(
            f"- {row['brain_region']}: n={int(row['n_samples'])}, groups={int(row['n_groups'])}, balanced accuracy={row['balanced_accuracy']:.4f}, macro-F1={row['macro_f1']:.4f}"
        )
    if not focus_region_summary.empty:
        lines.append("")
        lines.append("## Focus-region summary")
        for _, row in focus_region_summary.iterrows():
            lines.append(
                f"- {row['subset']}: n={int(row['n_samples'])}, groups={int(row['n_groups'])}, balanced accuracy={row['balanced_accuracy']:.4f}, macro-F1={row['macro_f1']:.4f}"
            )
        if qc_summary.get("brain_region_filter"):
            lines.append(
                "- Training metrics reflect only the active brain-region filter; inference marks other regions as `unsupported_brain_region`."
            )
        else:
            lines.append(
                "- `cerebellum` is retained in production predictions, but its region-level score should be treated as low-confidence because the group coverage is much weaker."
            )
        lines.append("")
    lines.append("## Optional modules")
    for module_name, status in dependency_status.items():
        availability = "available" if bool(status["available"]) else "missing"
        lines.append(f"- {module_name}: {availability}; {status['hint']}")
    lines.append("")
    lines.append("## Stable informative ranges")
    for center, ranges_df in sorted(ranges_by_center.items()):
        lines.append(f"### center{center}")
        if ranges_df.empty:
            lines.append("- Consensus ranges were not detected with the current thresholds.")
        else:
            for _, row in ranges_df.head(10).iterrows():
                lines.append(
                    f"- {row['start_cm1']:.1f}-{row['end_cm1']:.1f} cm^-1 | methods={row['methods']} | effect={row['dominant_effect']} | note={row['assignment_hint']}"
                )
        lines.append("")
    with (artifact_paths["reports"] / "summary.md").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
