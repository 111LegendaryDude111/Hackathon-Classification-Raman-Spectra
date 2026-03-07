from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ProjectConfig
from .data import PairedSample, explode_center_samples
from .deployment import summarize_deployment_predictions
from .evaluation import choose_best_model, run_nested_cv
from .models import (
    ModelSpec,
    build_classical_model_specs,
    build_raw_peak_hybrid_svm_model_spec,
    build_raw_svm_model_spec,
)


def _resolved_active_centers(config: ProjectConfig) -> tuple[str, ...]:
    return tuple(dict.fromkeys(config.active_centers or ("1500", "2900")))


def _clone_config(
    config: ProjectConfig,
    *,
    savgol_window: int | None = None,
    savgol_polyorder: int | None = None,
    normalization: str | None = None,
    svm_grid: list[dict] | None = None,
) -> ProjectConfig:
    preprocessing_updates: dict[str, object] = {}
    if savgol_window is not None:
        preprocessing_updates["savgol_window"] = savgol_window
    if savgol_polyorder is not None:
        preprocessing_updates["savgol_polyorder"] = savgol_polyorder
    if normalization is not None:
        preprocessing_updates["normalization"] = normalization
    next_config = config
    if preprocessing_updates:
        next_config = replace(next_config, preprocessing=replace(next_config.preprocessing, **preprocessing_updates))
    if svm_grid is not None:
        next_config = replace(next_config, svm_grid=svm_grid)
    return next_config


def _wider_svm_grid() -> list[dict]:
    return [
        {
            "clf__kernel": ["linear"],
            "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        },
        {
            "clf__kernel": ["rbf"],
            "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "clf__gamma": ["scale", 0.001, 0.01, 0.1],
        },
    ]


def _subset_samples(samples: list[PairedSample], subset_name: str) -> list[PairedSample]:
    if subset_name == "all":
        return list(samples)
    if subset_name == "cortex_striatum":
        allowed = {"cortex", "striatum"}
        return [sample for sample in samples if sample.brain_region in allowed]
    raise ValueError(f"Unsupported subset: {subset_name}")


def _logreg_spec(config: ProjectConfig, center: str) -> ModelSpec:
    return next(
        spec
        for spec in build_classical_model_specs(config, center=center, include_brain_region=False)
        if spec.name == "logreg_pca"
    )


def _candidate_specs(config: ProjectConfig, center: str, candidate_set: str) -> list[ModelSpec]:
    if candidate_set == "logreg_only":
        return [_logreg_spec(config, center)]
    if candidate_set == "logreg_plus_wide_svm":
        return [
            _logreg_spec(config, center),
            build_raw_svm_model_spec(
                config,
                center=center,
                include_brain_region=False,
                name="raw_svm_wide",
                description="Deployment hypothesis: raw spectrum + widened SVM grid",
            ),
        ]
    if candidate_set == "logreg_plus_wide_svm_plus_hybrid":
        return [
            _logreg_spec(config, center),
            build_raw_svm_model_spec(
                config,
                center=center,
                include_brain_region=False,
                name="raw_svm_wide",
                description="Deployment hypothesis: raw spectrum + widened SVM grid",
            ),
            build_raw_peak_hybrid_svm_model_spec(
                config,
                center=center,
                include_brain_region=False,
                param_grid=config.svm_grid,
                name="raw_peak_hybrid_svm_wide",
                description="Deployment hypothesis: raw + scientific peak features + widened SVM grid",
            ),
        ]
    raise ValueError(f"Unsupported candidate_set: {candidate_set}")


def _experiment_specs(config: ProjectConfig) -> list[dict]:
    no_sg = _clone_config(config, savgol_window=1, savgol_polyorder=0)
    no_sg_snv = _clone_config(no_sg, normalization="snv")
    no_sg_wide = _clone_config(no_sg, svm_grid=_wider_svm_grid())
    return [
        {
            "name": "reference_logreg",
            "description": "Current deployment baseline replicated with center-specific logreg_pca only.",
            "subset": "all",
            "restricted_bundle": False,
            "config": config,
            "candidate_set": "logreg_only",
        },
        {
            "name": "no_sg_logreg",
            "description": "Disable Savitzky-Golay smoothing and keep logreg_pca as the bundle candidate.",
            "subset": "all",
            "restricted_bundle": False,
            "config": no_sg,
            "candidate_set": "logreg_only",
        },
        {
            "name": "no_sg_snv_logreg",
            "description": "Disable Savitzky-Golay smoothing and swap L2 normalization to SNV.",
            "subset": "all",
            "restricted_bundle": False,
            "config": no_sg_snv,
            "candidate_set": "logreg_only",
        },
        {
            "name": "no_sg_wide_svm",
            "description": "Disable Savitzky-Golay smoothing and let widened raw-spectrum SVM compete with logreg_pca.",
            "subset": "all",
            "restricted_bundle": False,
            "config": no_sg_wide,
            "candidate_set": "logreg_plus_wide_svm",
        },
        {
            "name": "no_sg_hybrid_bundle",
            "description": "Disable Savitzky-Golay smoothing and add raw+peak hybrid SVM to the deployment candidate pool.",
            "subset": "all",
            "restricted_bundle": False,
            "config": no_sg_wide,
            "candidate_set": "logreg_plus_wide_svm_plus_hybrid",
        },
        {
            "name": "cortex_striatum_no_sg_hybrid",
            "description": "Restricted deployment hypothesis without cerebellum: cortex+striatum only, no SG, widened SVM, raw+peak hybrid.",
            "subset": "cortex_striatum",
            "restricted_bundle": True,
            "config": no_sg_wide,
            "candidate_set": "logreg_plus_wide_svm_plus_hybrid",
        },
    ]


def run_deployment_hypothesis_suite(
    *,
    samples: list[PairedSample],
    config: ProjectConfig,
    output_dir: str | Path,
) -> dict[str, Path]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    report_lines = [
        "# Deployment hypothesis suite",
        "",
        "- Goal: improve the organizer-compatible single-spectrum bundle without introducing unavailable inference features.",
        "- Excluded by design: map-level pixel statistics, pixel bootstrap, XY coordinates, paired-center fusion shortcuts.",
        "",
    ]

    for experiment in _experiment_specs(config):
        subset_samples = _subset_samples(samples, experiment["subset"])
        center_samples = explode_center_samples(subset_samples)
        best_results_by_center: dict[str, dict] = {}
        chosen_models: dict[str, str] = {}
        for center in _resolved_active_centers(experiment["config"]):
            subset = [sample for sample in center_samples if sample.center == center]
            labels = np.array([sample.label for sample in subset], dtype=object)
            groups = np.array([sample.group_id for sample in subset], dtype=object)
            specs = _candidate_specs(experiment["config"], center, experiment["candidate_set"])
            results = run_nested_cv(specs, subset, labels, groups, experiment["config"])
            best_model_name = choose_best_model(results, experiment["config"].cv.primary_metric)
            chosen_models[center] = best_model_name
            best_results_by_center[center] = results[best_model_name]
        pooled_predictions = pd.concat(
            [result["oof_predictions"] for result in best_results_by_center.values()],
            ignore_index=True,
        ).sort_values(["fold", "center", "sample_id"]).reset_index(drop=True)
        summary = summarize_deployment_predictions(pooled_predictions, experiment["config"].cv.primary_metric)
        summary_rows.append(
            {
                "experiment": experiment["name"],
                "description": experiment["description"],
                "subset": experiment["subset"],
                "restricted_bundle": experiment["restricted_bundle"],
                "n_paired_samples": len(subset_samples),
                "n_groups": len({sample.group_id for sample in subset_samples}),
                "center1500_model": chosen_models.get("1500", ""),
                "center2900_model": chosen_models.get("2900", ""),
                "mean_balanced_accuracy": summary["mean_balanced_accuracy"],
                "std_balanced_accuracy": summary["std_balanced_accuracy"],
                "mean_macro_f1": summary["mean_macro_f1"],
                "std_macro_f1": summary["std_macro_f1"],
                "oof_balanced_accuracy": summary["oof_balanced_accuracy"],
                "oof_macro_f1": summary["oof_macro_f1"],
                "normalization": experiment["config"].preprocessing.normalization,
                "savgol_window": int(experiment["config"].preprocessing.savgol_window),
                "savgol_polyorder": int(experiment["config"].preprocessing.savgol_polyorder),
            }
        )
        report_lines.extend(
            [
                f"## {experiment['name']}",
                f"- Subset: {experiment['subset']}",
                f"- Restricted bundle: {experiment['restricted_bundle']}",
                f"- center1500 winner: `{chosen_models.get('1500', '-')}`",
                f"- center2900 winner: `{chosen_models.get('2900', '-')}`",
                f"- Mean balanced accuracy: {summary['mean_balanced_accuracy']:.4f} ± {summary['std_balanced_accuracy']:.4f}",
                f"- OOF balanced accuracy: {summary['oof_balanced_accuracy']:.4f}",
                f"- OOF macro-F1: {summary['oof_macro_f1']:.4f}",
                "",
            ]
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["restricted_bundle", "mean_balanced_accuracy", "oof_macro_f1"],
        ascending=[True, False, False],
    )
    summary_path = output_root / "deployment_hypothesis_summary.csv"
    report_path = output_root / "deployment_hypothesis_report.md"
    metadata_path = output_root / "deployment_hypothesis_metadata.json"
    summary_df.to_csv(summary_path, index=False)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    metadata_path.write_text(
        pd.Series(
            {
                "active_centers": list(_resolved_active_centers(config)),
                "primary_metric": config.cv.primary_metric,
                "n_paired_samples": len(samples),
            }
        ).to_json(indent=2),
        encoding="utf-8",
    )
    return {
        "root": output_root,
        "summary_csv": summary_path,
        "report_md": report_path,
        "metadata_json": metadata_path,
    }
