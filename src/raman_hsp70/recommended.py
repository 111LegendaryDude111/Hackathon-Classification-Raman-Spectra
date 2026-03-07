from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ProjectConfig
from .data import PairedSample, explode_center_samples
from .evaluation import run_nested_cv
from .models import build_raw_svm_model_spec, build_scientific_peak_model_specs


def _resolved_active_centers(config: ProjectConfig) -> tuple[str, ...]:
    return tuple(dict.fromkeys(config.active_centers or ("1500", "2900")))


def _clone_preprocessing_config(
    config: ProjectConfig,
    *,
    baseline_method: str | None = None,
    savgol_window: int | None = None,
    savgol_polyorder: int | None = None,
) -> ProjectConfig:
    updates: dict[str, object] = {}
    if baseline_method is not None:
        updates["baseline_method"] = baseline_method
    if savgol_window is not None:
        updates["savgol_window"] = savgol_window
    if savgol_polyorder is not None:
        updates["savgol_polyorder"] = savgol_polyorder
    if not updates:
        return config
    return replace(config, preprocessing=replace(config.preprocessing, **updates))


def _preprocessing_variants(config: ProjectConfig) -> list[tuple[str, str, ProjectConfig]]:
    variants = [
        ("current_config", "Baseline A with the current preprocessing settings", config),
        (
            "airpls_same_sg",
            "Swap ALS to airPLS, keep the current Savitzky-Golay smoothing",
            _clone_preprocessing_config(config, baseline_method="airpls"),
        ),
        (
            "lighter_sg",
            "Keep ALS, reduce Savitzky-Golay window to 9 for lighter smoothing",
            _clone_preprocessing_config(config, savgol_window=9, savgol_polyorder=min(config.preprocessing.savgol_polyorder, 3)),
        ),
        (
            "no_sg",
            "Keep ALS, disable Savitzky-Golay smoothing",
            _clone_preprocessing_config(config, savgol_window=1, savgol_polyorder=0),
        ),
    ]
    deduped: list[tuple[str, str, ProjectConfig]] = []
    seen: set[tuple[str, int, int]] = set()
    for name, description, variant_config in variants:
        key = (
            variant_config.preprocessing.baseline_method,
            int(variant_config.preprocessing.savgol_window),
            int(variant_config.preprocessing.savgol_polyorder),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append((name, description, variant_config))
    return deduped


def _result_rows(
    *,
    center: str,
    family: str,
    n_samples: int,
    n_groups: int,
    results: dict[str, dict],
    variant_metadata: dict[str, tuple[str, str]] | None = None,
) -> list[dict]:
    rows: list[dict] = []
    for model_name, result in results.items():
        summary = result["summary"]
        row = {
            "center": center,
            "family": family,
            "model": model_name,
            "n_samples": n_samples,
            "n_groups": n_groups,
            "mean_balanced_accuracy": summary["mean_balanced_accuracy"],
            "std_balanced_accuracy": summary["std_balanced_accuracy"],
            "mean_macro_f1": summary["mean_macro_f1"],
            "std_macro_f1": summary["std_macro_f1"],
            "oof_balanced_accuracy": summary["oof_balanced_accuracy"],
            "oof_macro_f1": summary["oof_macro_f1"],
            "description": result["description"],
        }
        if variant_metadata is not None:
            variant_name, variant_description = variant_metadata[model_name]
            row["variant"] = variant_name
            row["variant_description"] = variant_description
        rows.append(row)
    return rows


def run_recommended_suite(
    *,
    samples: list[PairedSample],
    config: ProjectConfig,
    output_dir: str | Path,
) -> dict[str, Path]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    center_samples = explode_center_samples(samples)
    active_centers = _resolved_active_centers(config)

    baseline_rows: list[dict] = []
    preprocessing_rows: list[dict] = []
    report_lines = [
        "# Recommended baseline suite",
        "",
        f"- Brain-region filter: {config.brain_regions or 'all'}",
        f"- Active centers: {list(active_centers)}",
        f"- Primary metric: {config.cv.primary_metric}",
        "",
    ]

    for center in active_centers:
        subset = [sample for sample in center_samples if sample.center == center]
        labels = np.array([sample.label for sample in subset], dtype=object)
        groups = np.array([sample.group_id for sample in subset], dtype=object)
        n_samples = len(subset)
        n_groups = len(pd.Series(groups).unique())

        baseline_specs = [
            build_raw_svm_model_spec(
                config,
                center=center,
                include_brain_region=True,
                name="raw_svm",
            ),
            *build_scientific_peak_model_specs(
                config,
                center=center,
                include_brain_region=True,
            ),
        ]
        baseline_results = run_nested_cv(baseline_specs, subset, labels, groups, config)
        baseline_rows.extend(
            _result_rows(
                center=center,
                family="recommended_baselines",
                n_samples=n_samples,
                n_groups=n_groups,
                results=baseline_results,
            )
        )

        variant_specs = []
        variant_metadata: dict[str, tuple[str, str]] = {}
        for variant_name, variant_description, variant_config in _preprocessing_variants(config):
            spec_name = f"raw_svm__{variant_name}"
            variant_specs.append(
                build_raw_svm_model_spec(
                    variant_config,
                    center=center,
                    include_brain_region=True,
                    name=spec_name,
                    description=f"Baseline A preprocessing ablation: {variant_description}",
                )
            )
            variant_metadata[spec_name] = (variant_name, variant_description)
        preprocessing_results = run_nested_cv(variant_specs, subset, labels, groups, config)
        preprocessing_rows.extend(
            _result_rows(
                center=center,
                family="preprocessing_ablation",
                n_samples=n_samples,
                n_groups=n_groups,
                results=preprocessing_results,
                variant_metadata=variant_metadata,
            )
        )

        baseline_df = pd.DataFrame(
            [row for row in baseline_rows if row["center"] == center and row["family"] == "recommended_baselines"]
        )
        preproc_df = pd.DataFrame(
            [row for row in preprocessing_rows if row["center"] == center and row["family"] == "preprocessing_ablation"]
        )
        best_baseline = baseline_df.sort_values(
            ["mean_balanced_accuracy", "oof_macro_f1"],
            ascending=False,
        ).iloc[0]
        best_preproc = preproc_df.sort_values(
            ["mean_balanced_accuracy", "oof_macro_f1"],
            ascending=False,
        ).iloc[0]

        report_lines.extend(
            [
                f"## center{center}",
                f"- Samples: {n_samples}",
                f"- Biological groups: {n_groups}",
                f"- Best baseline family result: `{best_baseline['model']}` | mean bal. acc. {best_baseline['mean_balanced_accuracy']:.4f} | OOF macro-F1 {best_baseline['oof_macro_f1']:.4f}",
                f"- Best preprocessing variant for raw SVM: `{best_preproc['variant']}` | mean bal. acc. {best_preproc['mean_balanced_accuracy']:.4f} | OOF macro-F1 {best_preproc['oof_macro_f1']:.4f}",
                "",
            ]
        )

    baseline_df = pd.DataFrame(baseline_rows).sort_values(
        ["center", "mean_balanced_accuracy", "oof_macro_f1"],
        ascending=[True, False, False],
    )
    preprocessing_df = pd.DataFrame(preprocessing_rows).sort_values(
        ["center", "mean_balanced_accuracy", "oof_macro_f1"],
        ascending=[True, False, False],
    )

    baseline_path = output_root / "recommended_baselines.csv"
    preprocessing_path = output_root / "recommended_preprocessing.csv"
    report_path = output_root / "recommended_report.md"
    metadata_path = output_root / "recommended_suite_metadata.json"

    baseline_df.to_csv(baseline_path, index=False)
    preprocessing_df.to_csv(preprocessing_path, index=False)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    metadata_path.write_text(
        pd.Series(
            {
                "brain_regions": config.brain_regions or "all",
                "active_centers": list(active_centers),
                "primary_metric": config.cv.primary_metric,
                "n_paired_samples": len(samples),
            }
        ).to_json(indent=2),
        encoding="utf-8",
    )
    return {
        "root": output_root,
        "baseline_csv": baseline_path,
        "preprocessing_csv": preprocessing_path,
        "report_md": report_path,
        "metadata_json": metadata_path,
    }
