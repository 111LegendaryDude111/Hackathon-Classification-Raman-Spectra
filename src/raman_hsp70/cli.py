from __future__ import annotations

import argparse
import json
import os
import random
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score

from .cache import load_or_build_dataset_cache
from .cnn import fit_final_cnn_model, train_cnn_fold
from .config import load_config
from .data import build_dataset, explode_center_samples, summarize_dataset
from .deployment import (
    SingleSpectrumClassifier,
    build_single_spectrum_output_row,
    parse_single_spectrum_txt,
    save_deployment_outputs,
    summarize_deployment_predictions,
    write_deployment_summary_report,
)
from .deployment_hypotheses import run_deployment_hypothesis_suite
from .evaluation import (
    choose_best_model,
    fuse_center_predictions,
    make_cv_splitters,
    run_nested_cv,
    summarize_by_brain_region,
    summarize_prediction_frame,
    summarize_region_subset,
)
from .experiments import load_cached_samples, run_hypothesis_suite
from .interpretation import (
    build_consensus_ranges,
    build_full_feature_matrix,
    compute_anova_bundle,
    compute_cnn_bundle,
    compute_linear_svm_bundle,
    compute_permutation_bundle,
    compute_pls_bundle,
    optional_dependency_status,
)
from .models import CenterLateFusionClassifier, build_classical_model_specs
from .recommended import run_recommended_suite
from .reporting import (
    plot_confusion_matrices,
    plot_preprocessed_means,
    plot_raw_spectra,
    prepare_artifact_dirs,
    save_model_outputs,
    save_qc_outputs,
    write_summary_report,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_config_path() -> str:
    return str(_project_root() / "configs" / "default_config.json")


def _default_deployment_config_path() -> str:
    return str(_project_root() / "configs" / "deployment_default.json")


def _apply_runtime_settings() -> None:
    root = _project_root()
    os.environ.setdefault("MPLCONFIGDIR", str((root / ".mplconfig").resolve()))
    warnings.filterwarnings(
        "ignore",
        message="y_pred contains classes not in y_true",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="A single label was found in 'y_true' and 'y_pred'",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="'multi_class' was deprecated",
        category=FutureWarning,
    )


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_cached_dataset(config) -> tuple[list, pd.DataFrame, dict]:
    return load_or_build_dataset_cache(config, _project_root())


def _apply_brain_region_filter(samples, manifest: pd.DataFrame, qc_summary: dict, brain_regions: list[str] | None):
    if not brain_regions:
        return samples, manifest, qc_summary
    allowed = set(brain_regions)
    filtered_samples = [sample for sample in samples if sample.brain_region in allowed]
    if not filtered_samples:
        raise ValueError(f"Brain-region filter {sorted(allowed)} removed all samples.")
    filtered_manifest = manifest[manifest["brain_region"].isin(allowed)].reset_index(drop=True)
    filtered_qc = summarize_dataset(filtered_samples, filtered_manifest, qc_summary["anomalies"])
    filtered_qc["brain_region_filter"] = sorted(allowed)
    return filtered_samples, filtered_manifest, filtered_qc


def _resolve_active_centers(config) -> tuple[str, ...]:
    centers = tuple(dict.fromkeys(config.active_centers or ("1500", "2900")))
    invalid = sorted(set(centers) - {"1500", "2900"})
    if invalid:
        raise ValueError(f"Unsupported center filter: {invalid}. Allowed centers: ['1500', '2900']")
    if not centers:
        raise ValueError("At least one active center must be configured.")
    return centers


def _save_classical_models(
    center_results: dict[str, dict[str, dict]],
    best_model_names_by_center: dict[str, str],
    supported_brain_regions: list[str] | None,
    artifact_paths: dict[str, Path],
) -> CenterLateFusionClassifier:
    center_estimators = {}
    for center, model_results in center_results.items():
        for model_name, result in model_results.items():
            joblib.dump(
                result["final_estimator"],
                artifact_paths["models"] / f"center{center}_{model_name}.joblib",
            )
        best_model_name = best_model_names_by_center[center]
        center_estimators[center] = model_results[best_model_name]["final_estimator"]
    fused_model = CenterLateFusionClassifier(
        center_estimators,
        supported_brain_regions=tuple(sorted(supported_brain_regions)) if supported_brain_regions else None,
    )
    joblib.dump(fused_model, artifact_paths["models"] / "best_classical_model.joblib")
    strategy = "single_center" if len(center_estimators) == 1 else "late_fusion_by_center"
    with (artifact_paths["models"] / "best_classical_model.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "strategy": strategy,
                "supported_brain_regions": sorted(supported_brain_regions) if supported_brain_regions else None,
                "active_centers": sorted(center_estimators),
                "centers": {
                    center: {
                        "best_model_name": best_model_names_by_center[center],
                        "best_params": center_results[center][best_model_names_by_center[center]]["final_best_params"],
                    }
                    for center in sorted(best_model_names_by_center)
                },
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    return fused_model


def _save_deployment_models(
    center_results: dict[str, dict[str, dict]],
    best_model_names_by_center: dict[str, str],
    artifact_paths: dict[str, Path],
) -> SingleSpectrumClassifier:
    center_estimators = {}
    for center, model_results in center_results.items():
        for model_name, result in model_results.items():
            joblib.dump(
                result["final_estimator"],
                artifact_paths["models"] / f"deployment_center{center}_{model_name}.joblib",
            )
        best_model_name = best_model_names_by_center[center]
        center_estimators[center] = model_results[best_model_name]["final_estimator"]
    bundle = SingleSpectrumClassifier(center_estimators)
    joblib.dump(bundle, artifact_paths["models"] / "best_single_spectrum_model.joblib")
    with (artifact_paths["models"] / "best_single_spectrum_model.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "input_interface": "single_spectrum_txt",
                "brain_region_dependency": False,
                "active_centers": sorted(center_estimators),
                "centers": {
                    center: {
                        "best_model_name": best_model_names_by_center[center],
                        "best_params": center_results[center][best_model_names_by_center[center]]["final_best_params"],
                    }
                    for center in sorted(best_model_names_by_center)
                },
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    return bundle


def _run_cnn_benchmark(samples, labels, groups, config, artifact_paths) -> tuple[dict | None, list | None]:
    if not config.cnn.enabled:
        return None, None
    outer_cv, _ = make_cv_splitters(config)
    split_list = list(outer_cv.split(np.zeros(len(samples)), labels, groups))
    fold_rows = []
    prediction_rows = []
    fold_artifacts = []
    for fold_idx, (train_idx, test_idx) in enumerate(split_list, start=1):
        print(f"[cnn] fold={fold_idx}/{len(split_list)} started", flush=True)
        train_samples = [samples[int(idx)] for idx in train_idx]
        test_samples = [samples[int(idx)] for idx in test_idx]
        artifact, state = train_cnn_fold(
            train_samples=train_samples,
            train_labels=labels[train_idx],
            train_groups=groups[train_idx],
            test_samples=test_samples,
            test_labels=labels[test_idx],
            config=config,
            fold_seed=config.seed + fold_idx,
        )
        fold_artifacts.append(artifact)
        print(
            f"[cnn] fold={fold_idx} balanced_accuracy={artifact.balanced_accuracy:.4f} macro_f1={artifact.macro_f1:.4f}",
            flush=True,
        )
        fold_rows.append(
            {
                "fold": fold_idx,
                "balanced_accuracy": artifact.balanced_accuracy,
                "macro_f1": artifact.macro_f1,
            }
        )
        class_names = state["label_encoder_classes"]
        for sample, truth, pred, proba in zip(
            test_samples,
            artifact.y_true,
            artifact.y_pred,
            artifact.probabilities,
            strict=True,
        ):
            row = {
                "model": "cnn",
                "fold": fold_idx,
                "sample_id": sample.sample_id,
                "group_id": sample.group_id,
                "label": truth,
                "prediction": pred,
            }
            for class_name, score in zip(class_names, proba, strict=True):
                row[f"proba_{class_name}"] = float(score)
            prediction_rows.append(row)
        torch.save(state, artifact_paths["models"] / f"cnn_fold_{fold_idx}.pt")

    final_state = fit_final_cnn_model(samples=samples, labels=labels, groups=groups, config=config)
    torch.save(final_state, artifact_paths["models"] / "cnn_final.pt")
    print("[cnn] final model checkpoint saved", flush=True)

    fold_df = pd.DataFrame(fold_rows)
    prediction_df = pd.DataFrame(prediction_rows).sort_values(["fold", "sample_id"]).reset_index(drop=True)
    fold_df.to_csv(artifact_paths["metrics"] / "cnn_fold_metrics.csv", index=False)
    prediction_df.to_csv(artifact_paths["predictions"] / "cnn_oof_predictions.csv", index=False)
    summary = {
        "mean_balanced_accuracy": float(fold_df["balanced_accuracy"].mean()),
        "mean_macro_f1": float(fold_df["macro_f1"].mean()),
        "oof_balanced_accuracy": float(
            balanced_accuracy_score(prediction_df["label"], prediction_df["prediction"])
        ),
        "oof_macro_f1": float(
            f1_score(prediction_df["label"], prediction_df["prediction"], average="macro")
        ),
    }
    return summary, fold_artifacts


def _run_cnn_only(args: argparse.Namespace) -> None:
    root = _project_root()
    config = load_config(args.config)
    _set_global_seed(config.seed)
    samples, _, _ = _load_cached_dataset(config)

    labels = np.array([sample.label for sample in samples])
    groups = np.array([sample.group_id for sample in samples])
    artifact_root = root / config.artifact_dir
    (artifact_root / "metrics").mkdir(parents=True, exist_ok=True)
    (artifact_root / "models").mkdir(parents=True, exist_ok=True)
    (artifact_root / "predictions").mkdir(parents=True, exist_ok=True)
    (artifact_root / "reports").mkdir(parents=True, exist_ok=True)

    outer_cv, _ = make_cv_splitters(config)
    fold_rows = []
    prediction_rows = []
    saliency_rows = []
    split_list = list(outer_cv.split(np.zeros(len(samples)), labels, groups))
    for fold_idx, (train_idx, test_idx) in enumerate(split_list, start=1):
        print(f"[cnn-only] fold={fold_idx}/{len(split_list)} started", flush=True)
        artifact, state = train_cnn_fold(
            train_samples=[samples[int(idx)] for idx in train_idx],
            train_labels=labels[train_idx],
            train_groups=groups[train_idx],
            test_samples=[samples[int(idx)] for idx in test_idx],
            test_labels=labels[test_idx],
            config=config,
            fold_seed=config.seed + 500 + fold_idx,
        )
        print(
            f"[cnn-only] fold={fold_idx} balanced_accuracy={artifact.balanced_accuracy:.4f} macro_f1={artifact.macro_f1:.4f}",
            flush=True,
        )
        fold_rows.append(
            {
                "fold": fold_idx,
                "balanced_accuracy": artifact.balanced_accuracy,
                "macro_f1": artifact.macro_f1,
            }
        )
        class_names = state["label_encoder_classes"]
        test_samples = [samples[int(idx)] for idx in test_idx]
        for sample, truth, pred, proba in zip(test_samples, artifact.y_true, artifact.y_pred, artifact.probabilities, strict=True):
            row = {
                "fold": fold_idx,
                "sample_id": sample.sample_id,
                "group_id": sample.group_id,
                "label": truth,
                "prediction": pred,
            }
            for class_name, score in zip(class_names, proba, strict=True):
                row[f"proba_{class_name}"] = float(score)
            prediction_rows.append(row)
        for wave, score in zip(state["feature_wavenumbers"], artifact.saliency, strict=True):
            saliency_rows.append({"fold": fold_idx, "wavenumber": float(wave), "saliency": float(score)})
        torch.save(state, artifact_root / "models" / f"cnn_fold_{fold_idx}.pt")

    final_state = fit_final_cnn_model(samples=samples, labels=labels, groups=groups, config=config)
    torch.save(final_state, artifact_root / "models" / "cnn_final.pt")

    fold_df = pd.DataFrame(fold_rows)
    prediction_df = pd.DataFrame(prediction_rows).sort_values(["fold", "sample_id"]).reset_index(drop=True)
    saliency_df = pd.DataFrame(saliency_rows)
    summary = {
        "mean_balanced_accuracy": float(fold_df["balanced_accuracy"].mean()),
        "std_balanced_accuracy": float(fold_df["balanced_accuracy"].std(ddof=0)),
        "mean_macro_f1": float(fold_df["macro_f1"].mean()),
        "std_macro_f1": float(fold_df["macro_f1"].std(ddof=0)),
        "oof_balanced_accuracy": float(
            balanced_accuracy_score(prediction_df["label"], prediction_df["prediction"])
        ),
        "oof_macro_f1": float(
            f1_score(prediction_df["label"], prediction_df["prediction"], average="macro")
        ),
    }

    fold_df.to_csv(artifact_root / "metrics" / "cnn_fold_metrics.csv", index=False)
    prediction_df.to_csv(artifact_root / "predictions" / "cnn_oof_predictions.csv", index=False)
    saliency_df.to_csv(artifact_root / "metrics" / "cnn_saliency.csv", index=False)
    with (artifact_root / "reports" / "cnn_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    with (artifact_root / "reports" / "cnn_summary.md").open("w", encoding="utf-8") as handle:
        handle.write(
            "\n".join(
                [
                    "# CNN summary",
                    "",
                    f"- Mean balanced accuracy: {summary['mean_balanced_accuracy']:.4f} ± {summary['std_balanced_accuracy']:.4f}",
                    f"- Mean macro-F1: {summary['mean_macro_f1']:.4f} ± {summary['std_macro_f1']:.4f}",
                    f"- OOF balanced accuracy: {summary['oof_balanced_accuracy']:.4f}",
                    f"- OOF macro-F1: {summary['oof_macro_f1']:.4f}",
                ]
            )
            + "\n"
        )
    print("[cnn-only] complete", flush=True)


def _predict(args: argparse.Namespace) -> None:
    root = _project_root()
    config = load_config(args.config)
    data_dir = root / (args.data_dir or config.data_dir)
    samples, manifest, _ = build_dataset(data_dir, aggregation=config.preprocessing.aggregation)
    model = joblib.load(args.model)
    supported_brain_regions = getattr(model, "supported_brain_regions", None)
    if supported_brain_regions is None:
        supported_brain_regions = tuple(sorted(config.brain_regions)) if config.brain_regions else None
    if supported_brain_regions is None:
        usable_samples = samples
        usable_manifest = manifest
        skipped_output = pd.DataFrame(columns=["sample_id", "group_id", "true_label", "prediction", "status"])
    else:
        allowed = set(supported_brain_regions)
        usable_samples = [sample for sample in samples if sample.brain_region in allowed]
        usable_manifest = manifest[manifest["brain_region"].isin(allowed)].copy()
        skipped_manifest = manifest[~manifest["brain_region"].isin(allowed)].copy()
        skipped_output = skipped_manifest[["sample_id", "group_id", "label"]].copy()
        skipped_output.rename(columns={"label": "true_label"}, inplace=True)
        skipped_output["prediction"] = ""
        skipped_output["status"] = "unsupported_brain_region"
    predictions = model.predict(usable_samples)
    probabilities = model.predict_proba(usable_samples)
    output = usable_manifest[["sample_id", "group_id", "label"]].copy()
    output.rename(columns={"label": "true_label"}, inplace=True)
    output["prediction"] = predictions
    output["status"] = "ok"
    for class_name, score_column in zip(model.classes_, probabilities.T, strict=True):
        output[f"proba_{class_name}"] = score_column
        if not skipped_output.empty:
            skipped_output[f"proba_{class_name}"] = np.nan
    if skipped_output.empty:
        combined = output
    else:
        combined_columns = list(output.columns)
        skipped_output = skipped_output.reindex(columns=combined_columns)
        records = output.to_dict(orient="records")
        records.extend(skipped_output.to_dict(orient="records"))
        combined = pd.DataFrame.from_records(records, columns=combined_columns)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")


def _predict_spectrum(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    model = joblib.load(args.model)
    sample = parse_single_spectrum_txt(args.spectrum, aggregation=config.preprocessing.aggregation)
    prediction = str(model.predict([sample])[0])
    probabilities = model.predict_proba([sample])[0]
    row = build_single_spectrum_output_row(
        sample=sample,
        prediction=prediction,
        probabilities=probabilities,
        class_names=model.classes_,
    )
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(output_path, index=False)
        print(f"Saved single-spectrum prediction to {output_path}")
    if args.json:
        print(json.dumps(row, ensure_ascii=False))
    else:
        print(prediction)


def build_full_pipeline_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the center-separated Raman HSP70 classical pipeline.")
    parser.add_argument(
        "--config",
        default=_default_config_path(),
        help="Path to the project JSON config.",
    )
    parser.add_argument(
        "--skip-cnn",
        action="store_true",
        help="Skip the optional 1D-CNN benchmark.",
    )
    return parser


def build_cnn_only_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the legacy paired-center 1D-CNN benchmark.")
    parser.add_argument(
        "--config",
        default=_default_config_path(),
        help="Path to the project JSON config.",
    )
    return parser


def build_predict_parser() -> argparse.ArgumentParser:
    root = _project_root()
    parser = argparse.ArgumentParser(
        description="Predict labels for paired Raman maps with the serialized production bundle."
    )
    parser.add_argument(
        "--config",
        default=_default_config_path(),
        help="Path to the project JSON config.",
    )
    parser.add_argument(
        "--model",
        default=str(root / "artifacts" / "models" / "best_classical_model.joblib"),
        help="Path to a serialized production bundle or sklearn pipeline.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory with Raman data. Defaults to config.data_dir.",
    )
    parser.add_argument(
        "--output",
        default=str(root / "artifacts" / "predictions" / "predictions.csv"),
        help="CSV path for predictions.",
    )
    return parser


def build_deployment_pipeline_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the organizer-compatible single-spectrum deployment bundle."
    )
    parser.add_argument(
        "--config",
        default=_default_deployment_config_path(),
        help="Path to the deployment JSON config.",
    )
    return parser


def build_predict_spectrum_parser() -> argparse.ArgumentParser:
    root = _project_root()
    parser = argparse.ArgumentParser(
        description="Predict a class for a single Raman spectrum text file."
    )
    parser.add_argument(
        "spectrum",
        help="Path to a single-spectrum TXT file.",
    )
    parser.add_argument(
        "--config",
        default=_default_deployment_config_path(),
        help="Path to the deployment JSON config.",
    )
    parser.add_argument(
        "--model",
        default=str(root / "artifacts_deployment" / "models" / "best_single_spectrum_model.joblib"),
        help="Path to a serialized single-spectrum deployment bundle.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional CSV path for a detailed one-row prediction record.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON object instead of only the predicted label.",
    )
    return parser


def build_deployment_hypothesis_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run organizer-compatible deployment hypotheses without changing the locked deployment bundle."
    )
    parser.add_argument(
        "--config",
        default=_default_deployment_config_path(),
        help="Path to the deployment JSON config.",
    )
    return parser


def build_hypothesis_suite_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run standalone hypothesis benchmarks without touching the main pipeline.")
    parser.add_argument(
        "--config",
        default=_default_config_path(),
        help="Path to the project JSON config.",
    )
    parser.add_argument(
        "--names",
        nargs="*",
        default=None,
        help="Optional list of specific hypothesis names to run.",
    )
    return parser


def build_recommended_suite_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the recommended center-separated baseline and preprocessing suite."
    )
    parser.add_argument(
        "--config",
        default=_default_config_path(),
        help="Path to the project JSON config.",
    )
    return parser


def run_full_pipeline_cli(argv: list[str] | None = None) -> None:
    _apply_runtime_settings()
    args = build_full_pipeline_parser().parse_args(argv)
    root = _project_root()
    config = load_config(args.config)
    _set_global_seed(config.seed)
    artifact_paths = prepare_artifact_dirs(root / config.artifact_dir)
    print("[stage] building dataset", flush=True)
    cache_path = artifact_paths["data"] / "dataset_cache.joblib"
    cache_existed = cache_path.exists()
    samples, manifest, qc_summary = _load_cached_dataset(config)
    samples, manifest, qc_summary = _apply_brain_region_filter(
        samples,
        manifest,
        qc_summary,
        config.brain_regions,
    )
    active_centers = _resolve_active_centers(config)
    qc_summary["active_centers"] = list(active_centers)
    print(
        "[stage] loaded dataset from cache" if cache_existed else "[stage] dataset cache written",
        flush=True,
    )
    print(f"[stage] dataset ready: {len(samples)} paired samples", flush=True)
    save_qc_outputs(manifest, qc_summary, artifact_paths)
    plot_raw_spectra(samples, artifact_paths, config)
    print("[stage] qc and raw eda saved", flush=True)

    center_samples = explode_center_samples(samples)
    center_results: dict[str, dict[str, dict]] = {}
    best_model_names_by_center: dict[str, str] = {}
    best_results_by_center: dict[str, dict] = {}
    ranges_by_center: dict[str, pd.DataFrame] = {}
    permutation_targets: dict[str, str] = {}

    for center in active_centers:
        center_subset = [sample for sample in center_samples if sample.center == center]
        center_labels = np.array([sample.label for sample in center_subset])
        center_groups = np.array([sample.group_id for sample in center_subset])
        classical_specs = build_classical_model_specs(
            config,
            center=center,
            include_brain_region=True,
        )
        print(f"[stage] running classical nested CV for center{center}", flush=True)
        model_results = run_nested_cv(classical_specs, center_subset, center_labels, center_groups, config)
        center_results[center] = model_results
        best_model_name = choose_best_model(model_results, config.cv.primary_metric)
        best_model_names_by_center[center] = best_model_name
        best_results_by_center[center] = model_results[best_model_name]
        print(f"[stage] center{center} done, best={best_model_name}", flush=True)

        print(f"[stage] computing interpretation bundles for center{center}", flush=True)
        _, wavenumbers, _, class_means = build_full_feature_matrix(
            center_subset,
            center_labels,
            config,
            center=center,
        )
        class_means_df = pd.DataFrame({"wavenumber": wavenumbers})
        for class_name, curve in class_means.items():
            class_means_df[class_name] = curve
        class_means_df.to_csv(
            artifact_paths["metrics"] / f"class_means_center{center}.csv",
            index=False,
        )

        anova_bundle = compute_anova_bundle(center_subset, center_labels, center_groups, config, center=center)
        svm_bundle = compute_linear_svm_bundle(
            center_subset,
            center_labels,
            config,
            model_results["svm"],
            center=center,
        )
        pls_bundle = compute_pls_bundle(model_results["plsda"], config, center=center)
        permutation_target_name = best_model_name
        if permutation_target_name == "expanded_peak_fwhm_lda":
            permutation_target_name = "logreg_pca"
        permutation_bundle = compute_permutation_bundle(
            center_subset,
            center_labels,
            config,
            model_results[permutation_target_name],
        )
        permutation_targets[center] = permutation_target_name
        ranges_df, score_table = build_consensus_ranges(
            wavenumbers=wavenumbers,
            labels=center_labels,
            class_means=class_means,
            anova_bundle=anova_bundle,
            linear_svm_bundle=svm_bundle,
            pls_bundle=pls_bundle,
            permutation_bundle=permutation_bundle,
            cnn_bundle=None,
        )
        ranges_df.to_csv(artifact_paths["metrics"] / f"consensus_ranges_center{center}.csv", index=False)
        score_table.to_csv(artifact_paths["metrics"] / f"feature_scores_center{center}.csv", index=False)
        pd.DataFrame(
            {
                "wavenumber": wavenumbers,
                "permutation_score": permutation_bundle.mean_score,
                "permutation_frequency": permutation_bundle.selection_frequency,
            }
        ).to_csv(
            artifact_paths["metrics"] / f"permutation_importance_center{center}.csv",
            index=False,
        )
        plot_preprocessed_means(wavenumbers, class_means, ranges_df, artifact_paths, center=center)
        ranges_by_center[center] = ranges_df

    _save_classical_models(center_results, best_model_names_by_center, config.brain_regions, artifact_paths)
    fusion_predictions = fuse_center_predictions(best_results_by_center)
    fusion_summary = summarize_prediction_frame(fusion_predictions, config.cv.primary_metric)
    brain_region_summary = summarize_by_brain_region(fusion_predictions)
    focus_regions = {"cortex", "striatum"} & set(fusion_predictions["brain_region"].dropna().unique().tolist())
    focus_region_summary = summarize_region_subset(
        fusion_predictions,
        brain_regions=focus_regions or {"cortex", "striatum"},
        label="+".join(sorted(focus_regions)) if focus_regions else "cortex+striatum",
    )
    dependency_status = optional_dependency_status()
    with (artifact_paths["reports"] / "optional_dependency_status.json").open("w", encoding="utf-8") as handle:
        json.dump(dependency_status, handle, indent=2, ensure_ascii=False)
    save_model_outputs(
        center_results=center_results,
        best_results_by_center=best_results_by_center,
        fusion_predictions=fusion_predictions,
        fusion_summary=fusion_summary,
        brain_region_summary=brain_region_summary,
        focus_region_summary=focus_region_summary,
        artifact_paths=artifact_paths,
    )
    plot_confusion_matrices(best_results_by_center, fusion_summary, artifact_paths)
    print(
        "[stage] classical production bundle saved "
        f"(centers={sorted(best_model_names_by_center)})",
        flush=True,
    )

    if not args.skip_cnn and config.cnn.enabled:
        print(
            "[stage] skipping cnn benchmark in full pipeline: center-separated rewrite applies only to the classical track",
            flush=True,
        )

    write_summary_report(
        qc_summary=qc_summary,
        center_results=center_results,
        best_model_names_by_center=best_model_names_by_center,
        fusion_summary=fusion_summary,
        brain_region_summary=brain_region_summary,
        focus_region_summary=focus_region_summary,
        ranges_by_center=ranges_by_center,
        permutation_targets=permutation_targets,
        dependency_status=dependency_status,
        config=config,
        artifact_paths=artifact_paths,
    )
    print("[stage] summary report saved", flush=True)
    strategy = "single-center bundle" if len(best_model_names_by_center) == 1 else "hard-vote multi-center bundle"
    print(f"Pipeline completed. Best classical model is a {strategy}: {best_model_names_by_center}", flush=True)
    print(f"Artifacts saved to: {artifact_paths['root']}")


def run_deployment_pipeline_cli(argv: list[str] | None = None) -> None:
    _apply_runtime_settings()
    args = build_deployment_pipeline_parser().parse_args(argv)
    root = _project_root()
    config = load_config(args.config)
    _set_global_seed(config.seed)
    artifact_paths = prepare_artifact_dirs(root / config.artifact_dir)
    print("[deploy] building dataset", flush=True)
    samples, manifest, qc_summary = _load_cached_dataset(config)
    save_qc_outputs(manifest, qc_summary, artifact_paths)
    center_samples = explode_center_samples(samples)
    active_centers = _resolve_active_centers(config)
    center_results: dict[str, dict[str, dict]] = {}
    best_model_names_by_center: dict[str, str] = {}
    best_results_by_center: dict[str, dict] = {}
    for center in active_centers:
        center_subset = [sample for sample in center_samples if sample.center == center]
        center_labels = np.array([sample.label for sample in center_subset])
        center_groups = np.array([sample.group_id for sample in center_subset])
        classical_specs = build_classical_model_specs(
            config,
            center=center,
            include_brain_region=False,
        )
        print(f"[deploy] running nested CV for center{center}", flush=True)
        model_results = run_nested_cv(classical_specs, center_subset, center_labels, center_groups, config)
        center_results[center] = model_results
        best_model_name = choose_best_model(model_results, config.cv.primary_metric)
        best_model_names_by_center[center] = best_model_name
        best_results_by_center[center] = model_results[best_model_name]
        print(f"[deploy] center{center} done, best={best_model_name}", flush=True)
    _save_deployment_models(center_results, best_model_names_by_center, artifact_paths)
    predictions = pd.concat(
        [result["oof_predictions"] for result in best_results_by_center.values()],
        ignore_index=True,
    ).sort_values(["fold", "center", "sample_id"]).reset_index(drop=True)
    bundle_summary = summarize_deployment_predictions(predictions, config.cv.primary_metric)
    _, center_summary, _ = save_deployment_outputs(
        center_results=center_results,
        best_results_by_center=best_results_by_center,
        best_model_names_by_center=best_model_names_by_center,
        bundle_summary=bundle_summary,
        artifact_paths=artifact_paths,
    )
    write_deployment_summary_report(
        qc_summary=qc_summary,
        best_model_names_by_center=best_model_names_by_center,
        center_summary=center_summary,
        bundle_summary=bundle_summary,
        config=config,
        artifact_paths=artifact_paths,
    )
    print(
        "[deploy] complete "
        f"mean_balanced_accuracy={bundle_summary['mean_balanced_accuracy']:.4f} "
        f"oof_balanced_accuracy={bundle_summary['oof_balanced_accuracy']:.4f}",
        flush=True,
    )
    print(f"[deploy] artifacts saved to {artifact_paths['root']}", flush=True)


def run_deployment_hypotheses_cli(argv: list[str] | None = None) -> None:
    _apply_runtime_settings()
    args = build_deployment_hypothesis_parser().parse_args(argv)
    root = _project_root()
    config = load_config(args.config)
    _set_global_seed(config.seed)
    samples, _, _ = _load_cached_dataset(config)
    outputs = run_deployment_hypothesis_suite(
        samples=samples,
        config=config,
        output_dir=root / config.artifact_dir / "hypotheses",
    )
    print(f"[deploy-hypotheses] complete saved_to={outputs['root']}", flush=True)


def run_cnn_only_cli(argv: list[str] | None = None) -> None:
    _apply_runtime_settings()
    args = build_cnn_only_parser().parse_args(argv)
    _run_cnn_only(args)


def predict_cli(argv: list[str] | None = None) -> None:
    _apply_runtime_settings()
    args = build_predict_parser().parse_args(argv)
    _predict(args)


def predict_spectrum_cli(argv: list[str] | None = None) -> None:
    _apply_runtime_settings()
    args = build_predict_spectrum_parser().parse_args(argv)
    _predict_spectrum(args)


def run_hypothesis_suite_cli(argv: list[str] | None = None) -> None:
    _apply_runtime_settings()
    args = build_hypothesis_suite_parser().parse_args(argv)
    root = _project_root()
    config = load_config(args.config)
    _set_global_seed(config.seed)
    samples = load_cached_samples(config, root)
    summary_df = run_hypothesis_suite(
        samples=samples,
        config=config,
        artifact_root=root / config.artifact_dir,
        names=args.names,
    )
    best_row = summary_df.iloc[0]
    print(
        "[hypothesis] complete "
        f"best={best_row['experiment']} "
        f"mean_balanced_accuracy={best_row['mean_balanced_accuracy']:.4f}",
        flush=True,
    )


def run_recommended_suite_cli(argv: list[str] | None = None) -> None:
    _apply_runtime_settings()
    args = build_recommended_suite_parser().parse_args(argv)
    root = _project_root()
    config = load_config(args.config)
    _set_global_seed(config.seed)
    samples, manifest, qc_summary = _load_cached_dataset(config)
    samples, manifest, qc_summary = _apply_brain_region_filter(
        samples,
        manifest,
        qc_summary,
        config.brain_regions,
    )
    outputs = run_recommended_suite(
        samples=samples,
        config=config,
        output_dir=root / config.artifact_dir / "recommended",
    )
    print(f"[recommended] complete saved_to={outputs['root']}", flush=True)
