from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from statsmodels.stats.multitest import fdrcorrection

from .cnn import CNNFoldArtifact
from .config import ProjectConfig
from .data import CenterSample
from .evaluation import make_cv_splitters
from .models import build_linear_svm_interpreter, build_preprocessor


KNOWN_ASSIGNMENTS = [
    (1060.0, 1095.0, "C-C skeletal modes / lipids / nucleic acids"),
    (1120.0, 1135.0, "lipid backbone and C-C vibrations"),
    (1290.0, 1300.0, "CH2 twisting in lipids"),
    (1420.0, 1452.0, "CH deformation, lipids/proteins"),
    (2840.0, 2885.0, "CH2 symmetric stretching"),
    (2890.0, 2945.0, "CH3/CH2 asymmetric stretching"),
]


@dataclass(frozen=True)
class ImportanceBundle:
    mean_score: np.ndarray
    selection_frequency: np.ndarray
    stable_mask: np.ndarray
    threshold_description: str


def build_full_feature_matrix(
    samples: list[CenterSample],
    labels: np.ndarray,
    config: ProjectConfig,
    center: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    # This full fit is used only for descriptive visualization of class means,
    # not for model selection or metric estimation.
    preprocessor = build_preprocessor(config, center=center, include_brain_region=False)
    x_full = preprocessor.fit_transform(samples)
    axis = preprocessor.get_feature_axis()
    class_names = np.array(sorted(np.unique(labels).tolist()))
    class_means = {
        class_name: x_full[labels == class_name].mean(axis=0)
        for class_name in class_names
    }
    return x_full, axis.wavenumbers, axis.regions, class_means


def compute_anova_bundle(
    samples: list[CenterSample],
    labels: np.ndarray,
    groups: np.ndarray,
    config: ProjectConfig,
    center: str,
) -> ImportanceBundle:
    outer_cv, _ = make_cv_splitters(config)
    splits = list(outer_cv.split(np.zeros(len(samples)), labels, groups))
    preprocessor = build_preprocessor(config, center=center, include_brain_region=False)
    preprocessor.fit(samples)
    n_features = preprocessor.get_feature_axis().wavenumbers.shape[0]
    selection = np.zeros(n_features, dtype=np.float32)
    mean_score = np.zeros(n_features, dtype=np.float32)
    class_names = sorted(np.unique(labels).tolist())
    for train_idx, _ in splits:
        x_train = preprocessor.transform([samples[int(idx)] for idx in train_idx])
        y_train = labels[train_idx]
        f_scores = np.zeros(n_features, dtype=np.float32)
        p_values = np.ones(n_features, dtype=np.float32)
        for feature_idx in range(n_features):
            grouped = [x_train[y_train == class_name, feature_idx] for class_name in class_names]
            stat, p_value = f_oneway(*grouped)
            f_scores[feature_idx] = np.nan_to_num(stat, nan=0.0, posinf=0.0, neginf=0.0)
            p_values[feature_idx] = np.nan_to_num(p_value, nan=1.0, posinf=1.0, neginf=1.0)
        rejected, _ = fdrcorrection(p_values, alpha=0.05)
        selection += rejected.astype(np.float32)
        mean_score += f_scores
    selection_frequency = selection / max(1, len(splits))
    mean_score /= max(1, len(splits))
    stable_mask = selection_frequency >= 0.75
    return ImportanceBundle(
        mean_score=mean_score,
        selection_frequency=selection_frequency,
        stable_mask=stable_mask,
        threshold_description="FDR-adjusted ANOVA significance in at least 75% of outer folds",
    )


def compute_linear_svm_bundle(
    samples: list[CenterSample],
    labels: np.ndarray,
    config: ProjectConfig,
    svm_result: dict,
    center: str,
) -> ImportanceBundle:
    preprocessor = build_preprocessor(config, center=center, include_brain_region=False)
    preprocessor.fit(samples)
    n_features = preprocessor.get_feature_axis().wavenumbers.shape[0]
    selection = np.zeros(n_features, dtype=np.float32)
    mean_score = np.zeros(n_features, dtype=np.float32)
    for meta in svm_result["fold_meta"]:
        train_idx = meta["train_idx"]
        c_value = float(meta["best_params"].get("clf__C", 1.0))
        interpreter = build_linear_svm_interpreter(
            config,
            center=center,
            include_brain_region=True,
            c_value=c_value,
        )
        train_samples = [samples[int(idx)] for idx in train_idx]
        y_train = labels[train_idx]
        interpreter.fit(train_samples, y_train)
        coefs = interpreter.named_steps["clf"].coef_
        spectral_feature_count = getattr(
            interpreter.named_steps["preprocess"],
            "spectral_feature_count_",
            coefs.shape[1],
        )
        score = np.abs(coefs[:, :spectral_feature_count]).mean(axis=0)
        threshold = np.quantile(score, 0.9)
        selection += (score >= threshold).astype(np.float32)
        mean_score += score.astype(np.float32)
    selection_frequency = selection / max(1, len(svm_result["fold_meta"]))
    mean_score /= max(1, len(svm_result["fold_meta"]))
    stable_mask = selection_frequency >= 0.5
    return ImportanceBundle(
        mean_score=mean_score,
        selection_frequency=selection_frequency,
        stable_mask=stable_mask,
        threshold_description="Top 10% |coef| in at least 50% of outer folds",
    )


def compute_pls_bundle(pls_result: dict, config: ProjectConfig, center: str) -> ImportanceBundle:
    fold_estimators = pls_result["fold_estimators"]
    first_estimator = fold_estimators[0]
    spectral_feature_count = getattr(
        first_estimator.named_steps["preprocess"],
        "spectral_feature_count_",
        first_estimator.named_steps["scale"].n_features_in_,
    )
    n_features = spectral_feature_count
    selection = np.zeros(n_features, dtype=np.float32)
    mean_score = np.zeros(n_features, dtype=np.float32)
    for estimator in fold_estimators:
        vip = estimator.named_steps["clf"].vip_scores()[:spectral_feature_count]
        selection += (vip >= 1.0).astype(np.float32)
        mean_score += vip.astype(np.float32)
    selection_frequency = selection / max(1, len(fold_estimators))
    mean_score /= max(1, len(fold_estimators))
    stable_mask = (selection_frequency >= 0.75) & (mean_score >= 1.0)
    return ImportanceBundle(
        mean_score=mean_score,
        selection_frequency=selection_frequency,
        stable_mask=stable_mask,
        threshold_description="VIP >= 1.0 in at least 75% of outer folds",
    )


def compute_permutation_bundle(
    samples: list[CenterSample],
    labels: np.ndarray,
    config: ProjectConfig,
    model_result: dict,
    n_repeats: int = 5,
) -> ImportanceBundle:
    fold_estimators = model_result["fold_estimators"]
    fold_meta = model_result["fold_meta"]
    if not fold_estimators:
        return ImportanceBundle(
            mean_score=np.array([], dtype=np.float32),
            selection_frequency=np.array([], dtype=np.float32),
            stable_mask=np.array([], dtype=bool),
            threshold_description="Permutation importance was not computed because no fold estimators are available",
        )

    first_estimator = fold_estimators[0]
    spectral_feature_count = getattr(
        first_estimator.named_steps["preprocess"],
        "spectral_feature_count_",
        first_estimator.named_steps["scale"].n_features_in_,
    )
    selection = np.zeros(spectral_feature_count, dtype=np.float32)
    mean_score = np.zeros(spectral_feature_count, dtype=np.float32)

    for estimator, meta in zip(fold_estimators, fold_meta, strict=True):
        test_idx = meta["test_idx"]
        test_samples = np.asarray([samples[int(idx)] for idx in test_idx], dtype=object)
        y_test = labels[test_idx]
        transformed = estimator.named_steps["preprocess"].transform(test_samples)
        downstream_steps = [
            (name, step)
            for name, step in estimator.named_steps.items()
            if name != "preprocess"
        ]
        downstream = Pipeline(downstream_steps)
        permutation = permutation_importance(
            downstream,
            transformed,
            y_test,
            scoring="balanced_accuracy",
            n_repeats=n_repeats,
            random_state=config.seed + int(meta["fold"]),
            n_jobs=1,
        )
        score = permutation.importances_mean[:spectral_feature_count].astype(np.float32)
        top_k = max(1, int(np.ceil(score.shape[0] * 0.1)))
        top_indices = np.argsort(score)[-top_k:]
        selection[top_indices] += 1.0
        mean_score += score

    selection_frequency = selection / max(1, len(fold_estimators))
    mean_score /= max(1, len(fold_estimators))
    stable_mask = selection_frequency >= 0.5
    return ImportanceBundle(
        mean_score=mean_score,
        selection_frequency=selection_frequency,
        stable_mask=stable_mask,
        threshold_description="Top 10% permutation importance in at least 50% of outer folds",
    )


def compute_cnn_bundle(cnn_artifacts: list[CNNFoldArtifact] | None) -> ImportanceBundle | None:
    if not cnn_artifacts:
        return None
    saliency_matrix = np.vstack([artifact.saliency for artifact in cnn_artifacts])
    mean_score = saliency_matrix.mean(axis=0)
    thresholds = np.quantile(saliency_matrix, 0.9, axis=1)
    selection = np.vstack(
        [(row >= threshold).astype(np.float32) for row, threshold in zip(saliency_matrix, thresholds, strict=True)]
    )
    selection_frequency = selection.mean(axis=0)
    stable_mask = selection_frequency >= 0.5
    return ImportanceBundle(
        mean_score=mean_score.astype(np.float32),
        selection_frequency=selection_frequency.astype(np.float32),
        stable_mask=stable_mask,
        threshold_description="Top 10% saliency in at least 50% of outer folds",
    )


def optional_dependency_status() -> dict[str, dict[str, str | bool]]:
    modules = {
        "shap": "Install `pip install -e .[interpretability]` to enable SHAP.",
        "pywt": "Install `pip install -e .[wavelets]` to enable wavelet features.",
    }
    status: dict[str, dict[str, str | bool]] = {}
    for module_name, hint in modules.items():
        try:
            __import__(module_name)
        except Exception:
            status[module_name] = {"available": False, "hint": hint}
        else:
            status[module_name] = {"available": True, "hint": "available"}
    return status


def _contiguous_ranges(wavenumbers: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    split_points = np.where(np.diff(idx) > 1)[0] + 1
    return np.split(idx, split_points)


def _assignment_for_range(start_cm1: float, end_cm1: float) -> str:
    overlaps = [
        description
        for left, right, description in KNOWN_ASSIGNMENTS
        if not (end_cm1 < left or start_cm1 > right)
    ]
    return "; ".join(overlaps) if overlaps else "no direct overlap with the reference assignment table"


def build_consensus_ranges(
    wavenumbers: np.ndarray,
    labels: np.ndarray,
    class_means: dict[str, np.ndarray],
    anova_bundle: ImportanceBundle,
    linear_svm_bundle: ImportanceBundle,
    pls_bundle: ImportanceBundle,
    permutation_bundle: ImportanceBundle | None,
    cnn_bundle: ImportanceBundle | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_table = pd.DataFrame(
        {
            "wavenumber": wavenumbers,
            "anova_score": anova_bundle.mean_score,
            "anova_frequency": anova_bundle.selection_frequency,
            "svm_score": linear_svm_bundle.mean_score,
            "svm_frequency": linear_svm_bundle.selection_frequency,
            "pls_vip": pls_bundle.mean_score,
            "pls_frequency": pls_bundle.selection_frequency,
        }
    )
    support = (
        anova_bundle.stable_mask.astype(int)
        + linear_svm_bundle.stable_mask.astype(int)
        + pls_bundle.stable_mask.astype(int)
    )
    method_names = ["anova", "linear_svm", "plsda"]
    if permutation_bundle is not None:
        score_table["permutation_score"] = permutation_bundle.mean_score
        score_table["permutation_frequency"] = permutation_bundle.selection_frequency
        support += permutation_bundle.stable_mask.astype(int)
        method_names.append("permutation")
    if cnn_bundle is not None:
        score_table["cnn_saliency"] = cnn_bundle.mean_score
        score_table["cnn_frequency"] = cnn_bundle.selection_frequency
        support += cnn_bundle.stable_mask.astype(int)
        method_names.append("cnn")
    support_threshold = 2 if len(method_names) >= 2 else 1
    consensus_mask = support >= support_threshold
    ranges = []
    for indices in _contiguous_ranges(wavenumbers, consensus_mask):
        if indices.size < 2:
            continue
        start_cm1 = float(wavenumbers[indices[0]])
        end_cm1 = float(wavenumbers[indices[-1]])
        class_window_means = {
            class_name: float(class_means[class_name][indices].mean())
            for class_name in class_means
        }
        dominant_high = max(class_window_means, key=class_window_means.get)
        dominant_low = min(class_window_means, key=class_window_means.get)
        active_methods = []
        if np.any(anova_bundle.stable_mask[indices]):
            active_methods.append("anova")
        if np.any(linear_svm_bundle.stable_mask[indices]):
            active_methods.append("linear_svm")
        if np.any(pls_bundle.stable_mask[indices]):
            active_methods.append("plsda")
        if permutation_bundle is not None and np.any(permutation_bundle.stable_mask[indices]):
            active_methods.append("permutation")
        if cnn_bundle is not None and np.any(cnn_bundle.stable_mask[indices]):
            active_methods.append("cnn")
        ranges.append(
            {
                "start_cm1": start_cm1,
                "end_cm1": end_cm1,
                "width_cm1": float(end_cm1 - start_cm1),
                "support_mean": float(support[indices].mean()),
                "methods": ",".join(active_methods),
                "dominant_effect": f"{dominant_high} > {dominant_low}",
                "assignment_hint": _assignment_for_range(start_cm1, end_cm1),
            }
        )
    ranges_df = pd.DataFrame(ranges).sort_values(["support_mean", "start_cm1"], ascending=[False, True])
    return ranges_df, score_table
