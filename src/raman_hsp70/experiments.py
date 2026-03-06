from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import GridConfig, PreprocessingConfig, ProjectConfig
from .data import PairedSample, build_dataset
from .evaluation import run_nested_cv, summarize_model_result
from .models import ModelSpec, PLSDAClassifier
from .preprocessing import ExperimentalRamanFeatureExtractor, PeakFeatureExtractor


@dataclass(frozen=True)
class HypothesisSpec:
    name: str
    description: str
    subset: str
    direct_comparison: bool
    promotion_ready: bool
    cv_overrides: tuple[int, int] | None
    evaluation_mode: str
    model_spec: ModelSpec


@dataclass(frozen=True)
class HypothesisOutcome:
    spec: HypothesisSpec
    n_samples: int
    n_groups: int
    groups_per_label: dict[str, int]
    result: dict


class PeakPLSDAStackingClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        grid: GridConfig,
        preprocessing: PreprocessingConfig,
        seed: int,
        pls_n_components: int = 6,
        peak_solver: str = "svd",
        peak_shrinkage: str | float | None = None,
        meta_C: float = 1.0,
        inner_splits: int = 3,
    ) -> None:
        self.grid = grid
        self.preprocessing = preprocessing
        self.seed = seed
        self.pls_n_components = pls_n_components
        self.peak_solver = peak_solver
        self.peak_shrinkage = peak_shrinkage
        self.meta_C = meta_C
        self.inner_splits = inner_splits

    def fit(self, X: list[PairedSample], y: np.ndarray) -> "PeakPLSDAStackingClassifier":
        samples = list(X)
        labels = np.asarray(y)
        groups = np.array([sample.group_id for sample in samples])
        self.classes_ = np.unique(labels)

        self.full_extractor_ = ExperimentalRamanFeatureExtractor(
            grid=self.grid,
            preprocessing=self.preprocessing,
        ).fit(samples)
        self.peak_extractor_ = PeakFeatureExtractor(
            grid=self.grid,
            preprocessing=self.preprocessing,
            normalization_override="snv",
        ).fit(samples)

        full_features = self.full_extractor_.transform(samples)
        peak_features = self.peak_extractor_.transform(samples)

        meta_features = self._build_meta_training_matrix(
            full_features=full_features,
            peak_features=peak_features,
            labels=labels,
            groups=groups,
        )
        self.meta_clf_ = LogisticRegression(
            C=self.meta_C,
            class_weight="balanced",
            max_iter=4000,
            multi_class="multinomial",
            random_state=self.seed,
        )
        self.meta_clf_.fit(meta_features, labels)
        self.peak_model_ = self._build_peak_model().fit(peak_features, labels)
        self.pls_model_ = self._build_pls_model().fit(full_features, labels)
        return self

    def predict_proba(self, X: list[PairedSample]) -> np.ndarray:
        samples = list(X)
        full_features = self.full_extractor_.transform(samples)
        peak_features = self.peak_extractor_.transform(samples)
        meta_features = self._meta_features_from_models(full_features, peak_features)
        probabilities = self.meta_clf_.predict_proba(meta_features)
        return self._align_probabilities(probabilities, self.meta_clf_.classes_)

    def predict(self, X: list[PairedSample]) -> np.ndarray:
        probabilities = self.predict_proba(X)
        indices = np.argmax(probabilities, axis=1)
        return self.classes_[indices]

    def _build_meta_training_matrix(
        self,
        full_features: np.ndarray,
        peak_features: np.ndarray,
        labels: np.ndarray,
        groups: np.ndarray,
    ) -> np.ndarray:
        min_groups_per_class = int(
            pd.DataFrame({"label": labels, "group_id": groups})
            .groupby("label")["group_id"]
            .nunique()
            .min()
        )
        n_splits = max(2, min(self.inner_splits, min_groups_per_class))
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.seed,
        )
        meta_features = np.zeros((labels.shape[0], self.classes_.shape[0] * 2), dtype=np.float32)
        for train_idx, valid_idx in splitter.split(np.zeros(labels.shape[0]), labels, groups):
            peak_model = self._build_peak_model().fit(peak_features[train_idx], labels[train_idx])
            pls_model = self._build_pls_model().fit(full_features[train_idx], labels[train_idx])
            peak_proba = self._align_probabilities(
                peak_model.predict_proba(peak_features[valid_idx]),
                peak_model.classes_,
            )
            pls_proba = self._align_probabilities(
                pls_model.predict_proba(full_features[valid_idx]),
                pls_model.classes_,
            )
            meta_features[valid_idx] = np.hstack([peak_proba, pls_proba]).astype(np.float32)
        return meta_features

    def _meta_features_from_models(self, full_features: np.ndarray, peak_features: np.ndarray) -> np.ndarray:
        peak_proba = self._align_probabilities(
            self.peak_model_.predict_proba(peak_features),
            self.peak_model_.classes_,
        )
        pls_proba = self._align_probabilities(
            self.pls_model_.predict_proba(full_features),
            self.pls_model_.classes_,
        )
        return np.hstack([peak_proba, pls_proba]).astype(np.float32)

    def _build_peak_model(self) -> Pipeline:
        lda_kwargs: dict[str, object] = {"solver": self.peak_solver}
        if self.peak_solver != "svd" and self.peak_shrinkage is not None:
            lda_kwargs["shrinkage"] = self.peak_shrinkage
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis(**lda_kwargs)),
            ]
        )

    def _build_pls_model(self) -> Pipeline:
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", PLSDAClassifier(n_components=self.pls_n_components)),
            ]
        )

    def _align_probabilities(self, probabilities: np.ndarray, classes: np.ndarray) -> np.ndarray:
        aligned = np.zeros((probabilities.shape[0], self.classes_.shape[0]), dtype=np.float32)
        class_to_index = {class_name: idx for idx, class_name in enumerate(self.classes_)}
        for source_idx, class_name in enumerate(classes):
            aligned[:, class_to_index[class_name]] = probabilities[:, source_idx]
        return aligned


def _clone_config_with_cv(config: ProjectConfig, cv_overrides: tuple[int, int] | None) -> ProjectConfig:
    if cv_overrides is None:
        return config
    outer_splits, inner_splits = cv_overrides
    return replace(
        config,
        cv=replace(config.cv, outer_splits=outer_splits, inner_splits=inner_splits),
    )


def _filter_samples(samples: list[PairedSample], subset: str) -> list[PairedSample]:
    if subset == "all":
        return list(samples)
    if subset == "cortex_only":
        return [sample for sample in samples if sample.anatomy.startswith("cortex")]
    raise ValueError(f"Unsupported subset: {subset}")


def _subset_summary(samples: list[PairedSample]) -> tuple[int, int, dict[str, int]]:
    frame = pd.DataFrame(
        {
            "label": [sample.label for sample in samples],
            "group_id": [sample.group_id for sample in samples],
        }
    )
    groups_per_label = frame.groupby("label")["group_id"].nunique().sort_index().to_dict()
    return len(samples), int(frame["group_id"].nunique()), {key: int(value) for key, value in groups_per_label.items()}


def _scoring_dict() -> dict[str, object]:
    return {
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
        "macro_f1": make_scorer(f1_score, average="macro"),
    }


def _run_logo_cv(
    model_spec: ModelSpec,
    samples: list[PairedSample],
    labels: np.ndarray,
    groups: np.ndarray,
    config: ProjectConfig,
) -> dict:
    outer_cv = LeaveOneGroupOut()
    min_groups_per_class = int(
        pd.DataFrame({"label": labels, "group_id": groups})
        .groupby("label")["group_id"]
        .nunique()
        .min()
    )
    inner_splits = max(2, min(config.cv.inner_splits, min_groups_per_class))
    inner_cv = StratifiedGroupKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=config.seed + 17,
    )
    class_names = sorted(np.unique(labels).tolist())
    fold_rows: list[dict] = []
    oof_rows: list[dict] = []
    split_list = list(outer_cv.split(np.zeros(len(samples)), labels, groups))

    for fold_idx, (train_idx, test_idx) in enumerate(split_list, start=1):
        print(f"[logo] model={model_spec.name} fold={fold_idx}/{len(split_list)}", flush=True)
        train_samples = [samples[int(idx)] for idx in train_idx]
        test_samples = [samples[int(idx)] for idx in test_idx]
        y_train = labels[train_idx]
        y_test = labels[test_idx]
        groups_train = groups[train_idx]
        search = GridSearchCV(
            estimator=clone(model_spec.estimator),
            param_grid=model_spec.param_grid,
            scoring=_scoring_dict(),
            refit=config.cv.primary_metric,
            cv=inner_cv,
            n_jobs=1,
            verbose=0,
        )
        search.fit(train_samples, y_train, groups=groups_train)
        estimator = search.best_estimator_
        y_pred = estimator.predict(test_samples)
        probabilities = estimator.predict_proba(test_samples)
        estimator_classes = list(estimator.classes_)
        fold_rows.append(
            {
                "fold": fold_idx,
                "test_group": str(groups[test_idx][0]),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
                "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
                "best_params": search.best_params_,
                "best_inner_score": float(search.best_score_),
            }
        )
        for sample, truth, pred, proba in zip(test_samples, y_test, y_pred, probabilities, strict=True):
            row = {
                "model": model_spec.name,
                "fold": fold_idx,
                "sample_id": sample.sample_id,
                "group_id": sample.group_id,
                "label": truth,
                "prediction": pred,
            }
            for class_name in class_names:
                class_idx = estimator_classes.index(class_name)
                row[f"proba_{class_name}"] = float(proba[class_idx])
            oof_rows.append(row)

    fold_df = pd.DataFrame(fold_rows)
    oof_df = pd.DataFrame(oof_rows).sort_values(["fold", "sample_id"]).reset_index(drop=True)
    final_search = GridSearchCV(
        estimator=clone(model_spec.estimator),
        param_grid=model_spec.param_grid,
        scoring=_scoring_dict(),
        refit=config.cv.primary_metric,
        cv=inner_cv,
        n_jobs=1,
        verbose=0,
    )
    final_search.fit(samples, labels, groups=groups)
    return {
        "name": model_spec.name,
        "description": model_spec.description,
        "fold_metrics": fold_df,
        "oof_predictions": oof_df,
        "class_names": class_names,
        "final_estimator": final_search.best_estimator_,
        "final_best_params": final_search.best_params_,
        "final_best_score": float(final_search.best_score_),
        "summary": summarize_model_result(fold_df, oof_df, class_names, config.cv.primary_metric),
    }


def _build_plsda_pipeline(
    config: ProjectConfig,
    derivative_mode: str = "none",
    normalization_override: str | None = None,
    baseline_method_override: str | None = None,
) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                ExperimentalRamanFeatureExtractor(
                    grid=config.grid,
                    preprocessing=config.preprocessing,
                    derivative_mode=derivative_mode,
                    normalization_override=normalization_override,
                    baseline_method_override=baseline_method_override,
                ),
            ),
            ("scale", StandardScaler()),
            ("clf", PLSDAClassifier()),
        ]
    )


def _build_peak_lda_pipeline(config: ProjectConfig) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                PeakFeatureExtractor(
                    grid=config.grid,
                    preprocessing=config.preprocessing,
                    normalization_override="snv",
                ),
            ),
            ("scale", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis()),
        ]
    )


def _build_custom_peak_lda_pipeline(
    config: ProjectConfig,
    fingerprint_peaks: tuple[float, ...],
    high_peaks: tuple[float, ...],
    include_fwhm: bool,
) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                PeakFeatureExtractor(
                    grid=config.grid,
                    preprocessing=config.preprocessing,
                    normalization_override="snv",
                    fingerprint_peaks=fingerprint_peaks,
                    high_peaks=high_peaks,
                    include_fwhm=include_fwhm,
                ),
            ),
            ("scale", StandardScaler()),
            ("clf", LinearDiscriminantAnalysis()),
        ]
    )


def _build_peak_elasticnet_pipeline(config: ProjectConfig) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                PeakFeatureExtractor(
                    grid=config.grid,
                    preprocessing=config.preprocessing,
                    normalization_override="snv",
                ),
            ),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    penalty="elasticnet",
                    solver="saga",
                    max_iter=6000,
                    multi_class="multinomial",
                    random_state=config.seed,
                ),
            ),
        ]
    )


def _build_peak_plsda_stacker(config: ProjectConfig) -> PeakPLSDAStackingClassifier:
    return PeakPLSDAStackingClassifier(
        grid=config.grid,
        preprocessing=config.preprocessing,
        seed=config.seed,
        inner_splits=config.cv.inner_splits,
    )


def build_hypothesis_specs(config: ProjectConfig) -> list[HypothesisSpec]:
    expanded_fingerprint_peaks = (1070.0, 1080.0, 1128.0, 1260.0, 1295.0, 1440.0, 1450.0, 1650.0)
    high_peaks = (2850.0, 2930.0)
    return [
        HypothesisSpec(
            name="reference_plsda",
            description="Reference full-spectrum pipeline: ALS + SG + L2 + PLS-DA.",
            subset="all",
            direct_comparison=True,
            promotion_ready=False,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="reference_plsda",
                estimator=_build_plsda_pipeline(config),
                param_grid=config.plsda_grid,
                description="Reference PLS-DA baseline for hypothesis testing",
            ),
        ),
        HypothesisSpec(
            name="airpls_plsda",
            description="Swap ALS for airPLS in the full-spectrum PLS-DA pipeline.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="airpls_plsda",
                estimator=_build_plsda_pipeline(config, baseline_method_override="airpls"),
                param_grid=config.plsda_grid,
                description="airPLS + PLS-DA",
            ),
        ),
        HypothesisSpec(
            name="snv_plsda",
            description="Use SNV normalization instead of L2 on the full spectrum.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="snv_plsda",
                estimator=_build_plsda_pipeline(config, normalization_override="snv"),
                param_grid=config.plsda_grid,
                description="SNV normalization + PLS-DA",
            ),
        ),
        HypothesisSpec(
            name="first_derivative_plsda",
            description="Use the first Savitzky-Golay derivative as the full feature space.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="first_derivative_plsda",
                estimator=_build_plsda_pipeline(config, derivative_mode="first"),
                param_grid=config.plsda_grid,
                description="First derivative + PLS-DA",
            ),
        ),
        HypothesisSpec(
            name="second_derivative_plsda",
            description="Use the second Savitzky-Golay derivative as the full feature space.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="second_derivative_plsda",
                estimator=_build_plsda_pipeline(config, derivative_mode="second"),
                param_grid=config.plsda_grid,
                description="Second derivative + PLS-DA",
            ),
        ),
        HypothesisSpec(
            name="concat_derivatives_plsda",
            description="Concatenate original spectrum, first derivative, and second derivative.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="concat_derivatives_plsda",
                estimator=_build_plsda_pipeline(config, derivative_mode="concat"),
                param_grid=config.plsda_grid,
                description="Original + first derivative + second derivative + PLS-DA",
            ),
        ),
        HypothesisSpec(
            name="peak_lda",
            description="Handcrafted peak, area, shift, and ratio features with LDA.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="peak_lda",
                estimator=_build_peak_lda_pipeline(config),
                param_grid=[
                    {"clf__solver": ["svd"]},
                    {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto"]},
                    {"clf__solver": ["eigen"], "clf__shrinkage": ["auto"]},
                ],
                description="Peak features + LDA",
            ),
        ),
        HypothesisSpec(
            name="expanded_peak_lda",
            description="Expanded peak feature set with phospholipid/amide bands added where available (1080 and 1260 cm^-1; 785 cm^-1 unavailable in this dataset) and LDA.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="expanded_peak_lda",
                estimator=_build_custom_peak_lda_pipeline(
                    config,
                    fingerprint_peaks=expanded_fingerprint_peaks,
                    high_peaks=high_peaks,
                    include_fwhm=False,
                ),
                param_grid=[
                    {"clf__solver": ["svd"]},
                    {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto"]},
                    {"clf__solver": ["eigen"], "clf__shrinkage": ["auto"]},
                ],
                description="Expanded peak features + LDA",
            ),
        ),
        HypothesisSpec(
            name="expanded_peak_fwhm_lda",
            description="Expanded peak feature set plus FWHM estimates for local conformational broadening, modeled with LDA.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="expanded_peak_fwhm_lda",
                estimator=_build_custom_peak_lda_pipeline(
                    config,
                    fingerprint_peaks=expanded_fingerprint_peaks,
                    high_peaks=high_peaks,
                    include_fwhm=True,
                ),
                param_grid=[
                    {"clf__solver": ["svd"]},
                    {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto"]},
                    {"clf__solver": ["eigen"], "clf__shrinkage": ["auto"]},
                ],
                description="Expanded peak features + FWHM + LDA",
            ),
        ),
        HypothesisSpec(
            name="peak_elasticnet",
            description="Handcrafted peak, area, shift, and ratio features with Elastic Net logistic regression.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="peak_elasticnet",
                estimator=_build_peak_elasticnet_pipeline(config),
                param_grid={
                    "clf__C": [0.1, 1.0, 10.0],
                    "clf__l1_ratio": [0.1, 0.5, 0.9],
                },
                description="Peak features + Elastic Net logistic regression",
            ),
        ),
        HypothesisSpec(
            name="peak_plsda_stack",
            description="Leakage-safe stacking: peak-based LDA probabilities plus full-spectrum PLS-DA probabilities with a multinomial logistic meta-learner.",
            subset="all",
            direct_comparison=True,
            promotion_ready=True,
            cv_overrides=None,
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="peak_plsda_stack",
                estimator=_build_peak_plsda_stacker(config),
                param_grid=[
                    {
                        "pls_n_components": [4, 6, 8],
                        "peak_solver": ["svd"],
                        "meta_C": [0.5, 1.0, 2.0],
                    },
                    {
                        "pls_n_components": [4, 6, 8],
                        "peak_solver": ["lsqr"],
                        "peak_shrinkage": ["auto"],
                        "meta_C": [0.5, 1.0, 2.0],
                    },
                ],
                description="Peak LDA + full-spectrum PLS-DA stacking",
            ),
        ),
        HypothesisSpec(
            name="cortex_reference_plsda",
            description="Reference full-spectrum pipeline restricted to cortex samples only.",
            subset="cortex_only",
            direct_comparison=False,
            promotion_ready=False,
            cv_overrides=(3, 2),
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="cortex_reference_plsda",
                estimator=_build_plsda_pipeline(config),
                param_grid=config.plsda_grid,
                description="Cortex-only reference PLS-DA",
            ),
        ),
        HypothesisSpec(
            name="cortex_first_derivative_plsda",
            description="Cortex-only subset with the first SG derivative as the feature space.",
            subset="cortex_only",
            direct_comparison=False,
            promotion_ready=False,
            cv_overrides=(3, 2),
            evaluation_mode="nested_cv",
            model_spec=ModelSpec(
                name="cortex_first_derivative_plsda",
                estimator=_build_plsda_pipeline(config, derivative_mode="first"),
                param_grid=config.plsda_grid,
                description="Cortex-only first derivative + PLS-DA",
            ),
        ),
        HypothesisSpec(
            name="logo_peak_lda",
            description="LOGO evaluation for peak-based LDA to assess stability across all 12 biological groups; OOF metrics are primary.",
            subset="all",
            direct_comparison=False,
            promotion_ready=False,
            cv_overrides=None,
            evaluation_mode="logo",
            model_spec=ModelSpec(
                name="logo_peak_lda",
                estimator=_build_peak_lda_pipeline(config),
                param_grid=[
                    {"clf__solver": ["svd"]},
                    {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto"]},
                    {"clf__solver": ["eigen"], "clf__shrinkage": ["auto"]},
                ],
                description="LOGO evaluation for peak features + LDA",
            ),
        ),
    ]


def _save_outcome(outcome: HypothesisOutcome, experiment_root: Path) -> None:
    metrics_dir = experiment_root / "fold_metrics"
    predictions_dir = experiment_root / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    outcome.result["fold_metrics"].to_csv(metrics_dir / f"{outcome.spec.name}_fold_metrics.csv", index=False)
    outcome.result["oof_predictions"].to_csv(
        predictions_dir / f"{outcome.spec.name}_oof_predictions.csv",
        index=False,
    )


def _score_soft_voting(
    artifact_root: Path,
    weights: tuple[float, float, float] = (0.4, 0.3, 0.3),
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    model_paths = {
        "plsda": artifact_root / "predictions" / "plsda_oof_predictions.csv",
        "logreg_pca": artifact_root / "predictions" / "logreg_pca_oof_predictions.csv",
        "cnn": artifact_root / "predictions" / "cnn_oof_predictions.csv",
    }
    missing = [name for name, path in model_paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing OOF predictions for soft voting: {missing}")

    frames = {name: pd.read_csv(path) for name, path in model_paths.items()}
    merged = frames["plsda"][["fold", "sample_id", "group_id", "label"]].copy()
    class_columns = sorted(column for column in frames["plsda"].columns if column.startswith("proba_"))
    for (model_name, frame), weight in zip(frames.items(), weights, strict=True):
        selected = frame[["fold", "sample_id", *class_columns]].copy()
        selected.rename(
            columns={column: f"{model_name}_{column}" for column in class_columns},
            inplace=True,
        )
        merged = merged.merge(selected, on=["fold", "sample_id"], how="inner", validate="one_to_one")
        merged[f"{model_name}_weight"] = weight

    for class_column in class_columns:
        weighted_columns = [
            f"{model_name}_{class_column}"
            for model_name in ("plsda", "logreg_pca", "cnn")
        ]
        merged[class_column] = (
            weights[0] * merged[weighted_columns[0]]
            + weights[1] * merged[weighted_columns[1]]
            + weights[2] * merged[weighted_columns[2]]
        )
    merged["prediction"] = merged[class_columns].idxmax(axis=1).str.replace("proba_", "", regex=False)

    class_names = [column.replace("proba_", "") for column in class_columns]
    fold_rows = []
    for fold, frame in merged.groupby("fold", sort=True):
        fold_rows.append(
            {
                "fold": int(fold),
                "balanced_accuracy": float(balanced_accuracy_score(frame["label"], frame["prediction"])),
                "macro_f1": float(f1_score(frame["label"], frame["prediction"], average="macro")),
            }
        )
    fold_df = pd.DataFrame(fold_rows)
    oof_df = merged[
        ["fold", "sample_id", "group_id", "label", "prediction", *class_columns]
    ].sort_values(["fold", "sample_id"]).reset_index(drop=True)
    summary = summarize_model_result(fold_df, oof_df, class_names, primary_metric="balanced_accuracy")
    return fold_df, oof_df, summary


def run_hypothesis_suite(
    samples: list[PairedSample],
    config: ProjectConfig,
    artifact_root: str | Path,
    names: list[str] | None = None,
) -> pd.DataFrame:
    experiment_root = Path(artifact_root) / "experiments"
    experiment_root.mkdir(parents=True, exist_ok=True)
    specs = build_hypothesis_specs(config)
    if names:
        requested = set(names)
        specs = [spec for spec in specs if spec.name in requested]
        missing = sorted(requested - {spec.name for spec in specs})
        if missing:
            raise ValueError(f"Unknown hypothesis names: {missing}")

    outcomes: list[HypothesisOutcome] = []
    for spec in specs:
        subset_samples = _filter_samples(samples, spec.subset)
        labels = np.array([sample.label for sample in subset_samples])
        groups = np.array([sample.group_id for sample in subset_samples])
        n_samples, n_groups, groups_per_label = _subset_summary(subset_samples)
        run_config = _clone_config_with_cv(config, spec.cv_overrides)
        print(
            f"[hypothesis] name={spec.name} subset={spec.subset} samples={n_samples} groups={n_groups}",
            flush=True,
        )
        if spec.evaluation_mode == "nested_cv":
            result = run_nested_cv(
                model_specs=[spec.model_spec],
                samples=subset_samples,
                labels=labels,
                groups=groups,
                config=run_config,
                search_verbose=0,
            )[spec.model_spec.name]
        elif spec.evaluation_mode == "logo":
            result = _run_logo_cv(
                model_spec=spec.model_spec,
                samples=subset_samples,
                labels=labels,
                groups=groups,
                config=run_config,
            )
        else:
            raise ValueError(f"Unsupported evaluation mode: {spec.evaluation_mode}")
        outcome = HypothesisOutcome(
            spec=spec,
            n_samples=n_samples,
            n_groups=n_groups,
            groups_per_label=groups_per_label,
            result=result,
        )
        outcomes.append(outcome)
        _save_outcome(outcome, experiment_root)

    summary_rows = []
    for outcome in outcomes:
        summary = outcome.result["summary"]
        summary_rows.append(
            {
                "experiment": outcome.spec.name,
                "description": outcome.spec.description,
                "subset": outcome.spec.subset,
                "direct_comparison": outcome.spec.direct_comparison,
                "promotion_ready": outcome.spec.promotion_ready,
                "evaluation_mode": outcome.spec.evaluation_mode,
                "n_samples": outcome.n_samples,
                "n_groups": outcome.n_groups,
                "groups_per_label": outcome.groups_per_label,
                "mean_balanced_accuracy": summary["mean_balanced_accuracy"],
                "std_balanced_accuracy": summary["std_balanced_accuracy"],
                "mean_macro_f1": summary["mean_macro_f1"],
                "std_macro_f1": summary["std_macro_f1"],
                "oof_balanced_accuracy": summary["oof_balanced_accuracy"],
                "oof_macro_f1": summary["oof_macro_f1"],
                "final_best_params": outcome.result["final_best_params"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        raise ValueError("No hypothesis results were produced.")

    reference_row = summary_df.loc[summary_df["experiment"] == "reference_plsda"]
    if not reference_row.empty:
        reference_bal = float(reference_row["mean_balanced_accuracy"].iloc[0])
        reference_oof = float(reference_row["oof_balanced_accuracy"].iloc[0])
        summary_df["delta_mean_balanced_accuracy"] = summary_df["mean_balanced_accuracy"] - reference_bal
        summary_df["delta_oof_balanced_accuracy"] = summary_df["oof_balanced_accuracy"] - reference_oof
        summary_df["candidate_for_promotion"] = (
            summary_df["direct_comparison"]
            & summary_df["promotion_ready"]
            & (summary_df["delta_mean_balanced_accuracy"] > 0.01)
            & (summary_df["delta_oof_balanced_accuracy"] >= 0.0)
        )
    else:
        reference_bal = np.nan
        reference_oof = np.nan
        summary_df["delta_mean_balanced_accuracy"] = np.nan
        summary_df["delta_oof_balanced_accuracy"] = np.nan
        summary_df["candidate_for_promotion"] = False

    soft_vote_fold_df = None
    soft_vote_oof_df = None
    soft_vote_summary = None
    include_soft_vote = names is None or "soft_vote_oof" in names
    if include_soft_vote:
        try:
            soft_vote_fold_df, soft_vote_oof_df, soft_vote_summary = _score_soft_voting(Path(artifact_root))
        except FileNotFoundError:
            pass
    if soft_vote_summary is not None and soft_vote_fold_df is not None and soft_vote_oof_df is not None:
        soft_vote_fold_df.to_csv(experiment_root / "fold_metrics" / "soft_vote_oof_fold_metrics.csv", index=False)
        soft_vote_oof_df.to_csv(experiment_root / "predictions" / "soft_vote_oof_predictions.csv", index=False)
        soft_vote_row = {
            "experiment": "soft_vote_oof",
            "description": "Fixed soft voting over cached OOF predictions: 0.4*PLS-DA + 0.3*LogReg+PCA + 0.3*CNN.",
            "subset": "all",
            "direct_comparison": True,
            "promotion_ready": True,
            "evaluation_mode": "oof_ensemble",
            "n_samples": int(soft_vote_oof_df.shape[0]),
            "n_groups": int(soft_vote_oof_df["group_id"].nunique()),
            "groups_per_label": dict(
                (
                    soft_vote_oof_df.groupby("label")["group_id"]
                    .nunique()
                    .sort_index()
                    .astype(int)
                    .items()
                )
            ),
            "mean_balanced_accuracy": soft_vote_summary["mean_balanced_accuracy"],
            "std_balanced_accuracy": soft_vote_summary["std_balanced_accuracy"],
            "mean_macro_f1": soft_vote_summary["mean_macro_f1"],
            "std_macro_f1": soft_vote_summary["std_macro_f1"],
            "oof_balanced_accuracy": soft_vote_summary["oof_balanced_accuracy"],
            "oof_macro_f1": soft_vote_summary["oof_macro_f1"],
            "final_best_params": {"weights": [0.4, 0.3, 0.3]},
        }
        if np.isfinite(reference_bal) and np.isfinite(reference_oof):
            soft_vote_row["delta_mean_balanced_accuracy"] = (
                soft_vote_row["mean_balanced_accuracy"] - reference_bal
            )
            soft_vote_row["delta_oof_balanced_accuracy"] = (
                soft_vote_row["oof_balanced_accuracy"] - reference_oof
            )
            soft_vote_row["candidate_for_promotion"] = (
                soft_vote_row["delta_mean_balanced_accuracy"] > 0.01
                and soft_vote_row["delta_oof_balanced_accuracy"] >= 0.0
            )
        else:
            soft_vote_row["delta_mean_balanced_accuracy"] = np.nan
            soft_vote_row["delta_oof_balanced_accuracy"] = np.nan
            soft_vote_row["candidate_for_promotion"] = False
        summary_df = pd.concat([summary_df, pd.DataFrame([soft_vote_row])], ignore_index=True)

    summary_df.sort_values(
        ["direct_comparison", "mean_balanced_accuracy", "oof_balanced_accuracy"],
        ascending=[False, False, False],
        inplace=True,
    )
    summary_df.reset_index(drop=True, inplace=True)
    summary_df.to_csv(experiment_root / "hypothesis_summary.csv", index=False)
    _write_hypothesis_report(summary_df, experiment_root)
    return summary_df


def _write_hypothesis_report(summary_df: pd.DataFrame, experiment_root: Path) -> None:
    direct = summary_df[summary_df["direct_comparison"]].copy()
    subset = summary_df[~summary_df["direct_comparison"]].copy()
    promote = summary_df[summary_df["candidate_for_promotion"]].copy()
    lines = [
        "# Hypothesis benchmark report",
        "",
        "## Directly comparable experiments",
    ]
    for _, row in direct.iterrows():
        lines.extend(
            [
                f"### {row['experiment']}",
                f"- Description: {row['description']}",
                f"- Mean balanced accuracy: {row['mean_balanced_accuracy']:.4f} ± {row['std_balanced_accuracy']:.4f}",
                f"- OOF balanced accuracy: {row['oof_balanced_accuracy']:.4f}",
                f"- Mean macro-F1: {row['mean_macro_f1']:.4f} ± {row['std_macro_f1']:.4f}",
                f"- OOF macro-F1: {row['oof_macro_f1']:.4f}",
                f"- Delta vs reference (mean bal. acc.): {row['delta_mean_balanced_accuracy']:.4f}",
                f"- Delta vs reference (OOF bal. acc.): {row['delta_oof_balanced_accuracy']:.4f}",
                f"- Candidate for promotion: {bool(row['candidate_for_promotion'])}",
                "",
            ]
        )

    lines.append("## Subset experiments")
    if subset.empty:
        lines.append("- No subset-specific experiments were executed.")
    else:
        for _, row in subset.iterrows():
            lines.extend(
                [
                    f"### {row['experiment']}",
                    f"- Description: {row['description']}",
                    f"- Subset: {row['subset']}",
                    f"- Evaluation mode: {row['evaluation_mode']}",
                    f"- Samples / groups: {int(row['n_samples'])} / {int(row['n_groups'])}",
                    f"- Groups per label: {row['groups_per_label']}",
                    f"- Mean balanced accuracy: {row['mean_balanced_accuracy']:.4f} ± {row['std_balanced_accuracy']:.4f}",
                    f"- OOF balanced accuracy: {row['oof_balanced_accuracy']:.4f}",
                    "",
                ]
            )

    lines.append("## Promotion candidates")
    if promote.empty:
        lines.append("- No directly comparable hypothesis cleared the current promotion threshold.")
    else:
        for _, row in promote.iterrows():
            lines.append(
                f"- {row['experiment']}: mean bal. acc. {row['mean_balanced_accuracy']:.4f} ({row['delta_mean_balanced_accuracy']:+.4f} vs ref), OOF bal. acc. {row['oof_balanced_accuracy']:.4f}"
            )
    with (experiment_root / "hypothesis_report.md").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def load_cached_samples(config: ProjectConfig, project_root: str | Path) -> list[PairedSample]:
    cache_path = Path(project_root) / config.artifact_dir / "data" / "dataset_cache.joblib"
    if cache_path.exists():
        cached = joblib.load(cache_path)
        samples = cached["samples"]
        manifest = cached.get("manifest")
        valid_labels = {"control", "endo", "exo"}
        if (
            samples
            and hasattr(samples[0], "brain_region")
            and manifest is not None
            and "brain_region" in manifest.columns
            and set(manifest["label"].unique()).issubset(valid_labels)
        ):
            return samples
    samples, manifest, qc_summary = build_dataset(
        Path(project_root) / config.data_dir,
        aggregation=config.preprocessing.aggregation,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"samples": samples, "manifest": manifest, "qc_summary": qc_summary},
        cache_path,
    )
    return samples
