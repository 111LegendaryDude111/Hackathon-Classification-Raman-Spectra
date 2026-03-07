from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC

from .config import ProjectConfig
from .data import PairedSample, explode_center_samples
from .preprocessing import (
    CenterMetadataFeatureExtractor,
    CenterMetadataPeakFeatureExtractor,
    CenterPeakFeatureExtractor,
    CenterRamanFeatureExtractor,
    PeakFeatureExtractor,
    RamanFeatureExtractor,
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Pipeline
    param_grid: list[dict] | dict
    description: str


class PLSDAClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_components: int = 4) -> None:
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSDAClassifier":
        self.label_encoder_ = LabelEncoder().fit(y)
        y_encoded = self.label_encoder_.transform(y)
        self.classes_ = self.label_encoder_.classes_
        y_onehot = np.eye(len(self.classes_), dtype=np.float64)[y_encoded]
        max_components = max(1, min(self.n_components, X.shape[0] - 1, X.shape[1]))
        self.model_ = PLSRegression(n_components=max_components, scale=False)
        self.model_.fit(X, y_onehot)
        self.n_components_ = max_components
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        scores = self.model_.predict(X)
        if scores.ndim == 1:
            scores = scores[:, None]
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        indices = np.argmax(scores, axis=1)
        return self.label_encoder_.inverse_transform(indices)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        denom = exp_scores.sum(axis=1, keepdims=True)
        denom[denom == 0.0] = 1.0
        return exp_scores / denom

    def vip_scores(self) -> np.ndarray:
        t = self.model_.x_scores_
        w = self.model_.x_weights_
        q = self.model_.y_loadings_
        p = w.shape[0]
        components = w.shape[1]
        s = np.sum(t**2, axis=0) * np.sum(q**2, axis=0)
        total_s = np.sum(s)
        if total_s <= 0.0:
            return np.zeros(p, dtype=np.float32)
        vip = np.zeros(p, dtype=np.float64)
        norms = np.linalg.norm(w, axis=0)
        for feature_idx in range(p):
            weight = np.array(
                [
                    (w[feature_idx, comp] / norms[comp]) ** 2
                    if norms[comp] > 0.0
                    else 0.0
                    for comp in range(components)
                ]
            )
            vip[feature_idx] = np.sqrt(p * np.dot(s, weight) / total_s)
        return vip.astype(np.float32)


class CenterLateFusionClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        estimators_by_center: dict[str, Pipeline],
        supported_brain_regions: tuple[str, ...] | None = None,
    ) -> None:
        self.estimators_by_center = estimators_by_center
        self.supported_brain_regions = supported_brain_regions
        class_names = sorted(
            {
                class_name
                for estimator in estimators_by_center.values()
                for class_name in estimator.classes_
            }
        )
        self.classes_ = np.array(class_names, dtype=object)

    def fit(self, X, y=None):  # pragma: no cover - wrapper is created from fitted estimators.
        return self

    def _collect_center_outputs(self, X: list[PairedSample]) -> tuple[np.ndarray, list[list[str]]]:
        paired_samples = list(X)
        if self.supported_brain_regions is not None:
            allowed = set(self.supported_brain_regions)
            unsupported = sorted({sample.brain_region for sample in paired_samples if sample.brain_region not in allowed})
            if unsupported:
                raise ValueError(
                    f"Received unsupported brain regions for this model bundle: {unsupported}. "
                    f"Allowed regions: {sorted(allowed)}"
                )
        pair_index = {sample.sample_id: idx for idx, sample in enumerate(paired_samples)}
        probabilities = np.zeros((len(paired_samples), self.classes_.shape[0]), dtype=np.float32)
        counts = np.zeros(len(paired_samples), dtype=np.float32)
        votes: list[list[str]] = [[] for _ in paired_samples]
        center_samples = explode_center_samples(paired_samples)
        class_to_index = {class_name: idx for idx, class_name in enumerate(self.classes_)}

        for center, estimator in self.estimators_by_center.items():
            subset = [sample for sample in center_samples if sample.center == center]
            if not subset:
                continue
            center_probs = estimator.predict_proba(subset)
            center_preds = estimator.predict(subset)
            aligned = np.zeros((len(subset), self.classes_.shape[0]), dtype=np.float32)
            for source_idx, class_name in enumerate(estimator.classes_):
                aligned[:, class_to_index[class_name]] = center_probs[:, source_idx]
            for row_idx, sample in enumerate(subset):
                pair_idx = pair_index[sample.pair_sample_id]
                probabilities[pair_idx] += aligned[row_idx]
                counts[pair_idx] += 1.0
                votes[pair_idx].append(str(center_preds[row_idx]))

        counts[counts == 0.0] = 1.0
        return probabilities / counts[:, None], votes

    def predict_proba(self, X: list[PairedSample]) -> np.ndarray:
        probabilities, _ = self._collect_center_outputs(X)
        return probabilities

    def predict(self, X: list[PairedSample]) -> np.ndarray:
        probabilities, votes = self._collect_center_outputs(X)
        predictions: list[str] = []
        class_to_index = {class_name: idx for idx, class_name in enumerate(self.classes_)}
        for row_idx, row_votes in enumerate(votes):
            if not row_votes:
                predictions.append(str(self.classes_[int(np.argmax(probabilities[row_idx]))]))
                continue
            counts = Counter(row_votes)
            top_count = max(counts.values())
            top_classes = sorted(class_name for class_name, count in counts.items() if count == top_count)
            if len(top_classes) == 1:
                predictions.append(top_classes[0])
                continue
            best_class = max(
                top_classes,
                key=lambda class_name: float(probabilities[row_idx, class_to_index[class_name]]),
            )
            predictions.append(best_class)
        return np.asarray(predictions, dtype=object)


def build_preprocessor(
    config: ProjectConfig,
    center: str | None = None,
    include_brain_region: bool = False,
) -> BaseEstimator:
    if center is None:
        return RamanFeatureExtractor(grid=config.grid, preprocessing=config.preprocessing)
    base = CenterRamanFeatureExtractor(
        grid=config.grid,
        preprocessing=config.preprocessing,
        center=center,
    )
    if include_brain_region:
        return CenterMetadataFeatureExtractor(base)
    return base


def _center_peak_spec(center: str) -> tuple[tuple[float, ...], tuple[tuple[float, float, str], ...]]:
    if center == "1500":
        return (
            (1070.0, 1080.0, 1128.0, 1260.0, 1295.0, 1440.0, 1450.0, 1650.0),
            (
                (1295.0, 1440.0, "lipid_order"),
                (1650.0, 1440.0, "amide_vs_ch"),
                (1128.0, 1070.0, "phospholipid_balance"),
            ),
        )
    if center == "2900":
        return (
            (2850.0, 2930.0),
            (
                (2930.0, 2850.0, "ch3_ch2_ratio"),
            ),
        )
    raise ValueError(f"Unsupported center: {center}")


def _scientific_prior_peak_spec(center: str) -> tuple[tuple[float, ...], tuple[tuple[float, float, str], ...]]:
    if center == "1500":
        return (
            (1062.0, 1128.0, 1294.0, 1420.0, 1440.0),
            (
                (1294.0, 1440.0, "lipid_order"),
                (1128.0, 1062.0, "phospholipid_balance"),
                (1420.0, 1440.0, "ch_band_shape"),
            ),
        )
    if center == "2900":
        return (
            (2846.0, 2880.0, 2935.0),
            (
                (2935.0, 2846.0, "ch3_ch2_ratio"),
                (2880.0, 2846.0, "ch_band_shape"),
                (2935.0, 2880.0, "asymmetry_ratio"),
            ),
        )
    raise ValueError(f"Unsupported center: {center}")


def build_peak_fwhm_preprocessor(
    config: ProjectConfig,
    center: str | None = None,
    include_brain_region: bool = False,
) -> BaseEstimator:
    if center is None:
        return PeakFeatureExtractor(
            grid=config.grid,
            preprocessing=config.preprocessing,
            normalization_override="snv",
            fingerprint_peaks=(1070.0, 1080.0, 1128.0, 1260.0, 1295.0, 1440.0, 1450.0, 1650.0),
            high_peaks=(2850.0, 2930.0),
            include_fwhm=True,
        )
    peaks, ratio_pairs = _center_peak_spec(center)
    base = CenterPeakFeatureExtractor(
        grid=config.grid,
        preprocessing=config.preprocessing,
        center=center,
        normalization_override="snv",
        peaks=peaks,
        include_fwhm=True,
        ratio_pairs=ratio_pairs,
    )
    if include_brain_region:
        return CenterMetadataPeakFeatureExtractor(base)
    return base


def build_scientific_peak_preprocessor(
    config: ProjectConfig,
    center: str,
    include_brain_region: bool = False,
) -> BaseEstimator:
    peaks, ratio_pairs = _scientific_prior_peak_spec(center)
    base = CenterPeakFeatureExtractor(
        grid=config.grid,
        preprocessing=config.preprocessing,
        center=center,
        normalization_override="snv",
        peaks=peaks,
        include_fwhm=True,
        ratio_pairs=ratio_pairs,
        window_cm1=8.0,
    )
    if include_brain_region:
        return CenterMetadataPeakFeatureExtractor(base)
    return base


def build_raw_svm_model_spec(
    config: ProjectConfig,
    center: str,
    include_brain_region: bool = False,
    name: str = "raw_svm",
    description: str = "Recommended baseline A: raw spectrum + StandardScaler + SVM RBF search",
) -> ModelSpec:
    return ModelSpec(
        name=name,
        estimator=Pipeline(
            [
                ("preprocess", build_preprocessor(config, center=center, include_brain_region=include_brain_region)),
                ("scale", StandardScaler()),
                (
                    "clf",
                    SVC(
                        class_weight="balanced",
                        probability=True,
                        random_state=config.seed,
                    ),
                ),
            ]
        ),
        param_grid=config.svm_grid,
        description=description,
    )


def build_scientific_peak_model_specs(
    config: ProjectConfig,
    center: str,
    include_brain_region: bool = False,
) -> list[ModelSpec]:
    preprocessor = build_scientific_peak_preprocessor(
        config,
        center=center,
        include_brain_region=include_brain_region,
    )
    return [
        ModelSpec(
            name="scientific_peak_logreg",
            estimator=Pipeline(
                [
                    ("preprocess", preprocessor),
                    ("scale", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=4000,
                            random_state=config.seed,
                        ),
                    ),
                ]
            ),
            param_grid={"clf__C": config.logreg_grid["clf__C"]},
            description="Recommended baseline B: presentation-prior peak features + logistic regression",
        ),
        ModelSpec(
            name="scientific_peak_svm",
            estimator=Pipeline(
                [
                    (
                        "preprocess",
                        build_scientific_peak_preprocessor(
                            config,
                            center=center,
                            include_brain_region=include_brain_region,
                        ),
                    ),
                    ("scale", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            class_weight="balanced",
                            probability=True,
                            random_state=config.seed,
                        ),
                    ),
                ]
            ),
            param_grid=config.svm_grid,
            description="Recommended baseline B: presentation-prior peak features + SVM",
        ),
    ]


def build_raw_peak_hybrid_svm_model_spec(
    config: ProjectConfig,
    center: str,
    include_brain_region: bool = False,
    param_grid: list[dict] | None = None,
    name: str = "raw_peak_hybrid_svm",
    description: str = "Deployment hypothesis: concatenated raw-spectrum and scientific-prior peak features + SVM",
) -> ModelSpec:
    return ModelSpec(
        name=name,
        estimator=Pipeline(
            [
                (
                    "preprocess",
                    FeatureUnion(
                        [
                            (
                                "raw",
                                build_preprocessor(
                                    config,
                                    center=center,
                                    include_brain_region=include_brain_region,
                                ),
                            ),
                            (
                                "peak",
                                build_scientific_peak_preprocessor(
                                    config,
                                    center=center,
                                    include_brain_region=include_brain_region,
                                ),
                            ),
                        ]
                    ),
                ),
                ("scale", StandardScaler()),
                (
                    "clf",
                    SVC(
                        class_weight="balanced",
                        probability=True,
                        random_state=config.seed,
                    ),
                ),
            ]
        ),
        param_grid=param_grid or config.svm_grid,
        description=description,
    )


def build_classical_model_specs(
    config: ProjectConfig,
    center: str | None = None,
    include_brain_region: bool = False,
) -> list[ModelSpec]:
    preprocessor = build_preprocessor(config, center=center, include_brain_region=include_brain_region)
    return [
        ModelSpec(
            name="logreg_pca",
            estimator=Pipeline(
                [
                    ("preprocess", preprocessor),
                    ("scale", StandardScaler()),
                    ("pca", PCA(random_state=config.seed)),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=4000,
                            random_state=config.seed,
                        ),
                    ),
                ]
            ),
            param_grid=config.logreg_grid,
            description="Sanity check: PCA + multinomial logistic regression",
        ),
        ModelSpec(
            name="svm",
            estimator=Pipeline(
                [
                    ("preprocess", build_preprocessor(config, center=center, include_brain_region=include_brain_region)),
                    ("scale", StandardScaler()),
                    (
                        "clf",
                        SVC(
                            class_weight="balanced",
                            probability=True,
                            random_state=config.seed,
                        ),
                    ),
                ]
            ),
            param_grid=config.svm_grid,
            description="Strong baseline: multi-class SVM with kernel search",
        ),
        ModelSpec(
            name="rf_pca",
            estimator=Pipeline(
                [
                    ("preprocess", build_preprocessor(config, center=center, include_brain_region=include_brain_region)),
                    ("scale", StandardScaler()),
                    ("pca", PCA(random_state=config.seed)),
                    (
                        "clf",
                        RandomForestClassifier(
                            class_weight="balanced",
                            n_jobs=1,
                            random_state=config.seed,
                        ),
                    ),
                ]
            ),
            param_grid=config.rf_grid,
            description="Tree baseline: Random Forest on PCA-compressed center-specific features",
        ),
        ModelSpec(
            name="plsda",
            estimator=Pipeline(
                [
                    ("preprocess", build_preprocessor(config, center=center, include_brain_region=include_brain_region)),
                    ("scale", StandardScaler()),
                    ("clf", PLSDAClassifier()),
                ]
            ),
            param_grid=config.plsda_grid,
            description="Chemometric baseline: PLS-DA",
        ),
        ModelSpec(
            name="expanded_peak_fwhm_lda",
            estimator=Pipeline(
                [
                    (
                        "preprocess",
                        build_peak_fwhm_preprocessor(
                            config,
                            center=center,
                            include_brain_region=include_brain_region,
                        ),
                    ),
                    ("scale", StandardScaler()),
                    ("clf", LinearDiscriminantAnalysis()),
                ]
            ),
            param_grid=[
                {"clf__solver": ["svd"]},
                {"clf__solver": ["lsqr"], "clf__shrinkage": ["auto"]},
                {"clf__solver": ["eigen"], "clf__shrinkage": ["auto"]},
            ],
            description="Peak/FWHM feature model: center-specific peak set with LDA",
        ),
    ]


def build_linear_svm_interpreter(
    config: ProjectConfig,
    center: str | None = None,
    include_brain_region: bool = False,
    c_value: float = 1.0,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(config, center=center, include_brain_region=include_brain_region)),
            ("scale", StandardScaler()),
            (
                "clf",
                LinearSVC(
                    C=c_value,
                    class_weight="balanced",
                    random_state=config.seed,
                ),
            ),
        ]
    )
