from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from .config import ProjectConfig
from .models import ModelSpec


def make_cv_splitters(config: ProjectConfig) -> tuple[StratifiedGroupKFold, StratifiedGroupKFold]:
    outer = StratifiedGroupKFold(
        n_splits=config.cv.outer_splits,
        shuffle=True,
        random_state=config.seed,
    )
    inner = StratifiedGroupKFold(
        n_splits=config.cv.inner_splits,
        shuffle=True,
        random_state=config.seed + 1,
    )
    return outer, inner


def _select_samples(samples: list[Any], indices: np.ndarray) -> list[Any]:
    return [samples[int(idx)] for idx in indices]


def _sample_metadata(sample: Any) -> dict[str, Any]:
    return {
        "sample_id": getattr(sample, "sample_id", None),
        "pair_sample_id": getattr(sample, "pair_sample_id", getattr(sample, "sample_id", None)),
        "group_id": getattr(sample, "group_id", None),
        "record_id": getattr(sample, "record_id", None),
        "brain_region": getattr(sample, "brain_region", None),
        "center": getattr(sample, "center", None),
    }


def _scoring() -> dict:
    return {
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
    }


def _compute_fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=class_names,
        zero_division=0,
    )
    metrics = {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
    for class_name, cls_precision, cls_recall, cls_f1, cls_support in zip(
        class_names, precision, recall, f1, support, strict=True
    ):
        metrics[f"{class_name}_precision"] = float(cls_precision)
        metrics[f"{class_name}_recall"] = float(cls_recall)
        metrics[f"{class_name}_f1"] = float(cls_f1)
        metrics[f"{class_name}_support"] = int(cls_support)
    return metrics


def run_nested_cv(
    model_specs: list[ModelSpec],
    samples: list[Any],
    labels: np.ndarray,
    groups: np.ndarray,
    config: ProjectConfig,
    search_verbose: int = 0,
) -> dict[str, dict]:
    sample_array = np.asarray(samples, dtype=object)
    outer_cv, inner_cv = make_cv_splitters(config)
    split_list = list(outer_cv.split(np.zeros(len(sample_array)), labels, groups))
    class_names = sorted(np.unique(labels).tolist())
    results: dict[str, dict] = {}

    for spec in model_specs:
        print(f"[classical] model={spec.name} started", flush=True)
        fold_rows: list[dict] = []
        oof_rows: list[dict] = []
        fold_estimators: list = []
        fold_importance_meta: list[dict] = []
        for fold_idx, (train_idx, test_idx) in enumerate(split_list, start=1):
            print(f"[classical] model={spec.name} fold={fold_idx}/{len(split_list)}", flush=True)
            train_samples = sample_array[train_idx]
            test_samples = sample_array[test_idx]
            y_train = labels[train_idx]
            y_test = labels[test_idx]
            groups_train = groups[train_idx]
            search = GridSearchCV(
                estimator=clone(spec.estimator),
                param_grid=spec.param_grid,
                scoring=_scoring(),
                refit=config.cv.primary_metric,
                cv=inner_cv,
                n_jobs=1,
                verbose=search_verbose,
            )
            search.fit(train_samples, y_train, groups=groups_train)
            estimator = search.best_estimator_
            y_pred = estimator.predict(test_samples)
            probabilities = estimator.predict_proba(test_samples)
            metrics = _compute_fold_metrics(y_test, y_pred, class_names)
            metrics["fold"] = fold_idx
            metrics["best_params"] = search.best_params_
            metrics["best_inner_score"] = float(search.best_score_)
            fold_rows.append(metrics)
            fold_estimators.append(estimator)
            fold_importance_meta.append(
                {
                    "fold": fold_idx,
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                    "best_params": search.best_params_,
                }
            )
            print(
                f"[classical] model={spec.name} fold={fold_idx} "
                f"balanced_accuracy={metrics['balanced_accuracy']:.4f} "
                f"macro_f1={metrics['macro_f1']:.4f}",
                flush=True,
            )
            for sample, truth, pred, proba in zip(test_samples, y_test, y_pred, probabilities, strict=True):
                row = {
                    "model": spec.name,
                    "fold": fold_idx,
                    "label": truth,
                    "prediction": pred,
                }
                row.update(_sample_metadata(sample))
                for class_name, score in zip(class_names, proba, strict=True):
                    row[f"proba_{class_name}"] = float(score)
                oof_rows.append(row)

        oof_df = pd.DataFrame(oof_rows).sort_values(["fold", "sample_id"]).reset_index(drop=True)
        fold_df = pd.DataFrame(fold_rows)
        oof_report = classification_report(
            oof_df["label"],
            oof_df["prediction"],
            labels=class_names,
            output_dict=True,
            zero_division=0,
        )
        final_search = GridSearchCV(
            estimator=clone(spec.estimator),
            param_grid=spec.param_grid,
            scoring=_scoring(),
            refit=config.cv.primary_metric,
            cv=inner_cv,
            n_jobs=1,
            verbose=search_verbose,
        )
        final_search.fit(sample_array, labels, groups=groups)
        final_estimator = final_search.best_estimator_
        print(
            f"[classical] model={spec.name} completed "
            f"mean_balanced_accuracy={fold_df['balanced_accuracy'].mean():.4f} "
            f"mean_macro_f1={fold_df['macro_f1'].mean():.4f}",
            flush=True,
        )
        results[spec.name] = {
            "name": spec.name,
            "description": spec.description,
            "fold_metrics": fold_df,
            "oof_predictions": oof_df,
            "oof_report": oof_report,
            "confusion_matrix": confusion_matrix(
                oof_df["label"],
                oof_df["prediction"],
                labels=class_names,
            ),
            "class_names": class_names,
            "fold_estimators": fold_estimators,
            "fold_meta": fold_importance_meta,
            "final_estimator": final_estimator,
            "final_best_params": final_search.best_params_,
            "final_best_score": float(final_search.best_score_),
            "summary": summarize_model_result(fold_df, oof_df, class_names, config.cv.primary_metric),
        }
    return results


def summarize_model_result(
    fold_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    class_names: list[str],
    primary_metric: str,
) -> dict:
    summary = {
        "primary_metric": primary_metric,
        "mean_balanced_accuracy": float(fold_df["balanced_accuracy"].mean()),
        "std_balanced_accuracy": float(fold_df["balanced_accuracy"].std(ddof=0)),
        "mean_macro_f1": float(fold_df["macro_f1"].mean()),
        "std_macro_f1": float(fold_df["macro_f1"].std(ddof=0)),
        "oof_balanced_accuracy": float(
            balanced_accuracy_score(oof_df["label"], oof_df["prediction"])
        ),
        "oof_macro_f1": float(f1_score(oof_df["label"], oof_df["prediction"], average="macro")),
    }
    per_class = defaultdict(dict)
    report = classification_report(
        oof_df["label"],
        oof_df["prediction"],
        labels=class_names,
        output_dict=True,
        zero_division=0,
    )
    for class_name in class_names:
        per_class[class_name]["precision"] = float(report[class_name]["precision"])
        per_class[class_name]["recall"] = float(report[class_name]["recall"])
        per_class[class_name]["f1"] = float(report[class_name]["f1-score"])
        per_class[class_name]["support"] = int(report[class_name]["support"])
    summary["per_class"] = dict(per_class)
    return summary


def choose_best_model(results: dict[str, dict], primary_metric: str) -> str:
    metric_key = "mean_balanced_accuracy" if primary_metric == "balanced_accuracy" else "mean_macro_f1"
    ranked = sorted(
        results.items(),
        key=lambda item: item[1]["summary"][metric_key],
        reverse=True,
    )
    return ranked[0][0]


def fuse_center_predictions(best_results_by_center: dict[str, dict]) -> pd.DataFrame:
    if not best_results_by_center:
        return pd.DataFrame()
    probability_columns = sorted(
        {
            column
            for result in best_results_by_center.values()
            for column in result["oof_predictions"].columns
            if column.startswith("proba_")
        }
    )
    rows: dict[str, dict[str, Any]] = {}
    for center, result in best_results_by_center.items():
        for row in result["oof_predictions"].to_dict(orient="records"):
            pair_sample_id = row["pair_sample_id"]
            current = rows.setdefault(
                pair_sample_id,
                {
                    "pair_sample_id": pair_sample_id,
                    "group_id": row.get("group_id"),
                    "record_id": row.get("record_id"),
                    "brain_region": row.get("brain_region"),
                    "label": row["label"],
                    "fold": row.get("fold"),
                    "center_count": 0,
                    "votes": [],
                    **{column: 0.0 for column in probability_columns},
                },
            )
            current["center_count"] += 1
            for column in probability_columns:
                current[column] += float(row[column])
            current["votes"].append(str(row["prediction"]))
            current.setdefault("centers", []).append(center)
    fused_rows = []
    for row in rows.values():
        center_count = max(1, int(row["center_count"]))
        fused = {
            "sample_id": row["pair_sample_id"],
            "group_id": row["group_id"],
            "record_id": row["record_id"],
            "brain_region": row["brain_region"],
            "label": row["label"],
            "fold": row["fold"],
            "centers_used": ",".join(sorted(row["centers"])),
            "center_count": center_count,
        }
        for column in probability_columns:
            fused[column] = row[column] / center_count
        vote_counts = Counter(row["votes"])
        top_count = max(vote_counts.values())
        tied_classes = sorted(class_name for class_name, count in vote_counts.items() if count == top_count)
        if len(tied_classes) == 1:
            fused["prediction"] = tied_classes[0]
        else:
            fused["prediction"] = max(
                tied_classes,
                key=lambda class_name: float(fused[f"proba_{class_name}"]),
            )
        fused_rows.append(fused)
    return pd.DataFrame(fused_rows).sort_values("sample_id").reset_index(drop=True)


def summarize_prediction_frame(predictions: pd.DataFrame, primary_metric: str) -> dict:
    class_names = sorted(predictions["label"].unique().tolist())
    summary = summarize_model_result(
        fold_df=pd.DataFrame(
            [
                {
                    "balanced_accuracy": balanced_accuracy_score(frame["label"], frame["prediction"]),
                    "macro_f1": f1_score(frame["label"], frame["prediction"], average="macro"),
                }
                for _, frame in predictions.groupby("fold", sort=True)
            ]
        ),
        oof_df=predictions,
        class_names=class_names,
        primary_metric=primary_metric,
    )
    summary["confusion_matrix"] = confusion_matrix(
        predictions["label"],
        predictions["prediction"],
        labels=class_names,
    ).tolist()
    summary["class_names"] = class_names
    return summary


def summarize_by_brain_region(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for brain_region, frame in predictions.groupby("brain_region", sort=True):
        rows.append(
            {
                "brain_region": brain_region,
                "n_samples": int(frame.shape[0]),
                "n_groups": int(frame["group_id"].nunique()),
                "balanced_accuracy": float(balanced_accuracy_score(frame["label"], frame["prediction"])),
                "macro_f1": float(f1_score(frame["label"], frame["prediction"], average="macro")),
            }
        )
    return pd.DataFrame(rows).sort_values("brain_region").reset_index(drop=True)


def summarize_region_subset(predictions: pd.DataFrame, brain_regions: set[str], label: str) -> pd.DataFrame:
    subset = predictions[predictions["brain_region"].isin(brain_regions)].copy()
    if subset.empty:
        return pd.DataFrame(
            [{"subset": label, "n_samples": 0, "n_groups": 0, "balanced_accuracy": np.nan, "macro_f1": np.nan}]
        )
    return pd.DataFrame(
        [
            {
                "subset": label,
                "n_samples": int(subset.shape[0]),
                "n_groups": int(subset["group_id"].nunique()),
                "balanced_accuracy": float(balanced_accuracy_score(subset["label"], subset["prediction"])),
                "macro_f1": float(f1_score(subset["label"], subset["prediction"], average="macro")),
            }
        ]
    )
