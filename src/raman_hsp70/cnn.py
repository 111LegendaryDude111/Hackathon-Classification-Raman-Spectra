from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import CNNConfig, ProjectConfig
from .data import PairedSample
from .models import build_preprocessor


@dataclass
class CNNFoldArtifact:
    y_true: np.ndarray
    y_pred: np.ndarray
    probabilities: np.ndarray
    balanced_accuracy: float
    macro_f1: float
    saliency: np.ndarray
    history: list[dict]


@dataclass(frozen=True)
class PreparedBlocks:
    x_train: np.ndarray
    x_val: np.ndarray
    x_full: np.ndarray
    x_test: np.ndarray | None
    scaler: StandardScaler
    feature_wavenumbers: np.ndarray
    feature_regions: np.ndarray


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _class_weight_tensor(targets: np.ndarray, n_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(targets.astype(np.int64), minlength=n_classes).astype(np.float32)
    weights = np.zeros(n_classes, dtype=np.float32)
    nonzero = counts > 0
    if np.any(nonzero):
        weights[nonzero] = counts.sum() / (n_classes * counts[nonzero])
    else:
        weights[:] = 1.0
    return torch.from_numpy(weights).to(device)


def _build_region_slices(feature_regions: np.ndarray) -> list[slice]:
    if feature_regions.size == 0:
        return []
    slices: list[slice] = []
    start = 0
    current = feature_regions[0]
    for index in range(1, len(feature_regions)):
        if feature_regions[index] != current:
            slices.append(slice(start, index))
            start = index
            current = feature_regions[index]
    slices.append(slice(start, len(feature_regions)))
    return slices


class SpectrumAugmenter:
    def __init__(self, config: CNNConfig.AugmentationConfig, region_slices: list[slice]) -> None:
        self.config = config
        self.region_slices = region_slices

    def __call__(self, spectrum: np.ndarray, peer_spectrum: np.ndarray | None = None) -> np.ndarray:
        augmented = spectrum.astype(np.float32, copy=True)
        if not self.config.enabled:
            return augmented
        if peer_spectrum is not None and np.random.random() < self.config.same_class_mixup_prob:
            lam = float(np.random.beta(self.config.same_class_mixup_alpha, self.config.same_class_mixup_alpha))
            augmented = (lam * augmented + (1.0 - lam) * peer_spectrum).astype(np.float32)
        for region_slice in self.region_slices:
            segment = augmented[region_slice]
            segment = self._apply_shift(segment)
            segment = self._apply_baseline_perturbation(segment)
            augmented[region_slice] = segment
        augmented = self._apply_noise(augmented)
        return augmented.astype(np.float32)

    def _apply_shift(self, segment: np.ndarray) -> np.ndarray:
        if self.config.shift_max_bins <= 0:
            return segment
        shift = int(np.random.randint(-self.config.shift_max_bins, self.config.shift_max_bins + 1))
        if shift == 0:
            return segment
        shifted = np.empty_like(segment)
        if shift > 0:
            shifted[:shift] = segment[0]
            shifted[shift:] = segment[:-shift]
            return shifted
        offset = abs(shift)
        shifted[-offset:] = segment[-1]
        shifted[:-offset] = segment[offset:]
        return shifted

    def _apply_baseline_perturbation(self, segment: np.ndarray) -> np.ndarray:
        if self.config.baseline_max_scale <= 0.0 or self.config.baseline_order <= 0:
            return segment
        x_axis = np.linspace(-1.0, 1.0, num=segment.shape[0], dtype=np.float32)
        drift = np.zeros_like(segment, dtype=np.float32)
        for order in range(1, self.config.baseline_order + 1):
            drift += float(np.random.normal(loc=0.0, scale=1.0)) * (x_axis**order)
        drift -= float(drift.mean())
        drift_std = float(drift.std())
        if drift_std <= 1e-8:
            return segment
        drift /= drift_std
        scale = float(np.random.uniform(0.0, self.config.baseline_max_scale)) * max(float(segment.std()), 1e-6)
        return segment + drift * scale

    def _apply_noise(self, spectrum: np.ndarray) -> np.ndarray:
        if self.config.noise_std <= 0.0:
            return spectrum
        scale = self.config.noise_std * max(float(spectrum.std()), 1e-6)
        noise = np.random.normal(loc=0.0, scale=scale, size=spectrum.shape).astype(np.float32)
        return spectrum + noise


class SpectrumDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        augmenter: SpectrumAugmenter | None = None,
    ) -> None:
        self.features = features.astype(np.float32)
        self.targets = targets.astype(np.int64)
        self.augmenter = augmenter
        self.class_to_indices = {
            int(class_id): np.flatnonzero(self.targets == class_id)
            for class_id in np.unique(self.targets)
        }

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        feature = self.features[index]
        target = int(self.targets[index])
        if self.augmenter is not None:
            peer = self._sample_same_class_peer(index, target)
            feature = self.augmenter(feature, peer_spectrum=peer)
        return (
            torch.from_numpy(feature[None, :]),
            torch.tensor(target, dtype=torch.int64),
        )

    def _sample_same_class_peer(self, index: int, target: int) -> np.ndarray | None:
        peer_candidates = self.class_to_indices[target]
        if peer_candidates.size <= 1:
            return None
        chosen = int(np.random.choice(peer_candidates))
        if chosen == index:
            alternatives = peer_candidates[peer_candidates != index]
            if alternatives.size == 0:
                return None
            chosen = int(np.random.choice(alternatives))
        return self.features[chosen]


class RamanCNN(nn.Module):
    def __init__(self, input_length: int, channels: list[int], kernel_sizes: list[int], dropout: float, n_classes: int) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = 1
        for out_channels, kernel_size in zip(channels, kernel_sizes, strict=True):
            padding = kernel_size // 2
            blocks.extend(
                [
                    nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
                    nn.BatchNorm1d(out_channels),
                    nn.GELU(),
                    nn.MaxPool1d(kernel_size=2),
                ]
            )
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(in_channels, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def _prepare_feature_blocks(
    fit_samples: list[PairedSample],
    val_samples: list[PairedSample],
    full_samples: list[PairedSample],
    config: ProjectConfig,
    test_samples: list[PairedSample] | None = None,
) -> PreparedBlocks:
    preprocessor = build_preprocessor(config)
    x_train = preprocessor.fit_transform(fit_samples)
    x_val = preprocessor.transform(val_samples)
    x_full = preprocessor.transform(full_samples)
    x_test = preprocessor.transform(test_samples) if test_samples is not None else None

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)
    x_full = scaler.transform(x_full).astype(np.float32)
    if x_test is not None:
        x_test = scaler.transform(x_test).astype(np.float32)

    feature_axis = preprocessor.get_feature_axis()
    return PreparedBlocks(
        x_train=x_train,
        x_val=x_val,
        x_full=x_full,
        x_test=x_test,
        scaler=scaler,
        feature_wavenumbers=feature_axis.wavenumbers.astype(np.float32),
        feature_regions=feature_axis.regions.copy(),
    )


def _build_model(input_length: int, config: ProjectConfig, n_classes: int, device: torch.device) -> RamanCNN:
    return RamanCNN(
        input_length=input_length,
        channels=config.cnn.channels,
        kernel_sizes=config.cnn.kernel_sizes,
        dropout=config.cnn.dropout,
        n_classes=n_classes,
    ).to(device)


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for batch_inputs, batch_targets in loader:
            logits = model(batch_inputs.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probabilities.append(probs)
            targets.append(batch_targets.numpy())
    return np.concatenate(targets), np.concatenate(probabilities)


def _compute_saliency(model: nn.Module, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    inputs = torch.from_numpy(features.astype(np.float32))[:, None, :].to(device)
    inputs.requires_grad_(True)
    logits = model(inputs)
    predicted = torch.argmax(logits, dim=1)
    selected = logits.gather(1, predicted[:, None]).sum()
    selected.backward()
    saliency = inputs.grad.detach().abs().cpu().numpy()[:, 0, :]
    return saliency.mean(axis=0).astype(np.float32)


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0
    sample_count = 0
    for batch_inputs, batch_targets in loader:
        batch_inputs = batch_inputs.to(device)
        batch_targets = batch_targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_inputs)
        loss = criterion(logits, batch_targets)
        loss.backward()
        optimizer.step()
        batch_size = int(batch_targets.shape[0])
        running_loss += float(loss.detach().cpu()) * batch_size
        sample_count += batch_size
    return running_loss / max(1, sample_count)


def _fit_with_early_stopping(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: ProjectConfig,
    feature_regions: np.ndarray,
    n_classes: int,
    device: torch.device,
) -> tuple[dict, list[dict], int]:
    region_slices = _build_region_slices(feature_regions)
    augmenter = SpectrumAugmenter(config.cnn.augmentation, region_slices)
    train_loader = DataLoader(
        SpectrumDataset(x_train, y_train, augmenter=augmenter if config.cnn.augmentation.enabled else None),
        batch_size=config.cnn.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        SpectrumDataset(x_val, y_val),
        batch_size=config.cnn.batch_size,
        shuffle=False,
    )
    model = _build_model(x_train.shape[1], config, n_classes=n_classes, device=device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.cnn.learning_rate,
        weight_decay=config.cnn.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(weight=_class_weight_tensor(y_train, n_classes, device))

    history: list[dict] = []
    best_state = copy.deepcopy(model.state_dict())
    best_val_score = -np.inf
    best_epoch = 1
    epochs_without_improvement = 0
    for epoch in range(config.cnn.epochs):
        train_loss = _train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_true, val_probs = _evaluate(model, val_loader, device)
        val_pred = np.argmax(val_probs, axis=1)
        val_macro_f1 = float(f1_score(val_true, val_pred, average="macro"))
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_macro_f1": val_macro_f1,
            }
        )
        if val_macro_f1 > best_val_score:
            best_val_score = val_macro_f1
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= config.cnn.patience:
            break
    return best_state, history, best_epoch


def _refit_model_on_full_data(
    x_full: np.ndarray,
    y_full: np.ndarray,
    config: ProjectConfig,
    feature_regions: np.ndarray,
    n_classes: int,
    device: torch.device,
    refit_epochs: int,
) -> RamanCNN:
    region_slices = _build_region_slices(feature_regions)
    augmenter = SpectrumAugmenter(config.cnn.augmentation, region_slices)
    full_loader = DataLoader(
        SpectrumDataset(x_full, y_full, augmenter=augmenter if config.cnn.augmentation.enabled else None),
        batch_size=config.cnn.batch_size,
        shuffle=True,
    )
    model = _build_model(x_full.shape[1], config, n_classes=n_classes, device=device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.cnn.learning_rate,
        weight_decay=config.cnn.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(weight=_class_weight_tensor(y_full, n_classes, device))
    for _ in range(refit_epochs):
        _train_one_epoch(model, full_loader, optimizer, criterion, device)
    return model


def train_cnn_fold(
    train_samples: list[PairedSample],
    train_labels: np.ndarray,
    train_groups: np.ndarray,
    test_samples: list[PairedSample],
    test_labels: np.ndarray,
    config: ProjectConfig,
    fold_seed: int,
) -> tuple[CNNFoldArtifact, dict]:
    _set_seed(fold_seed)
    label_encoder = LabelEncoder().fit(train_labels)
    y_train = label_encoder.transform(train_labels)
    y_test = label_encoder.transform(test_labels)

    val_splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=fold_seed)
    inner_train_idx, val_idx = next(val_splitter.split(np.zeros(len(train_samples)), train_labels, train_groups))
    inner_train_samples = [train_samples[idx] for idx in inner_train_idx]
    val_samples = [train_samples[idx] for idx in val_idx]
    y_inner_train = y_train[inner_train_idx]
    y_val = y_train[val_idx]

    prepared = _prepare_feature_blocks(
        fit_samples=inner_train_samples,
        val_samples=val_samples,
        full_samples=train_samples,
        test_samples=test_samples,
        config=config,
    )
    device = _select_device()
    _, history, best_epoch = _fit_with_early_stopping(
        x_train=prepared.x_train,
        y_train=y_inner_train,
        x_val=prepared.x_val,
        y_val=y_val,
        config=config,
        feature_regions=prepared.feature_regions,
        n_classes=len(label_encoder.classes_),
        device=device,
    )
    final_model = _refit_model_on_full_data(
        x_full=prepared.x_full,
        y_full=y_train,
        config=config,
        feature_regions=prepared.feature_regions,
        n_classes=len(label_encoder.classes_),
        device=device,
        refit_epochs=max(1, best_epoch),
    )

    test_loader = DataLoader(SpectrumDataset(prepared.x_test, y_test), batch_size=config.cnn.batch_size, shuffle=False)
    y_true_int, probabilities = _evaluate(final_model, test_loader, device)
    y_pred_int = np.argmax(probabilities, axis=1)
    saliency = _compute_saliency(final_model, prepared.x_test, device)
    artifact = CNNFoldArtifact(
        y_true=label_encoder.inverse_transform(y_true_int),
        y_pred=label_encoder.inverse_transform(y_pred_int),
        probabilities=probabilities.astype(np.float32),
        balanced_accuracy=float(balanced_accuracy_score(y_true_int, y_pred_int)),
        macro_f1=float(f1_score(y_true_int, y_pred_int, average="macro")),
        saliency=saliency,
        history=history,
    )
    state = {
        "state_dict": final_model.state_dict(),
        "label_encoder_classes": label_encoder.classes_.tolist(),
        "scaler_mean": prepared.scaler.mean_.astype(np.float32),
        "scaler_scale": prepared.scaler.scale_.astype(np.float32),
        "feature_wavenumbers": prepared.feature_wavenumbers.astype(np.float32),
        "feature_regions": prepared.feature_regions.tolist(),
        "augmentation": {
            "enabled": config.cnn.augmentation.enabled,
            "shift_max_bins": config.cnn.augmentation.shift_max_bins,
            "noise_std": config.cnn.augmentation.noise_std,
            "baseline_max_scale": config.cnn.augmentation.baseline_max_scale,
            "baseline_order": config.cnn.augmentation.baseline_order,
            "same_class_mixup_prob": config.cnn.augmentation.same_class_mixup_prob,
            "same_class_mixup_alpha": config.cnn.augmentation.same_class_mixup_alpha,
        },
        "model_args": {
            "input_length": int(prepared.x_full.shape[1]),
            "channels": config.cnn.channels,
            "kernel_sizes": config.cnn.kernel_sizes,
            "dropout": config.cnn.dropout,
            "n_classes": len(label_encoder.classes_),
        },
        "device": str(device),
        "refit_epochs": int(best_epoch),
    }
    return artifact, state


def fit_final_cnn_model(
    samples: list[PairedSample],
    labels: np.ndarray,
    groups: np.ndarray,
    config: ProjectConfig,
) -> dict:
    _set_seed(config.seed + 99)
    label_encoder = LabelEncoder().fit(labels)
    y = label_encoder.transform(labels)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=config.seed + 99)
    train_idx, val_idx = next(splitter.split(np.zeros(len(samples)), labels, groups))
    train_samples = [samples[int(idx)] for idx in train_idx]
    val_samples = [samples[int(idx)] for idx in val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]

    prepared = _prepare_feature_blocks(
        fit_samples=train_samples,
        val_samples=val_samples,
        full_samples=samples,
        config=config,
    )
    device = _select_device()
    _, _, best_epoch = _fit_with_early_stopping(
        x_train=prepared.x_train,
        y_train=y_train,
        x_val=prepared.x_val,
        y_val=y_val,
        config=config,
        feature_regions=prepared.feature_regions,
        n_classes=len(label_encoder.classes_),
        device=device,
    )
    final_model = _refit_model_on_full_data(
        x_full=prepared.x_full,
        y_full=y,
        config=config,
        feature_regions=prepared.feature_regions,
        n_classes=len(label_encoder.classes_),
        device=device,
        refit_epochs=max(1, best_epoch),
    )

    return {
        "state_dict": final_model.state_dict(),
        "label_encoder_classes": label_encoder.classes_.tolist(),
        "scaler_mean": prepared.scaler.mean_.astype(np.float32),
        "scaler_scale": prepared.scaler.scale_.astype(np.float32),
        "feature_wavenumbers": prepared.feature_wavenumbers.astype(np.float32),
        "feature_regions": prepared.feature_regions.tolist(),
        "augmentation": {
            "enabled": config.cnn.augmentation.enabled,
            "shift_max_bins": config.cnn.augmentation.shift_max_bins,
            "noise_std": config.cnn.augmentation.noise_std,
            "baseline_max_scale": config.cnn.augmentation.baseline_max_scale,
            "baseline_order": config.cnn.augmentation.baseline_order,
            "same_class_mixup_prob": config.cnn.augmentation.same_class_mixup_prob,
            "same_class_mixup_alpha": config.cnn.augmentation.same_class_mixup_alpha,
        },
        "model_args": {
            "input_length": int(prepared.x_full.shape[1]),
            "channels": config.cnn.channels,
            "kernel_sizes": config.cnn.kernel_sizes,
            "dropout": config.cnn.dropout,
            "n_classes": len(label_encoder.classes_),
        },
        "device": str(device),
        "refit_epochs": int(best_epoch),
    }
