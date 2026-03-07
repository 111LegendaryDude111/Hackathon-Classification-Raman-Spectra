# Organizer-compatible deployment summary

## Interface

- Input: single Raman spectrum `.txt`.
- Accepted text layout: either `wave intensity` or `X Y wave intensity`.
- Brain-region metadata is not required during inference.
- Active centers: center1500, center2900.

## Dataset

- Paired samples available for training: 118
- Biological groups: 12
- Labels: {'control': 40, 'endo': 36, 'exo': 42}

## Best deployment bundle

- center1500: logreg_pca
- center2900: logreg_pca
- Mean balanced accuracy: 0.5042 ± 0.0919
- Mean macro-F1: 0.4591 ± 0.1099
- OOF balanced accuracy: 0.4931
- OOF macro-F1: 0.4927

## By center

- center1500: n=118, groups=12, balanced accuracy=0.4974, macro-F1=0.4981
- center2900: n=118, groups=12, balanced accuracy=0.4888, macro-F1=0.4853

## Preprocessing

- Baseline: als
- Savitzky-Golay window: 15
- Normalization: l2
- Despike window: 5
