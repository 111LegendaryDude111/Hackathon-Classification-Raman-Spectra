# Raman HSP70 Classification

Проект для многоклассовой классификации Рамановских спектров мозговой ткани по трем классам:

- `control`
- `endo`
- `exo`

Основная production-постановка после уточнений эксперта такая:

- задача строго многоклассовая;
- `1 / 2a / 2b / 3` не являются target;
- `Average`-файлы исключаются;
- `left / right` игнорируются;
- `brain_region` считается важным фактором;
- `center1500` и `center2900` не склеиваются в один спектр.

## Что делает проект

Пайплайн берет Raman maps из `data/`, агрегирует каждую карту в один робастный спектр и обучает независимые классические ветки по выбранным `center`:

- модель для `center1500` (fingerprint-диапазон);
- модель для `center2900` (high-wavenumber-диапазон).

В ветки добавляется канонический `brain_region` (`cortex`, `striatum`, `cerebellum`) как metadata-признак. Production-контур теперь параметризуется двумя фильтрами:

- `brain_regions` — на каких областях мозга обучаться;
- `active_centers` — какие Raman-диапазоны использовать.

Если активен один `center`, итоговая модель становится single-center bundle. Если активны два `center`, итоговое paired-sample предсказание строится через hard vote center-specific предсказаний с probability tie-break.

То есть проект больше не делает старую склейку `1500 + 2900` на уровне признаков.

## Как устроены данные

В `data/` лежат `.txt`-файлы с Raman maps `35x15`, а не одиночные спектры. Каждый файл содержит:

- координаты пикселя карты;
- ось Raman shift;
- интенсивность.

Одна карта содержит `525` локальных спектров. В проекте карта схлопывается в один спектр медианой по пикселям.

Из имени файла используются только:

- класс: `control / endo / exo`;
- область мозга: `cortex / striatum / cerebellum`;
- `center`: `1500` или `2900`.

Не используются:

- `left / right`;
- подгруппы `1 / 2a / 2b / 3` как target;
- прочие технические хвосты имени.

## Как работает production-пайплайн

1. Загрузка файлов и QC.
2. Исключение:
   - `*_Average.txt`;
   - неполных пар `center1500/center2900`;
   - center mismatch.
3. Агрегация карты в один спектр.
4. Разделение paired-объекта на две независимые записи:
   - `center1500`;
   - `center2900`.
5. Предобработка строго внутри sklearn pipeline:
   - despike;
   - baseline correction (`ALS`);
   - Savitzky-Golay;
   - нормировка;
   - scaling только на train fold.
6. Явное добавление `brain_region` как one-hot metadata-признака.
7. Group-aware nested CV:
   - `StratifiedGroupKFold`;
   - grouping по biological group (`mk1`, `mend2a`, `mexo3` и т.д.).
8. Обучение моделей отдельно для каждого активного `center`:
   - `PCA + Logistic Regression`;
   - `SVM`;
   - `Random Forest` на PCA-компонентах;
   - `PLS-DA`;
   - `expanded_peak_fwhm_lda`.
9. Финальная production-агрегация:
   - single-center bundle, если выбран один `center`;
   - center-aware hard-vote fusion, если активны оба диапазона.
10. Интерпретация отдельно по каждому `center`:
   - ANOVA + FDR;
   - linear SVM weights;
   - permutation importance;
   - PLS-DA VIP;
   - consensus ranges.

## Что сейчас является главным результатом

Сейчас в репозитории зафиксированы два валидных контура:

1. Базовый all-region production в [configs/default_config.json](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/configs/default_config.json)
   - `center1500`: `logreg_pca`
   - `center2900`: `logreg_pca`
   - итог: hard-vote multi-center bundle
   - mean balanced accuracy: `0.5014 ± 0.0751`
   - OOF balanced accuracy: `0.4892`
   - OOF macro-F1: `0.4868`

2. Locked best-score production в [configs/best_score_cortex_2900.json](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/configs/best_score_cortex_2900.json)
   - `brain_regions = ["cortex"]`
   - `active_centers = ["2900"]`
   - лучшая модель: `svm`
   - итог: single-center bundle
   - mean balanced accuracy: `0.6146 ± 0.1484`
   - mean macro-F1: `0.4654 ± 0.0856`
   - OOF balanced accuracy: `0.5741`
   - OOF macro-F1: `0.5834`

Если нужна именно лучшая измеренная метрика, использовать нужно второй контур. Он обучается только на `cortex` и при инференсе честно помечает все остальные области мозга как `unsupported_brain_region`.

## Структура проекта

```text
src/raman_hsp70/      загрузка данных, preprocessing, модели, evaluation, interpretation
scripts/              wrapper-скрипты
configs/              JSON-конфиги
data/                 Raman maps
artifacts/            модели, метрики, графики, отчеты, predictions
PDR.md                постановка
PDR-tasks.md          чеклист и прогресс
```

## Установка

Нужен Python `3.11+`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Проект использует `pyproject.toml` как единственный источник зависимостей.

Для опциональных модулей:

```bash
python -m pip install -e .[interpretability]
python -m pip install -e .[wavelets]
```

Это включает extras для `SHAP` и `PyWavelets`.

## Запуск

Главный all-region production-run:

```bash
raman-train --skip-cnn
```

То же через wrapper:

```bash
python3 scripts/run_full_pipeline.py --skip-cnn
```

Инференс production bundle:

```bash
raman-predict
```

или

```bash
python3 scripts/predict.py
```

Locked best-score run:

```bash
raman-train --config configs/best_score_cortex_2900.json --skip-cnn
```

И соответствующий inference:

```bash
raman-predict \
  --config configs/best_score_cortex_2900.json \
  --model artifacts_best_score/models/best_classical_model.joblib \
  --output /tmp/raman_best_score_predictions.csv
```

Legacy CNN benchmark пока не портирован на новую center-separated постановку и остается отдельным экспериментальным раннером:

```bash
raman-cnn
```

Он не участвует в основном `raman-train`.

## Что сохраняется в artifacts

Основные артефакты после production-run:

- `artifacts/data/manifest.csv`
- `artifacts/data/qc_summary.json`
- `artifacts/metrics/model_summary.csv`
- `artifacts/metrics/best_models_by_center.csv`
- `artifacts/metrics/brain_region_summary.csv`
- `artifacts/metrics/focus_region_summary.csv`
- `artifacts/metrics/class_means_center1500.csv`
- `artifacts/metrics/class_means_center2900.csv`
- `artifacts/metrics/consensus_ranges_center1500.csv`
- `artifacts/metrics/consensus_ranges_center2900.csv`
- `artifacts/metrics/permutation_importance_center1500.csv`
- `artifacts/metrics/permutation_importance_center2900.csv`
- `artifacts/predictions/best_classical_model_oof_predictions.csv`
- `artifacts/models/center1500_*.joblib`
- `artifacts/models/center2900_*.joblib`
- `artifacts/models/best_classical_model.joblib`
- `artifacts/models/best_classical_model.json`
- `artifacts/reports/fusion_summary.json`
- `artifacts/reports/optional_dependency_status.json`
- `artifacts/reports/summary.md`

Для locked best-score контура те же типы артефактов пишутся в `artifacts_best_score/`.

`best_classical_model.joblib` теперь не одна sklearn-модель, а production bundle. В зависимости от конфига это либо hard-vote multi-center bundle, либо single-center bundle.

## Важные ограничения

- В исходных данных нет внешнего blind test set.
- Оценка строится по OOF predictions из group-aware nested CV.
- Region-specific отдельные модели для всех областей мозга неустойчивы из-за малого числа биогрупп, поэтому в production взята более честная и стабильная стратегия: отдельные модели по `center` + явный `brain_region` feature + region-wise reporting.
- `SHAP` и wavelet features подготовлены как optional path через extras, но локально не активированы без установки `.[interpretability]` и `.[wavelets]`.
- Sandbox-гипотезы из `raman-hypotheses` были собраны до center-separated rewrite и сейчас должны считаться exploratory, а не production-ready, пока не будут перенесены на новую постановку.

## Полезные файлы

- [configs/default_config.json](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/configs/default_config.json)
- [configs/best_score_cortex_2900.json](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/configs/best_score_cortex_2900.json)
- [artifacts/reports/summary.md](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/artifacts/reports/summary.md)
- [artifacts/reports/fusion_summary.json](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/artifacts/reports/fusion_summary.json)
- [artifacts_best_score/reports/summary.md](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/artifacts_best_score/reports/summary.md)
- [artifacts_best_score/reports/fusion_summary.json](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/artifacts_best_score/reports/fusion_summary.json)
- [artifacts_best_score/models/best_classical_model.json](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/artifacts_best_score/models/best_classical_model.json)
- [artifacts/metrics/model_summary.csv](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/artifacts/metrics/model_summary.csv)
- [PDR-tasks.md](/Users/davidsukhashvili/Desktop/ML/Roman%20spectre%20hack/PDR-tasks.md)
