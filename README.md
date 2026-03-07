# Raman HSP70 Classification

Проект решает задачу многоклассовой классификации Рамановских спектров мозговой ткани по трем классам:

- `control`
- `endo`
- `exo`

## Финальное решение

В репозитории зафиксированы два итоговых контура.

### 1. Основной organizer-compatible bundle

Это главный финальный артефакт для внешней проверки.

- вход: один `.txt` со спектром
- `brain_region` не требуется
- `X/Y` не используются как признаки
- `center1500` и `center2900` обрабатываются раздельно
- для каждого `center` используется своя модель

Зафиксированный конфиг:

- [configs/best_deployment_single_spectrum.json]

Зафиксированные веса:

- [artifacts_deployment_best/models/best_single_spectrum_model.joblib]
- [artifacts_deployment_best/models/best_single_spectrum_model.json]

Метрики organizer-compatible режима:

- mean balanced accuracy: `0.5042 ± 0.0919`
- mean macro-F1: `0.4591 ± 0.1099`
- OOF balanced accuracy: `0.4931`
- OOF macro-F1: `0.4927`

Выбранные модели:

- `center1500`: `logreg_pca`
- `center2900`: `logreg_pca`

### 2. Лучший исследовательский результат

Это не основной deployment bundle, а лучший score внутри более узкой исследовательской постановки.

- конфиг: [configs/best_score_cortex_2900.json]
- ограничение: только `cortex`, только `center2900`
- лучшая модель: `svm`

Метрики:

- mean balanced accuracy: `0.6146 ± 0.2308`
- mean macro-F1: `0.5636 ± 0.2708`
- OOF balanced accuracy: `0.6111`
- OOF macro-F1: `0.6057`

Этот контур полезен как best-score benchmark, но не как основной внешний inference, потому что он зависит от заранее известного `brain_region`.

## Как сейчас работает решение

### Organizer-compatible path

```text
single spectrum txt
-> parser
-> center detection
-> preprocessing
-> center-specific model
-> class: control / endo / exo
```

Поддерживаемые форматы входного файла:

- `wave intensity`
- `X Y wave intensity`

### Ключевые методологические решения

- Raman maps `35x15` сначала агрегируются в один спектр, чтобы не было spatial leakage по соседним пикселям.
- `center1500` и `center2900` не склеиваются в один спектр.
- Разбиение делается group-aware по биологическим группам.
- В organizer-compatible режиме не используются координаты `X/Y` и `brain_region`.

## Проверенные гипотезы

В проекте были прогнаны отдельные sandbox-эксперименты. В финальный organizer-compatible bundle поднимались только те решения, которые реально проверялись на честной валидации.

### Что реально подтвердилось

- Для organizer-compatible unrestricted deployment лучшим остался базовый `reference_logreg`.
- Для узкой исследовательской постановки `cortex + center2900` лучший результат дал `SVM`.
- Разделение по `center` обязательно: смешивание диапазонов в один спектр не использовалось в финале.

### Что проверялось, но не попало в финальный organizer bundle

- `no SG smoothing`
- `SNV`
- расширенный `SVM grid`
- `raw + peak hybrid SVM`
- restricted variant `cortex + striatum`

Итог этих проверок:

- `no SG` улучшал только отдельные частные постановки, но не стал лучшим unrestricted deployment-решением;
- `SNV` не дал улучшения в финальном deployment-контуре;
- расширенный `SVM` и hybrid-модели не обошли `logreg_pca` в organizer-compatible режиме;
- вариант `cortex + striatum` дал лучший restricted score, но не был поднят в production, потому что это уже не unrestricted deployment.

Артефакты этих проверок:

- [artifacts_deployment/hypotheses/deployment_hypothesis_summary.csv]
- [artifacts_deployment/hypotheses/deployment_hypothesis_report.md]

## Как запускать

### 1. Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

### 2. Быстрый inference по уже сохраненным весам

Это основной сценарий проверки.

```bash
python3 scripts/predict_spectrum.py \
  path/to/spectrum.txt \
  --config configs/best_deployment_single_spectrum.json \
  --model artifacts_deployment_best/models/best_single_spectrum_model.joblib \
  --json
```

Если нужен CSV:

```bash
python3 scripts/predict_spectrum.py \
  path/to/spectrum.txt \
  --config configs/best_deployment_single_spectrum.json \
  --model artifacts_deployment_best/models/best_single_spectrum_model.joblib \
  --output /tmp/prediction.csv \
  --json
```

### 3. Полное переобучение финального organizer-compatible решения

```bash
python3 scripts/run_deployment_pipeline.py --config configs/best_deployment_single_spectrum.json
```

После этого веса и отчеты будут лежать в:

- [artifacts_deployment_best]

Главные файлы:

- [artifacts_deployment_best/models/best_single_spectrum_model.joblib]
- [artifacts_deployment_best/models/best_single_spectrum_model.json]
- [artifacts_deployment_best/reports/deployment_summary.json]

### 4. Inference после переобучения

```bash
python3 scripts/predict_spectrum.py \
  path/to/spectrum.txt \
  --config configs/best_deployment_single_spectrum.json \
  --model artifacts_deployment_best/models/best_single_spectrum_model.joblib \
  --json
```

### 5. Если нужен именно research best-score run

```bash
python3 scripts/run_full_pipeline.py --config configs/best_score_cortex_2900.json --skip-cnn
```

Это не основной organizer bundle, а отдельный исследовательский benchmark.

# Дополнительно

Для интерактивного анализа спектров, визуальной оценки входных данных было создано средство визуализации, разработанное нашей командой:

- GitHub: **[github.com/pikada-lab/data-viewer](https://github.com/pikada-lab/data-viewer/tree/main)**

- Web: **[ramans.ru](http://ramans.ru/)**

Этот средство является вспомогательным инструментом визуального анализа и не требуется для воспроизведения обучения, инференса или метрик, описанных в данном репозитории.
