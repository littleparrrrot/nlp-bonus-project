# Детектор сгенерированных веб-текстов

Проект по NLP для ЦУ × GigaChat. LinearSVC по тексту страницы определяет, написал её человек (`0`) или сгенерировала либо переписала языковая модель (`1`)

[Отчёт](REPORT.md) | [Датасет](data/input/pilot.jsonl) | [Карточка данных](data/input/pilot.md) | [Промпты](data/input/prompts.md) | [Доли в Common Crawl](cc_share.csv)

## Запуск с готовыми весами

Команды выполняются из корня проекта. Для запуска нужны uv и Python 3.12.10. Модель работает на CPU без CUDA и внешних API. Проверено на Windows с Intel Core i5-12450H и 16 ГБ оперативной памяти

Установка зависимостей

```powershell
uv sync --locked
```

Разметка файла `input.jsonl`

```powershell
uv run --locked --offline python predict.py --input input.jsonl --output predictions.csv
```

На входе JSONL в UTF-8. Каждая строка содержит строковый `id` и текст `text`. На выходе CSV с колонками `id,score,pred` в исходном порядке. Чем выше `score`, тем вероятнее генерация. Если `score` не ниже порога, `pred` равен `1`

[predict.py](predict.py) читает по 128 документов. Для прогноза используются только первые 10 000 символов текста

[Классификатор, векторизаторы и порог](models/detector.joblib) входят в репозиторий. Путь к другому файлу весов можно указать через `--model`

SHA-256 файла весов из репозитория `ada2a06a934f66a1d5d064d839954d7860e0c3a741e0b65c303eab624b2195b3`

## Обучение

Команда заново обучает [модель](src/models/detector.py) на `data/input/public.parquet` и перезаписывает `models/detector.joblib`. [Обучение с подбором порога](src/pipelines/train_final.py) заняло 31,6 с

```powershell
uv run --locked --offline python -m src.pipelines.train_final
```

## Проверка на примерах и public

```powershell
uv run --locked --offline python predict.py --input data/input/sample_input.jsonl --output data/output/final_sample.csv
uv run --locked --offline python -m src.data.prepare_public
uv run --locked --offline python predict.py --input data/processed/public.jsonl --output data/output/final_public.csv
uv run --locked --offline python official/evaluate.py --labels data/input/public.parquet --predictions data/output/final_public.csv --out data/output/final_metrics.json
```

Финальная модель обучена на всех 4 113 документах public, поэтому PR-AUC и F1 на этих же данных равны 1,0. Для сравнения методов в [отчёте](REPORT.md) каждый документ оценивала модель, которая не видела его при обучении

При повторном запуске все `id`, оценки и метки совпали. Отдельно проверены пустая строка, один символ, Unicode и текст из 650 000 символов. Разметка первых 3 000 страниц public заняла 11,23 с. Суммарная пиковая память процессов составила 280,2 МиБ при `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` и `MKL_NUM_THREADS=1`

## Эксперименты

Исходные данные лежат в `data/input/`, кеши в `data/processed/`, прогнозы и метрики в `data/output/`. Парный корпус собирается из [сохранённых ответов](data/input/responses.jsonl) командой `uv run --locked python -m src.data.prepare_pilot`

Ноутбуки запускаются в окружении `.venv` с `seed = 0`. Для первой загрузки моделей и архивов Common Crawl нужен интернет

| Ноутбук | Содержание |
|---|---|
| [01. Анализ данных](notebooks/01_eda.ipynb) | Дубликаты, языки, длина и оформление |
| [02. Базовые модели](notebooks/02_baseline.ipynb) | Разбиение и сравнение с моделью по длине. Пересчёт через `uv run --locked python -m src.pipelines.train_baseline` |
| [03. Признаки](notebooks/03_features.ipynb) | Лексика, пунктуация и структура текста |
| [04. Сравнение моделей](notebooks/04_models.ipynb) | Линейные модели и бустинг |
| [05. Эмбеддинги](notebooks/05_embeddings.ipynb) | MiniLM, E5, парный корпус, блендинг и проверка на новых генераторах |
| [06. LLM-судья](notebooks/06_judge.ipynb) | SmolLM2. Для повторного расчёта используется `recalculate = True` |
| [07. Common Crawl](notebooks/07_common_crawl.ipynb) | Доля генераций по годам, языкам и сайтам. Файл `cc_share.csv` создаёт команда `uv run --locked python -m src.data.common_crawl` |
| [08. Устойчивость](notebooks/08_robustness.ipynb) | Перефразирование, жанры и разбор ошибок |
| [09. Метрики на public](notebooks/09_public.ipynb) | Использует результаты 05 и 06. Прогнозы и доверительные интервалы сохраняются в `data/output/oof/` |
