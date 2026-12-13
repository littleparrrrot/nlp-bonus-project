# Детектор сгенерированных веб-текстов

Бонусный проект по NLP для ЦУ × GigaChat. Определяем по тексту страницы, написана ли она человеком (0) или сгенерирована либо переписана моделью (1)

[Отчёт](REPORT.md) | [Датасет](data/input/pilot.jsonl) | [Карточка данных](data/input/pilot.md) | [Промпты](data/input/prompts.md) | [Доли в Common Crawl](cc_share.csv)

## Разметка закрытой выборки

Проверено на Windows, Python 3.12.10, Intel Core i5-12450H и 16 ГБ RAM. Нужны CPU и uv. GPU, CUDA, ключи и внешние API для разметки не требуются. На 3 000 страницах процессам Python понадобилось около 281 МиБ рабочей памяти. Команды выполняются из корня проекта

### 1. Установить зависимости

```powershell
uv sync --locked
```

### 2. Проверить веса

Готовые [веса и векторизаторы](models/detector.joblib) лежат в репозитории. После клонирования переходите к шагу 3. Размер файла 9 163 311 байт. SHA-256 проверенной версии `ada2a06a934f66a1d5d064d839954d7860e0c3a741e0b65c303eab624b2195b3`

Если файла нет, следующая команда создаст его из `data/input/public.parquet` без скачивания моделей. При наличии готовых весов пропустите этот шаг. Обучение с подбором порога заняло 31,6 с

```powershell
uv run --locked --offline python -m src.pipelines.train_final
```

### 3. Получить прогноз одной командой

```powershell
uv run --locked --offline python predict.py --input input.jsonl --output predictions.csv
```

Входной файл JSONL в UTF-8 содержит по одной записи с полями `id` и `text` на строку. Выходной CSV содержит `id,score,pred`. Сохраняем строковый id и порядок входа. Чем выше score, тем вероятнее генерация. Это значение решающей функции LinearSVC, оно может быть отрицательным. Порог хранится вместе с векторизаторами и классификатором. Другой путь к весам можно передать через `--model`

[predict.py](predict.py) читает по 128 документов. Детектор использует первые 10 000 символов текста. Для прогноза не нужны сведения о языке, URL или генераторе

## Проверка на примере и public

```powershell
uv run --locked --offline python predict.py --input data/input/sample_input.jsonl --output data/output/final_sample.csv
uv run --locked --offline python -m src.data.prepare_public
uv run --locked --offline python predict.py --input data/processed/public.jsonl --output data/output/final_public.csv
uv run --locked --offline python official/evaluate.py --labels data/input/public.parquet --predictions data/output/final_public.csv --out data/output/final_metrics.json
```

После подбора порога по F1 на валидации модель переобучена на всех 4 113 документах. Поэтому PR-AUC и F1, равные 1,0 при этой самопроверке, не оценивают перенос на новые тексты. На 617 отложенных страницах до переобучения PR-AUC составил 0,8952, F1 равен 0,8040

Повторные прогнозы на примере и public совпали, id сохранились без дублей, все оценки конечны. Проверены пустая строка, один символ, Unicode и 650 000 символов. На первых 3 000 строках public запуск в новом процессе занял 11,23 с. Сумма пиков рабочих наборов Python и запускающего процесса равна 280,2 МиБ. При замере OMP_NUM_THREADS, OPENBLAS_NUM_THREADS и MKL_NUM_THREADS равнялись 1

## Воспроизведение исследования

Исходные данные находятся в `data/input/`, кеши в `data/processed/`, прогнозы и метрики в `data/output/`. Модули в `src/data` готовят данные, `src/features` вычисляет признаки, `src/models` содержит модели, `src/pipelines` отвечает за обучение. Скрипты организаторов оставлены в `official/`

После установки окружения выберите ядро .venv в PyCharm. Выполняйте ноутбуки по порядку сверху вниз. Для первой загрузки замороженных моделей и архивов нужен интернет. Используем seed 0. Чтобы пересобрать парный корпус, выполните `uv run --locked python -m src.data.prepare_pilot`. Ответы сервисов уже сохранены в [responses.jsonl](data/input/responses.jsonl)

| Ноутбук | Что проверяем |
|---|---|
| [01](notebooks/01_eda.ipynb) | Повторы, языки, длина, оформление |
| [02](notebooks/02_baseline.ipynb) | Разбиение и базовые методы. Пересчёт через `uv run --locked python -m src.pipelines.train_baseline` |
| [03](notebooks/03_features.ipynb) | Лексика, пунктуация и структура |
| [04](notebooks/04_models.ipynb) | Линейные модели, бустинг, исключение генераторов |
| [05](notebooks/05_embeddings.ipynb) | MiniLM, E5, парный корпус и блендинг |
| [06](notebooks/06_judge.ipynb) | Локальный SmolLM2. Для пересчёта задайте `recalculate = True` |
| [07](notebooks/07_common_crawl.ipynb) | Годовые срезы. Команда `uv run --locked python -m src.data.common_crawl` создаёт cc_share.csv |
| [08](notebooks/08_robustness.ipynb) | Перефразирование, жанры и разбор ошибок |
| [09](notebooks/09_public.ipynb) | Таблица для отчёта. Требует результатов 05 и 06. Прогнозы и интервалы сохраняются в data/output/oof |

В [сценарии обучения](src/pipelines/train_final.py) и [эксперименте Common Crawl](src/data/common_crawl.py) используется один [детектор](src/models/detector.py). Для Common Crawl обучаем его только на train, чтобы оценить ошибки на отложенных данных
