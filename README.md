# Airbnb MLOps

Курсовой проект ML/DLOps: предсказание цены за ночь (`price`) объявлений Inside Airbnb (Лондон).

## Задача и данные
- **Задача:** регрессия. Модель учится на `log1p(price)`, так как цена сильно скошена; метрики считаются в исходных единицах (MAE, MedAE, RMSE, R²).
- **Данные:** CSV в Yandex Object Storage (S3-совместимое хранилище), читается через `boto3` напрямую, ручное скачивание не нужно.
  Колонки: `listing_id, snapshot_date, latitude, longitude, accommodates, bathrooms, bedrooms, beds, minimum_nights, neighbourhood_cleansed, property_type, room_type, price`.
- **Модель:** `sklearn.Pipeline` = `ColumnTransformer` (числа: медианная импутация; категории: импутация модой + OneHot) + `HistGradientBoostingRegressor`.

## Структура
- `src/airbnb/` - код: `config.py`, `data.py` (чтение из S3 с локальным запасным вариантом), `model.py` (Pipeline), `train.py` (обучение), `api.py` (FastAPI)
- `01_training.ipynb` - обучение модели и метрики
- `02_pipeline.ipynb` - sklearn Pipeline, сохранение и загрузка `model.pkl`
- `03_mlflow.ipynb` - эксперименты MLflow: 8 запусков, сравнение через `mlflow.search_runs()`
- `tests/`, `pytest.ini` - тесты pytest (без S3, Docker и полного обучения)
- `.github/workflows/tests.yml` - CI: GitHub Actions запускает pytest
- `app.py`, `sample_data/` - Streamlit-приложение и примеры CSV с предсказаниями
- `Dockerfile.train`, `Dockerfile.api`, `compose.yaml` - контейнеры обучения и API с общим volume
- `requirements*.txt` - зависимости

## Настройка S3 (ключи в Git не хранятся)
Нужны переменные окружения (шаблон в `.env.example`):

| переменная | значение по умолчанию |
|---|---|
| `S3_ACCESS_KEY_ID` | обязательна |
| `S3_SECRET_ACCESS_KEY` | обязательна |
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `S3_REGION` | `ru-central1` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/train.csv` |

```bash
cp .env.example .env    # впишите ключи; файл .env в .gitignore
```
Для запуска ноутбуков без Docker ключи можно положить в `secretkeys.py` (`KEY_ID`, `ACCESS_KEY`), он тоже в `.gitignore`.

## Запуск в Docker
```bash
docker compose up --build
```
Сервис `train` читает данные из S3, обучает модель, сохраняет `model.pkl` в volume `model_store` и завершается с кодом 0. После этого стартует `api` (`depends_on: condition: service_completed_successfully`) и загружает модель из того же volume, без обучения.

Пример запроса:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "latitude": 51.5141, "longitude": -0.1768, "accommodates": 4,
  "bathrooms": 1.0, "bedrooms": 2.0, "beds": 2.0, "minimum_nights": 2.0,
  "neighbourhood_cleansed": "Westminster",
  "property_type": "Entire rental unit", "room_type": "Entire home/apt"}'
```
Ответ: `{"predicted_price": 215.3}`. Проверка состояния: `GET /health`. Документация API: http://localhost:8000/docs.

## Запуск ноутбуков локально
```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
pip install -r requirements.txt
python -m ipykernel install --user --name mlops26
jupyter lab
```
Откройте `01_training.ipynb` и `02_pipeline.ipynb` из корня репозитория, ядро Python (mlops26).

## MLflow
Ноутбук `03_mlflow.ipynb` использует MLflow как библиотеку, отдельный сервер не нужен. Запуски пишутся локально в `mlflow.db` (SQLite, в `.gitignore`), артефакты в `mlruns/` (тоже в `.gitignore`).
- сетка гиперпараметров `HistGradientBoostingRegressor`: `learning_rate` [0.05, 0.1], `max_iter` [100, 200], `max_depth` [3, 5], всего 8 запусков;
- для каждого запуска логируются параметры, метрики на тесте (`mae`, `medae`, `rmse`, `r2`) и обученный Pipeline как артефакт;
- итоговая таблица сравнения строится через `mlflow.search_runs()` и сортируется по `rmse`.

Запуск: откройте `03_mlflow.ipynb` (ядро Python (mlops26)) и выполните все ячейки сверху вниз. Нужен доступ к S3 (переменные окружения или `secretkeys.py`).

## Тесты
```bash
pip install -r requirements.txt
pytest -v
```
15 тестов, они работают без реального S3, без Docker и без полного обучения: S3-клиент подменяется `MagicMock`, модель учится на маленьком синтетическом наборе.
- `tests/test_data.py` - чтение CSV из S3 (mock), запасной локальный файл, подготовка данных;
- `tests/test_model.py` - предобработка, число предсказаний Pipeline, метрики, сохранение и загрузка модели с совпадением предсказаний;
- `tests/test_api.py` - `GET /health` и `POST /predict` через FastAPI `TestClient`.

## CI (GitHub Actions)
Workflow `.github/workflows/tests.yml` запускается при каждом `push` и `pull_request`: ставит Python 3.11 и зависимости (`requirements-train.txt`, `requirements-api.txt`, `pytest`, `httpx`) и выполняет `pytest -v`. Секреты S3, Docker, MLflow-сервер и полное обучение для CI не нужны. Результаты запусков видны на вкладке Actions репозитория.

## Streamlit
Приложение для анализа предсказаний модели:
```bash
streamlit run app.py
```
Откроется http://localhost:8501. Загрузите в левое поле базовую выборку (`sample_data/baseline_predictions.csv`), в правое новую (`sample_data/new_predictions.csv`). Приложение показывает число объектов и статистики, гистограмму, boxplot и сравнение выборок (сдвиг среднего, медианы, std и таблицу квантилей). Файлы в `sample_data/` сгенерированы для примера; подойдёт любой CSV с числовой колонкой предсказаний (по умолчанию `predicted_price`). Обращение к API не требуется.

## Рабочий процесс Git
Каждая часть разрабатывалась в отдельной ветке (`feature/...`) от актуального `main` и вливалась через Pull Request.
