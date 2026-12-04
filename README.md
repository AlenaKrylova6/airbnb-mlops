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
