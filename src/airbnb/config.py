"""Настройки читаются из переменных окружения: ключи не хранятся в коде."""
import os
from pathlib import Path

S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
S3_REGION = os.getenv("S3_REGION", "ru-central1")
S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/train.csv")

# Куда train.py кладёт модель; в Docker это путь внутри общего volume.
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(MODEL_DIR / "model.pkl")))
# Необязательная локальная копия на случай, если S3 недоступен.
LOCAL_DATA_PATH = os.getenv("LOCAL_DATA_PATH", "data/train.csv")

TARGET = "price"
NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.2
