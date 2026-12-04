"""Обучение целиком: S3 -> подготовка -> Pipeline -> метрики -> model.pkl. Запуск: python -m airbnb.train"""
import json
import pickle
import sys

from . import config
from .data import prepare_data, read_data
from .model import build_pipeline, evaluate, split_data


def main():
    print(f"Читаю s3://{config.S3_BUCKET}/{config.S3_KEY}")
    df = prepare_data(read_data(config.S3_BUCKET, config.S3_KEY, config.LOCAL_DATA_PATH))
    print(f"Данные: {df.shape[0]} строк")

    X_train, X_test, y_train, y_test = split_data(df)
    pipeline = build_pipeline().fit(X_train, y_train)
    metrics = evaluate(pipeline, X_test, y_test)
    print("Метрики на test:", json.dumps(metrics, indent=2))

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    (config.MODEL_PATH.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Модель сохранена: {config.MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
