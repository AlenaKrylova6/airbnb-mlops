"""Чтение данных из S3 (с локальным запасным вариантом) и базовая подготовка."""
import os
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError

from . import config


def get_s3_client():
    """Клиент S3. Ключи берутся из окружения, локально можно из secretkeys.py."""
    key_id = os.getenv("S3_ACCESS_KEY_ID")
    secret = os.getenv("S3_SECRET_ACCESS_KEY")
    if not (key_id and secret):
        try:  # локальный запуск: файл secretkeys.py лежит в .gitignore
            from secretkeys import ACCESS_KEY, KEY_ID

            key_id, secret = KEY_ID, ACCESS_KEY
        except ImportError:
            key_id = secret = None  # дальше сработает стандартная цепочка boto3
    return boto3.client(
        "s3",
        endpoint_url=config.S3_ENDPOINT_URL,
        aws_access_key_id=key_id,
        aws_secret_access_key=secret,
        region_name=config.S3_REGION,
    )


def read_s3_csv(bucket, key, client=None):
    """Прочитать CSV из S3 по bucket и полному key, вернуть DataFrame."""
    client = client or get_s3_client()
    response = client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"], dtype={"listing_id": str})


def read_data(bucket, key, local_path=None, client=None):
    """S3 в приоритете; при сбое доступа или сети читаем локальную копию.

    Ошибки формата CSV намеренно не перехватываются.
    """
    try:
        return read_s3_csv(bucket, key, client=client)
    except (BotoCoreError, ClientError, OSError) as error:
        if local_path is None:
            raise
        print(f"[read_data] S3 недоступен ({type(error).__name__}: {error}). "
              f"Читаю локальный файл {local_path}")
        return pd.read_csv(Path(local_path), dtype={"listing_id": str})


def prepare_data(df):
    """Оставить нужные колонки и убрать строки без валидной цены."""
    missing = [c for c in config.FEATURES + [config.TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"В данных нет колонок: {missing}")
    out = df[config.FEATURES + [config.TARGET]].copy()
    out = out[out[config.TARGET].notna() & (out[config.TARGET] > 0)]
    return out.reset_index(drop=True)
