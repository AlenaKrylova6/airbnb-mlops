import numpy as np
import pandas as pd
import pytest

from airbnb import config
from airbnb.model import build_pipeline, split_data


@pytest.fixture
def raw_df():
    """Маленький синтетический датасет (60 строк) с колонками из config."""
    rng = np.random.default_rng(0)
    n = 60
    data = {}
    for col in config.NUMERIC_FEATURES:
        data[col] = rng.uniform(1, 5, n)
    for col in config.CATEGORICAL_FEATURES:
        data[col] = np.where(np.arange(n) % 2 == 0, "A", "B")
    data[config.TARGET] = rng.uniform(50, 300, n)
    return pd.DataFrame(data)


@pytest.fixture
def fitted(raw_df):
    """Быстро обученный Pipeline и тестовая часть данных."""
    X_train, X_test, y_train, y_test = split_data(raw_df)
    pipeline = build_pipeline(max_iter=20)
    pipeline.fit(X_train, y_train)
    return pipeline, X_test, y_test
