"""sklearn Pipeline: предобработка + модель, обучение и оценка."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import config


def build_preprocessor():
    """Числа: медиана для пропусков. Категории: мода + one-hot (редкие и новые значения не ломают)."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
    ])


def build_pipeline(regressor=None, **params):
    """Единый Pipeline. Цена скошена, поэтому модель учится на log1p(price)."""
    if regressor is None:
        defaults = dict(learning_rate=0.1, max_iter=300, max_depth=None,
                        random_state=config.RANDOM_STATE)
        defaults.update(params)
        regressor = HistGradientBoostingRegressor(**defaults)
    model = TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("preprocess", build_preprocessor()), ("model", model)])


def split_data(df):
    X, y = df[config.FEATURES], df[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)


def evaluate(pipeline, X_test, y_test):
    pred = pipeline.predict(X_test)
    return {
        "mae": float(mean_absolute_error(y_test, pred)),
        "medae": float(median_absolute_error(y_test, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "r2": float(r2_score(y_test, pred)),
    }


def to_frame(records):
    """Список словарей (например, из API) в DataFrame нужных типов и порядка колонок."""
    frame = pd.DataFrame(records)
    for col in config.NUMERIC_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in config.CATEGORICAL_FEATURES:
        frame[col] = frame[col].astype(object).where(frame[col].notna(), np.nan)
    return frame[config.FEATURES]
