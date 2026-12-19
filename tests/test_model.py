import pickle

import numpy as np

from airbnb import config
from airbnb.model import build_preprocessor, evaluate, split_data, to_frame


def test_split_data_sizes(raw_df):
    X_train, X_test, y_train, y_test = split_data(raw_df)
    assert len(X_train) + len(X_test) == len(raw_df)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_preprocessor_fills_missing_values(raw_df):
    X = raw_df[config.FEATURES].copy()
    X.iloc[0, 0] = np.nan
    out = build_preprocessor().fit_transform(X)
    assert out.shape[0] == len(X)
    assert not np.isnan(out).any()


def test_pipeline_returns_one_prediction_per_row(fitted):
    pipeline, X_test, _ = fitted
    pred = pipeline.predict(X_test)
    assert len(pred) == len(X_test)
    assert np.isfinite(pred).all()


def test_evaluate_returns_all_metrics(fitted):
    pipeline, X_test, y_test = fitted
    metrics = evaluate(pipeline, X_test, y_test)
    assert set(metrics) == {"mae", "medae", "rmse", "r2"}


def test_pipeline_save_and_load_give_same_predictions(fitted, tmp_path):
    pipeline, X_test, _ = fitted
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    np.testing.assert_allclose(pipeline.predict(X_test), loaded.predict(X_test))


def test_to_frame_orders_columns():
    record = {col: 1 for col in config.NUMERIC_FEATURES}
    record.update({col: "x" for col in config.CATEGORICAL_FEATURES})
    frame = to_frame([record])
    assert list(frame.columns) == config.FEATURES
    assert len(frame) == 1
