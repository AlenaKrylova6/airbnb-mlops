import io
from unittest.mock import MagicMock

import numpy as np
import pytest
from botocore.exceptions import ClientError

from airbnb import config
from airbnb.data import prepare_data, read_data, read_s3_csv

CSV = "listing_id,price\n001,100\n002,200\n"


def make_client():
    client = MagicMock()
    client.get_object.return_value = {"Body": io.BytesIO(CSV.encode())}
    return client


def test_read_s3_csv_reads_table_and_keeps_id_as_string():
    client = make_client()
    df = read_s3_csv("my-bucket", "prepared/train.csv", client=client)
    assert df.shape == (2, 2)
    assert df["listing_id"].tolist() == ["001", "002"]
    client.get_object.assert_called_once_with(Bucket="my-bucket", Key="prepared/train.csv")


def test_read_data_falls_back_to_local_file(tmp_path):
    client = MagicMock()
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "denied"}}, "GetObject"
    )
    local = tmp_path / "listings.csv"
    local.write_text(CSV)
    df = read_data("b", "k", local_path=local, client=client)
    assert df.shape == (2, 2)


def test_read_data_raises_without_local_copy():
    client = MagicMock()
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject"
    )
    with pytest.raises(ClientError):
        read_data("b", "k", client=client)


def test_prepare_data_drops_rows_without_valid_price(raw_df):
    bad = raw_df.copy()
    bad.loc[0, config.TARGET] = 0
    bad.loc[1, config.TARGET] = np.nan
    result = prepare_data(bad)
    assert len(result) == len(raw_df) - 2
    assert list(result.columns) == config.FEATURES + [config.TARGET]
    assert (result[config.TARGET] > 0).all()


def test_prepare_data_raises_on_missing_column(raw_df):
    with pytest.raises(ValueError):
        prepare_data(raw_df.drop(columns=[config.TARGET]))
