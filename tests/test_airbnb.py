from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.app import app
from train.train import read_s3_csv, split_data


def test_read_and_split(sample_data, monkeypatch):
    # добавим дубль первого объявления
    data = pd.concat([sample_data, sample_data.iloc[:1]])
    csv = BytesIO(data.to_csv(index=False).encode())

    # подставим наш CSV вместо файла из S3
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    with patch("train.train.boto3.client") as client:
        client.return_value.get_object.return_value = {"Body": csv}
        df_airbnb = read_s3_csv()

    X_train, y_train, X_val, y_val, X_test, y_test = split_data(df_airbnb)

    assert df_airbnb.loc[0, "listing_id"] == "001"
    assert y_train.tolist() == [130, 240, 150]
    assert y_val.tolist() == [190]
    assert y_test.tolist() == [140, 220]
    expected = sample_data.drop(columns=["listing_id", "snapshot_date", "price"])
    pd.testing.assert_frame_equal(pd.concat([X_train, X_val, X_test]), expected)


def test_predictions_with_missing_value(x_test, trained_model):
    sample = x_test.copy()
    sample.loc[0, "beds"] = np.nan

    # в марте кол-во кроватей – 1, 2 и 4, медиана – 2
    expected = sample.fillna({"beds": 2})
    prepare = trained_model["prepare"]
    result = prepare.transform(sample)

    assert result.shape[1] > sample.shape[1]
    np.testing.assert_allclose(result, prepare.transform(expected))

    predictions = trained_model.predict(sample)

    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()


def test_saved_pipeline(x_test, trained_model, tmp_path):
    path = tmp_path / "model.pkl"

    pd.to_pickle(trained_model, path)
    loaded_pipeline = pd.read_pickle(path)

    assert path.is_file()
    np.testing.assert_allclose(loaded_pipeline.predict(x_test), trained_model.predict(x_test))


def test_predict(x_test, trained_model, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    pd.to_pickle(trained_model, path)
    monkeypatch.setenv("MODEL_PATH", str(path))

    listing = x_test.iloc[0].to_dict()
    with TestClient(app) as client:
        response = client.post("/predict", json=listing)

    assert response.status_code == 200
    expected_price = trained_model.predict(x_test.iloc[:1])[0]
    np.testing.assert_allclose(response.json()["predicted_price"], expected_price)
