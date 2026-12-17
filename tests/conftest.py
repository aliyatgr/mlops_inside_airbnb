import pandas as pd
import pytest

from train.train import build_pipeline, split_data


@pytest.fixture
# тут фейковый датасет, разделены по времени. март (трейн) - 3 шт, июнь (валидация) - 1 шт, сентябрь (тест) - 2 шт
def sample_data():
    return pd.DataFrame({
        "listing_id": ["001", "002", "003", "004", "005", "006"],
        "snapshot_date": pd.to_datetime([
            "2026-03-21", "2026-03-21", "2026-03-21",
            "2026-06-15", "2026-09-17", "2026-09-17"
        ]),
        "latitude": [51.43, 51.51, 51.48, 51.50, 51.46, 51.52],
        "longitude": [-0.16, -0.12, -0.18, -0.15, -0.14, -0.11],
        "accommodates": [2, 4, 2, 3, 2, 4],
        "bathrooms": [1, 2, 1, 1, 1, 2],
        "bedrooms": [1, 2, 1, 2, 1, 2],
        "beds": [1, 2, 4, 2, 1, 3],
        "minimum_nights": [2, 3, 1, 4, 2, 3],
        "neighbourhood_cleansed": [
            "Wandsworth", "Westminster", "Camden", "Brent", "Hackney", "Camden"
        ],
        "property_type": ["Entire rental unit"] * 6,
        "room_type": ["Entire home/apt"] * 6,
        "price": [130, 240, 150, 190, 140, 220]
    })


@pytest.fixture
def split_airbnb(sample_data):
    return split_data(sample_data)


@pytest.fixture
def x_test(split_airbnb):
    X_train, y_train, X_val, y_val, X_test, y_test = split_airbnb
    return X_test.reset_index(drop=True)


@pytest.fixture
def trained_model(split_airbnb):
    X_train, y_train, X_val, y_val, X_test, y_test = split_airbnb
    pipeline = build_pipeline()
    pipeline.set_params(model__n_estimators=5, model__min_samples_leaf=1)
    pipeline.fit(X_train, y_train)
    return pipeline
