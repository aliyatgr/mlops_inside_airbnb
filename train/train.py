import os
from contextlib import closing
from pathlib import Path

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

numeric_features = [
    'latitude', 'longitude', 'accommodates', 'bathrooms',
    'bedrooms', 'beds', 'minimum_nights'
]
category_features = ['neighbourhood_cleansed', 'property_type', 'room_type']
features = numeric_features + category_features


def read_s3_csv():
    s3 = boto3.client(
        's3',
        endpoint_url=os.getenv('S3_ENDPOINT_URL', 'https://storage.yandexcloud.net'),
        region_name=os.getenv('AWS_DEFAULT_REGION', 'ru-central1'),
        aws_access_key_id=os.environ['AWS_ACCESS_KEY_ID'],
        aws_secret_access_key=os.environ['AWS_SECRET_ACCESS_KEY']
    )
    response = s3.get_object(
        Bucket=os.getenv('S3_BUCKET', 'mlops26-course-bucket'),
        Key=os.getenv('S3_KEY', 'prepared/listings.csv')
    )
    with closing(response['Body']) as body:
        return pd.read_csv(body, dtype={'listing_id': 'string'}, parse_dates=['snapshot_date'])


def split_data(df_airbnb):
    df_airbnb = df_airbnb.drop_duplicates()
    month = df_airbnb['snapshot_date'].dt.to_period('M')
    df_train = df_airbnb.loc[month == '2026-03']
    df_val = df_airbnb.loc[month == '2026-06']
    df_test = df_airbnb.loc[month == '2026-09']
    X_train, y_train = df_train[features], df_train['price']
    X_val, y_val = df_val[features], df_val['price']
    X_test, y_test = df_test[features], df_test['price']

    return X_train, y_train, X_val, y_val, X_test, y_test


def build_pipeline():
    category_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer([
        ('numbers', SimpleImputer(strategy='median'), numeric_features),
        ('categories', category_pipeline, category_features)
    ])
    model = RandomForestRegressor(
        n_estimators=100, max_depth=None, min_samples_leaf=5, random_state=42, n_jobs=2
    )
    return Pipeline([
        ('prepare', preprocessor),
        ('model', model)
    ])


def main():
    df_airbnb = read_s3_csv()
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(df_airbnb)
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    val_predictions = pipeline.predict(X_val)
    predictions = pipeline.predict(X_test)
    print(f'MAE на валидации – {mean_absolute_error(y_val, val_predictions):.2f}')
    print(f'MAE на тесте – {mean_absolute_error(y_test, predictions):.2f}')
    print(f'RMSE на тесте – {mean_squared_error(y_test, predictions) ** 0.5:.2f}')

    model_path = Path(os.getenv('MODEL_PATH', 'artifacts/model.pkl'))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(pipeline, model_path)
    print(f'Модель сохранена в {model_path}')


if __name__ == '__main__':
    main()
