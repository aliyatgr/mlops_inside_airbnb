import os
from contextlib import closing
from pathlib import Path

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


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
        Key=os.getenv('S3_KEY', 'prepared/train.csv')
    )
    with closing(response['Body']) as body:
        return pd.read_csv(body, dtype={'listing_id': 'string'})


def main():
    df_airbnb = read_s3_csv()
    numeric_features = [
        'latitude', 'longitude', 'accommodates', 'bathrooms',
        'bedrooms', 'beds', 'minimum_nights'
    ]
    category_features = ['neighbourhood_cleansed', 'property_type', 'room_type']
    X = df_airbnb[numeric_features + category_features]
    y = df_airbnb['price']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    category_pipeline = Pipeline([
        ('fill', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer([
        ('numbers', SimpleImputer(strategy='median'), numeric_features),
        ('categories', category_pipeline, category_features)
    ])
    model = RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=2
    )
    pipeline = Pipeline([
        ('prepare', preprocessor),
        ('model', model)
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    print(f'MAE на тесте – {mean_absolute_error(y_test, predictions):.2f}')
    print(f'RMSE на тесте – {mean_squared_error(y_test, predictions) ** 0.5:.2f}')

    model_path = Path(os.getenv('MODEL_PATH', 'artifacts/model.pkl'))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(pipeline, model_path)
    print(f'Модель сохранена в {model_path}')


if __name__ == '__main__':
    main()
