# Прогноз цены за ночь в Airbnb

## Что делаем

Предсказываем цену за ночь по характеристикам жилья, данные есть по 5724 объявлениям Airbnb из `s3://mlops26-course-bucket/prepared/train.csv`.

В ноутбуке `1_training.ipynb` сравниваем случайный лес с простым прогнозом по медиане обучающей выборки. На тестовых данных MAE случайного леса = 97.22, а медианного проноза = 133.75.

В `2_pipeline.ipynb` обработку признаков и модель соединяем в один пайплайн. Сохраняем готовый пайплайн в `model.pkl`, загружаем из файла обратно и проверяем, что прогнозы на тесте  совпадают с прогнозами до сохранения.

## Запуск

В папке с `compose.yaml` создаём файл `.env` и подставляем свои ключи для чтения из S3.

```dotenv
AWS_ACCESS_KEY_ID=ваш_идентификатор_ключа
AWS_SECRET_ACCESS_KEY=ваш_секретный_ключ
```

Из той же папки запускаем оба контейнера.

```bash
docker compose up --build
```

Сервис `train` запускает `train/train.py`, обучает модель и сохраняет `model.pkl` в общий том. После успешного завершения обучения запускается `api/app.py` и загружает модель из того же тома.

## Проверка прогноза

Из второго терминала отправляем запрос для квартиры в районе Wandsworth на двух гостей.

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.43411, "longitude": -0.16102,
    "accommodates": 2, "bathrooms": 1, "bedrooms": 1, "beds": 1,
    "minimum_nights": 1, "neighbourhood_cleansed": "Wandsworth",
    "property_type": "Entire serviced apartment", "room_type": "Entire home/apt"
  }'
```

В ответе получаем `predicted_price` – около 146.24 за ночь. Этот же запрос можно выполнить через [Swagger UI](http://127.0.0.1:8000/docs).

## Остановка

```bash
docker compose down
```
