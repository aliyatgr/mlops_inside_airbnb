# Прогноз цены за ночь в Airbnb

## Что делаем

Предсказываем цену за ночь по характеристикам жилья, данные по объявлениям Airbnb из `s3://mlops26-course-bucket/prepared/listings.csv`. Убираем 960 полных дубликатов, март берём для обучения (5724 объявления), июнь – для валидации (6846), сентябрь – для теста (6621).

В ноутбуке `1_training.ipynb` сравниваем случайный лес с простым прогнозом по медиане обучающей выборки. На валидационных данных выбираем глубину леса: без ограничения глубины MAE=92.64, при ограниченной до 10 глубине MAE=97.14. На тестовых данных MAE случайного леса = 90.05, а медианного проноза = 145.46.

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

В ответе получаем `predicted_price` – около 139.65 за ночь. Этот же запрос можно выполнить через [Swagger UI](http://127.0.0.1:8000/docs).

## Остановка

```bash
docker compose down
```

## Сравнение моделей в MLflow

В `3_mlflow.ipynb` сравниваем случайный лес с глубиной деревьев 5, 10, 20 и без ограничения. Параметры и метрики каждого запуска сохраняем в базе SQLite mlflow.db. Вместе с обученным пайплайном сохраняем пример из трёх объявлений и схему входных и выходных данных.

Лучше всего на валидации сработал лес без ограничения глубины. На тесте у него MAE = 90.05, RMSE = 399.31.


```bash
python -m pip install -r requirements.txt mlflow==3.12.0 jupyterlab python-dotenv
python -m dotenv run -- python -m jupyterlab
```

## Тесты и GitHub Actions

В `tests/conftest.py` собрали синтетический датасет из 6 объявлений для тестов. В `tests/test_airbnb.py` проверяем чтение и разделение данных по месяцам, обработку признаков и количество прогнозов, совпадение прогнозов после загрузки модели и ответ на запрос `POST /predict`.

```bash
python -m pip install -r requirements-tests.txt
python -m pytest -q
```
Тесты в GitHub Actions запускаются автоматически после каждого push и pull request по инструкции из `.github/workflows/tests.yml`.

## Streamlit

Сравниваем, как распределились прогнозы цены за ночь в июне и сентябре. Для обеих выборок взяли один и тот же лес без ограничения глубины.

```bash
python -m pip install -r requirements-streamlit.txt
python -m streamlit run streamlit_app.py
```

По умолчанию загружаются `predictions_june.csv` и `predictions_september.csv`. В боковой панели можно заменить любую выборку своим CSV со столбцом `predicted_price` (цена за ночь в фунтах).
