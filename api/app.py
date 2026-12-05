import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class Listing(BaseModel):
    model_config = ConfigDict(extra='forbid')

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: FiniteFloat | None = None
    bedrooms: FiniteFloat | None = None
    beds: FiniteFloat | None = None
    minimum_nights: FiniteFloat | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv('MODEL_PATH', 'artifacts/model.pkl')
    app.state.pipeline = pd.read_pickle(model_path)
    yield


app = FastAPI(title='Inside Airbnb', lifespan=lifespan)


@app.post('/predict')
def predict(listing: Listing) -> dict[str, float]:
    df_listing = pd.DataFrame([listing.model_dump()])
    price = app.state.pipeline.predict(df_listing)[0]
    return {'predicted_price': float(price)}
