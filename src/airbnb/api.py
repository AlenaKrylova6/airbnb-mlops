"""FastAPI: модель загружается один раз при старте, обучения здесь нет."""
import pickle
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import config
from .model import to_frame


class Listing(BaseModel):
    latitude: float = Field(..., examples=[51.5141])
    longitude: float = Field(..., examples=[-0.1768])
    accommodates: int = Field(..., ge=1, examples=[4])
    bathrooms: Optional[float] = 1.0
    bedrooms: Optional[float] = 1.0
    beds: Optional[float] = 1.0
    minimum_nights: Optional[float] = 1.0
    neighbourhood_cleansed: str = Field(..., examples=["Westminster"])
    property_type: str = Field(..., examples=["Entire rental unit"])
    room_type: str = Field(..., examples=["Entire home/apt"])


class Prediction(BaseModel):
    predicted_price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # путь читаем при старте, чтобы его можно было переопределить через окружение
    import os
    path = os.getenv("MODEL_PATH", str(config.MODEL_PATH))
    try:
        with open(path, "rb") as f:
            app.state.model = pickle.load(f)
    except FileNotFoundError:
        app.state.model = None
    yield


app = FastAPI(title="Airbnb price API", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_loaded": request.app.state.model is not None}


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing, request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    frame = to_frame([listing.model_dump()])
    return Prediction(predicted_price=float(model.predict(frame)[0]))
