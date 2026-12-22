"""Het verkoopmodel achter een endpoint.

uvicorn src.api:app --reload
"""

import os
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .config import laad_config
from .predict import laad_model, voorspel

cfg = laad_config()
toestand = {}


@asynccontextmanager
async def levensduur(app: FastAPI):
    toestand["model"] = laad_model(cfg["model"]["pad"])
    yield
    toestand.clear()


app = FastAPI(title="Verkoopvoorspelling", lifespan=levensduur)


class ProductDag(BaseModel):
    """Dezelfde regels als `INVOER` in `src/schema.py`, zonder `store_id` en `date`."""

    item_id: str = Field(pattern=r"^[A-Z]+_\d_\d{3}$")
    lag_1: float = Field(ge=0)
    lag_7: float = Field(ge=0)
    lag_28: float = Field(ge=0)
    gem_7: float = Field(ge=0)
    gem_28: float = Field(ge=0)
    sell_price: float = Field(ge=0.01, le=50)
    snap: Literal[0, 1]
    weekday: Literal["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    event_type_1: Literal["geen", "Sporting", "Cultural", "National", "Religious"]


class Voorspelling(BaseModel):
    verwachte_verkoop: float


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_geladen": "model" in toestand,
        "versie": os.environ.get("APP_VERSIE", "onbekend"),
    }


@app.post("/predict")
def predict(product_dag: ProductDag) -> Voorspelling:
    df = pd.DataFrame([product_dag.model_dump()])
    verwacht = round(float(voorspel(toestand["model"], df, cfg)[0]), 4)
    return Voorspelling(verwachte_verkoop=verwacht)
