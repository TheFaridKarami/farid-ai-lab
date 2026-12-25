"""FastAPI application for WNUT17 named entity recognition."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from wnut_ner.predict import load_predictor, predict_entities

MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "bert_wnut17"
)

MAX_TEXT_LENGTH = 10_000
MAX_TOKEN_LENGTH = 128


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the application starts."""

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer, id2label = load_predictor(
        model_path=MODEL_PATH,
        device=device,
    )

    app.state.model = model
    app.state.tokenizer = tokenizer
    app.state.id2label = id2label
    app.state.device = device

    yield

    del app.state.model
    del app.state.tokenizer


app = FastAPI(
    title="WNUT17 Named Entity Recognition API",
    description=(
        "Named Entity Recognition using a fine-tuned "
        "BERT model trained on the WNUT17 dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class PredictionRequest(BaseModel):
    """Input schema for entity prediction."""

    text: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_TEXT_LENGTH,
            description="Text to extract named entities from.",
        ),
    ]


class Entity(BaseModel):
    """A detected named entity."""

    text: str
    label: str
    start: int
    end: int
    confidence: float


class PredictionResponse(BaseModel):
    """Output schema for entity prediction."""

    text: str
    entities: list[Entity]
    entity_count: int


@app.get("/health")
async def health_check():
    """Check whether the API and model are available."""

    return {
        "status": "healthy",
        "model": "bert_wnut17",
        "device": app.state.device,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Extract named entities from input text."""

    try:
        entities = predict_entities(
            text=request.text,
            model=app.state.model,
            tokenizer=app.state.tokenizer,
            id2label=app.state.id2label,
            max_length=MAX_TOKEN_LENGTH,
        )

        return PredictionResponse(
            text=request.text,
            entities=entities,
            entity_count=len(entities),
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=500,
            detail="Model inference failed.",
        ) from error