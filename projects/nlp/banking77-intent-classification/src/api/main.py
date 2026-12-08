from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.inference.predictor import IntentPredictor

app = FastAPI(
    title="Banking77 Intent Classification API",
    description="An API for classifying banking customer messages into 77 intent categories.",
    version="1.0.0",
)


predictor = IntentPredictor()


class PredictionRequest(BaseModel):
    text: str = Field(
        min_length=1,
        description="A banking customer message to classify.",
        examples=["My bank card has not arrived yet."],
    )


class PredictionResponse(BaseModel):
    intent: str
    confidence: float


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    return predictor.predict(request.text)