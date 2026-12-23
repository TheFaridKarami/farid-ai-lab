from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.inference import load_models, predict_messages

app = FastAPI(
    title="SMS Spam Detection API",
    description=(
        "An NLP-based SMS classification API that detects "
        "whether a text message is spam or legitimate (ham). "
        "The application uses machine learning and deep learning "
        "models for automated message classification."
    ),
    version="1.0.0",
)

transformer, vectorizer = load_models()

class PredictionRequest(BaseModel):
    text: str = Field(
        min_length=1,
        description="The SMS message to classify as spam or ham.",
        examples=["Congratulations! You've won a free prize. Call now!"],
    )


class PredictionResponse(BaseModel):
    classified: str
    confidence: float

@app.post("/predict", response_model= PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    predictions, probabilities = predict_messages([request.text],
                                                  transformer=transformer,
                                                  vectorizer=vectorizer)
    prediction = predictions[0]
    spam_probability = float(probabilities[0])

    confidence = (
        spam_probability
        if prediction == "spam"
        else 1 - spam_probability
    )

    return PredictionResponse(
    classified=prediction,
    confidence=confidence,
)