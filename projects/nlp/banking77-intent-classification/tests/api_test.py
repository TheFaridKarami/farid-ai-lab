import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

FAKE_RESULT = {"intent": "card_arrival", "confidence": 0.95}

MODEL = "src.inference.predictor.IntentPredictor"
@pytest.fixture
def client_and_predictor():
    with patch(MODEL) as mock_class:
        mock_instance = mock_class.return_value
        mock_instance.predict.return_value = FAKE_RESULT

        sys.modules.pop("src.api.main", None)
        from src.api.main import app

        yield TestClient(app), mock_instance

    sys.modules.pop("src.api.main", None)


def test_predict_success(client_and_predictor):
    client, predictor = client_and_predictor
    text = "My new debit card has not arrived."

    response = client.post("/predict", json={"text": text})

    assert response.status_code == 200
    assert response.json() == FAKE_RESULT
    predictor.predict.assert_called_once_with(text)


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},
        {},
        {"text": 12345},
        {"text": None},
        {"wrong_key": "hello"},
    ],
)
def test_predict_rejects_invalid_payload(client_and_predictor, payload):
    client, predictor = client_and_predictor

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    predictor.predict.assert_not_called()


def test_predict_rejects_get_method(client_and_predictor):
    client, _ = client_and_predictor

    response = client.get("/predict")

    assert response.status_code == 405
    