# Inference API

## Overview

The FastAPI application is defined in `src/api/main.py`. It exposes one prediction endpoint:

`POST /predict`

The endpoint passes the submitted message to `IntentPredictor`, which loads the locally stored fine-tuned DistilBERT model and returns the predicted intent and its maximum softmax score.

## Start the Service

Run the following command from the repository root after installing the required dependencies and placing the expected model artifact in the repository:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

The service is available locally at:

`http://127.0.0.1:8000`

FastAPI's interactive API documentation (Swagger UI) is available at:

`http://127.0.0.1:8000/docs`

**Note:** The application does not define a root (`/`) endpoint. Visiting the root URL may return `404 Not Found`. This is expected behavior.

For containerized or network-accessible environments, the host can be changed to `0.0.0.0` when appropriate.

## Request

**HTTP method:** `POST`<br>
**Content type:** `application/json`

Example request body:

```json
{
  "text": "My bank card has not arrived yet."
}
```

The `text` field must be a non-empty string. Pydantic validation rejects missing, empty, null, and non-string values.

## Successful Response

**HTTP status:** `200 OK`

Example response:

```json
{
  "intent": "card_arrival",
  "confidence": 0.97
}
```

The intent and confidence values above are illustrative. Actual predictions depend on the input message and model output.

## Validation Errors

Invalid request bodies return:

`422 Unprocessable Entity`

Examples include:
- Missing `text` field.
- Empty text.
- Null values.
- Values that are not strings.

A `GET` request to `/predict` returns:

`405 Method Not Allowed`

This happens because the endpoint only accepts `POST` requests.

## Prediction Behavior

The predictor performs the following operations:

1. Loads the tokenizer and sequence-classification model from the local model directory.
2. Selects CUDA when available; otherwise, it uses CPU.
3. Tokenizes the input message with truncation and a maximum sequence length of 64.
4. Runs inference with gradients disabled.
5. Applies softmax to the model's output logits.
6. Selects the class with the highest score and returns its corresponding intent label and score.

The `confidence` field represents the maximum softmax output. It should not be interpreted as a calibrated probability that the prediction is correct.

## Model Artifact Path

By default, the predictor expects the following local directory:

```text
artifacts/transformer/
└── distilbert-banking77-best-colab/
    └── distilbert-banking77-best/
```

The directory must contain the files required by the Hugging Face tokenizer and model loaders.

The predictor uses `local_files_only=True`. Therefore, it does not download missing model files during startup. The required model artifacts must already be available locally.

## Test Coverage and Limitations

The API tests mock `IntentPredictor`. They verify:

- Route behavior.
- Response structure.
- Invalid request handling.
- Unsupported HTTP method behavior.

However, these tests do not verify that the actual model artifact loads successfully or that live predictions work end to end.

The audited `tests/test_inference.py` file is empty.

The API was also manually tested with the local DistilBERT model through both `curl` requests and the Swagger UI at `/docs`.