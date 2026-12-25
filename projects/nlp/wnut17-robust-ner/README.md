# WNUT17 Robust Named Entity Recognition

A comparative study and engineering implementation of Named Entity Recognition (NER) using classical machine learning, recurrent neural networks, CRF-based architectures, and pretrained Transformer models.

The project focuses on recognizing entities in noisy, informal, and emerging language, using the **WNUT 2017 Emerging and Rare Entities** dataset.

## Overview

Named Entity Recognition is a Natural Language Processing (NLP) task that identifies and classifies named entities in text.

Unlike conventional NER datasets, WNUT17 contains challenging social media content, including:

- Emerging and previously unseen entity names.
- Informal language and unconventional spelling.
- Abbreviations, usernames, and hashtags.
- Rare entities and ambiguous expressions.

The project implements and evaluates multiple approaches to understand their performance differences and limitations.

## Entity Categories

The dataset contains six entity categories:

| Entity | Description |
|---|---|
| Corporation | Companies and organizations |
| Creative Work | Books, movies, songs, and other creative works |
| Group | Groups, communities, and organizations |
| Location | Geographical locations |
| Person | Names of people |
| Product | Products and commercial items |

The models use BIO tagging:

- `B-`: Beginning of an entity.
- `I-`: Inside an entity.
- `O`: Outside an entity.

## Models

The project implements the following architectures:

### Classical Machine Learning

- Logistic Regression
- Conditional Random Fields (CRF)

### Recurrent Neural Networks

- Vanilla RNN
- Bidirectional LSTM
- Bidirectional GRU
- BiLSTM-CRF

### Transformer Models

- BERT-based token classification
- Pretrained `bert-base-cased` architecture

These models provide different approaches to sequence labeling, from traditional feature engineering to contextual representations learned through pretrained language models.

## Evaluation

Models are evaluated using entity-level metrics:

- Precision
- Recall
- Micro F1-score
- Macro F1-score

The evaluation also includes robustness testing and error analysis.

### BERT Test Results

The selected BERT model achieved the following results on the official test split:

| Metric | Score |
|---|---:|
| Precision | 0.5597 |
| Recall | 0.4178 |
| Micro F1 | 0.4785 |

The validation micro F1-score reached **0.5722**.

These results indicate that the model has a reasonable ability to recognize entities but still struggles with entity recall, particularly for rare and less frequent categories.

### Additional Evaluation

The project also investigates:

- Performance differences across entity categories.
- Seen versus unseen entity mentions.
- Sensitivity to text transformations.
- Missed, spurious, boundary, and incorrect-type predictions.

The results highlight the difficulty of recognizing emerging and rare entities in informal text.

## Project Structure

```text
wnut17-robust-ner/
│
├── configs/
│   ├── base.yaml
│   └── model.yaml
│
├── data/
│
├── artifacts/
│   ├── bert_wnut17/
│   ├── checkpoints/
│   └── ...
│
├── docs/
├── models/
├── notebooks/
├── reports/
│
├── scripts/
│   ├── train.py
│   ├── predict.py
│   ├── robustness.py
│   └── error_analysis.py
│
├── src/
│   └── wnut_ner/
│       ├── data.py
│       ├── evaluate.py
│       ├── features.py
│       ├── predict.py
│       ├── utils.py
│       ├── api.py
│       │
│       ├── models/
│       │   ├── classical.py
│       │   ├── recurrent.py
│       │   ├── hybrid.py
│       │   └── transformer.py
│       │
│       └── training/
│           ├── classical_train.py
│           ├── recurrent_train.py
│           ├── hybrid_train.py
│           └── transformer_train.py
│
├── tests/
├── Dockerfile
├── .dockerignore
├── pyproject.toml
└── README.md
```

## Installation

### Requirements

- Python 3.11 or newer
- pip
- Git
- CUDA-compatible GPU (optional)

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd wnut17-robust-ner
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

The project uses PyTorch, Hugging Face Transformers, scikit-learn, Hugging Face Datasets, and other NLP libraries.

For GPU acceleration, install a PyTorch build compatible with your CUDA environment.

## Training

The training CLI supports individual model families.

Train classical models:

```bash
python scripts/train.py classical
```

Train recurrent models:

```bash
python scripts/train.py recurrent
```

Train the hybrid architecture:

```bash
python scripts/train.py hybrid
```

Train the Transformer model:

```bash
python scripts/train.py transformer
```

Train all model families:

```bash
python scripts/train.py all
```

**Note:** Training the Transformer requires downloading the pretrained model if it is not already available locally. Training also requires the WNUT17 dataset to be accessible through the project's data-loading pipeline.

## Inference

The project provides a command-line prediction interface.

Example:

```bash
python scripts/predict.py "Apple is opening a new office in London."
```

The prediction pipeline identifies entities and their corresponding categories.

## REST API

A FastAPI application provides HTTP access to the trained BERT model.

### Start the API

```bash
uvicorn wnut_ner.api:app --app-dir src --host 127.0.0.1 --port 8000
```

### Interactive API Documentation

Open:

```text
http://127.0.0.1:8000/docs
```

### Health Check

**GET `/health`**

Example:

```bash
curl http://127.0.0.1:8000/health
```

Response:

```json
{
    "status": "healthy",
    "model": "bert_wnut17",
    "device": "cuda"
}
```

The device may be `cpu` depending on the execution environment.

### Entity Prediction

**POST `/predict`**

Example request:

```bash
curl -X POST \
  http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Apple is opening a new office in London."
  }'
```

Example response structure:

```json
{
    "text": "Apple is opening a new office in London.",
    "entities": [
        {
            "text": "Apple",
            "label": "corporation",
            "start": 0,
            "end": 5,
            "confidence": 0.95
        },
        {
            "text": "London",
            "label": "location",
            "start": 32,
            "end": 38,
            "confidence": 0.93
        }
    ],
    "entity_count": 2
}
```

The confidence values above are illustrative. Actual predictions depend on model output.

## Docker

The application can be containerized using Docker.

### Build the image

```bash
docker build -t wnut17-ner-api:latest .
```

### Run the container

```bash
docker run -d \
  --name wnut17-ner \
  -p 8000:8000 \
  wnut17-ner-api:latest
```

### Access the API

```text
http://localhost:8000/docs
```

### Check container logs

```bash
docker logs wnut17-ner
```

### Stop the container

```bash
docker stop wnut17-ner
```

### Remove the container

```bash
docker rm wnut17-ner
```

The Docker deployment uses CPU inference. Native GPU inference is available when running the application in a compatible local environment.

**Important:** The fine-tuned model directory must be included in the Docker build context.

## Testing

The project includes automated tests for its main components.

Run the test suite:

```bash
pytest tests -v
```

The project has previously passed **53 automated tests**.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning |
| Hugging Face Transformers | Pretrained language models |
| Hugging Face Datasets | Dataset loading and processing |
| scikit-learn | Classical machine learning |
| sklearn-crfsuite | Conditional Random Fields |
| seqeval | Entity-level evaluation |
| FastAPI | REST API |
| Uvicorn | ASGI server |
| Pydantic | Request and response validation |
| Docker | Application containerization |
| pytest | Automated testing |

## Limitations

Despite the different architectures and experiments, several challenges remain:

- Rare entities are difficult to recognize.
- Unseen entity mentions reduce generalization performance.
- Informal spelling and noisy text affect prediction quality.
- The model demonstrates a validation-to-test performance gap.
- Entity recall remains an important area for improvement.

These limitations reflect the difficulty of emerging-entity recognition rather than a failure of the NER task itself.

## Future Improvements

Potential extensions include:

- Data augmentation for rare entities.
- Improved handling of unseen entity mentions.
- More advanced contextual representations.
- Better calibration of prediction confidence.
- Further optimization of inference latency.

## License

This project is distributed under the MIT License.