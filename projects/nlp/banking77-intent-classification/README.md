# BANKING77 Intent Classification

A comparative Natural Language Processing (NLP) project for classifying banking customer messages into 77 intent categories.

The project explores classical machine-learning algorithms, neural sequence models, a Transformer built from scratch, and a fine-tuned DistilBERT model. A FastAPI application exposes the fine-tuned DistilBERT model for inference.

## Results at a Glance

The saved evaluation artifact for `distilbert/distilbert-base-uncased` reports the following results:

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 91.70% | **92.05%** |
| Macro-F1 | 91.83% | **92.03%** |

The test set contains 3,080 examples.

These results are taken from:

`artifacts/transformer/distilbert_banking77_results.json`

The separate Transformer built from scratch reports:

- Validation accuracy: 87.05%
- Validation macro-F1: 86.97%

This is a different model and experiment. Its results must not be confused with the DistilBERT results.

## Project Scope

The project covers five main areas:

- **Classical Machine Learning:** Logistic Regression, Linear SVC, Multinomial Naive Bayes, Complement Naive Bayes, and SGD Classifier, evaluated with Bag-of-Words and TF-IDF features.
- **Neural Networks:** EmbeddingBag MLP, vanilla RNN, LSTM, and GRU.
- **Transformer from Scratch:** A PyTorch Transformer classifier using a vocabulary built with Keras `TextVectorization`.
- **Pretrained Transformer:** Fine-tuned DistilBERT for 77-class sequence classification.
- **Inference API:** A FastAPI application exposing a `POST /predict` endpoint.

A Dockerfile is also provided for containerizing the API.

**Important:** The current API loads only the fine-tuned DistilBERT model. The classical models, neural networks, and Transformer built from scratch are experimental tracks and cannot currently be selected through the API.

## Repository Structure

```text
.
├── artifacts/
│   ├── neural/
│   │   └── models/
│   └── transformer/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── reports/
│   ├── model_comparison/
│   └── neural/
├── scripts/
├── src/
│   ├── api/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   ├── inference/
│   ├── models/
│   └── training/
├── tests/
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

## Dataset

This project uses the BANKING77 dataset, a benchmark containing banking customer-service queries organized into 77 intent categories.

The expected local dataset files are:

```text
data/
└── raw/
    ├── train.csv
    └── test.csv
```

Each CSV file must contain these two columns:

| Column | Description |
|---|---|
| `text` | Customer message |
| `label` | Corresponding intent category |

The audited local dataset contains:

- Training examples: 10,003
- Test examples: 3,080
- Intent categories: 77
- Test examples per category: 40

For more information about the dataset structure, preprocessing, and data preparation, see [`data/README.md`](data/README.md).

## Environment Setup

### Requirements

- Python 3.13 or newer
- pip
- A compatible PyTorch installation
- The required project dependencies
- The saved DistilBERT model artifact for API inference

### 1. Clone the repository

```bash
git clone https://github.com/TheFaridKarami/farid-ai-lab.git
cd farid-ai-lab/projects/nlp/banking77-intent-classification
```

Replace the repository URL if this project is hosted elsewhere.

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Upgrade pip and install dependencies

```bash
python -m pip install --upgrade pip

pip install -e ".[dev,transformers]"

pip install "fastapi==0.165.1" "uvicorn[standard]==0.55.0" "safetensors==0.8.0"
```

**PyTorch installation:** Install a PyTorch build compatible with your operating system, Python version, and available hardware. Consult the official PyTorch installation instructions rather than assuming that every machine can use the same CUDA build.

The Dockerfile currently specifies a CUDA 13.0 PyTorch wheel, so its configuration may require adjustment for a CPU-only environment or a different accelerator.

### Reproducibility Note

The project metadata uses lower bounds for most core dependencies, while `requirements.txt` pins only a subset of the dependencies.

The repository does not currently provide a complete, cross-platform dependency lockfile.

Consequently, a clean installation may require additional environment-specific dependency adjustments. Record the Python and package versions used when reproducing experiments.

## Running the API

The API uses the fine-tuned DistilBERT model for inference.

Before starting the application, make sure that:

- The required dependencies are installed.
- You are running the command from the project root.
- The expected DistilBERT model artifact is available.

### 1. Start the server

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

When startup is successful, Uvicorn should display a message similar to:

```text
Application startup complete.
Uvicorn running on http://127.0.0.1:8000
```

**Important:** The root URL (`/`) is not implemented. Opening `http://127.0.0.1:8000/` will therefore return `404 Not Found`. This is expected behavior and does not indicate that the API has failed.

### 2. Open the interactive API documentation

Visit:

`http://127.0.0.1:8000/docs`

FastAPI provides an interactive Swagger UI where you can inspect endpoints, submit requests, and examine responses.

### 3. Send a prediction request

You can also test the API directly from another terminal:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "My bank card has not arrived yet."}'
```

Example response:

```json
{
  "intent": "card_arrival",
  "confidence": 0.97
}
```

The response above is illustrative. Actual predictions and confidence scores depend on the input and loaded model.

For the complete API contract, request examples, and validation behavior, see [`docs/api.md`](docs/api.md).

For containerization instructions, see [`docs/deployment.md`](docs/deployment.md).

## Evaluation

The project uses classification metrics, including:

- Accuracy
- Precision
- Recall
- Macro-F1
- Weighted-F1

Macro-F1 is particularly useful for multi-class classification because it gives each class equal importance when calculating the average F1 score.

The saved comparison files under `reports/` contain validation results. The DistilBERT evaluation artifact separately records validation and test metrics.

**Do not compare validation and test metrics as if they were measured on the same data split.**

For more information:

- [`docs/methodology.md`](docs/methodology.md): Experiment methodology and model design.
- [`docs/experiments.md`](docs/experiments.md): Recorded model comparisons and evaluation results.

## Current Limitations

The following limitations should be considered when using or evaluating this project:

1. **API model selection:** The current API supports only the fine-tuned DistilBERT model.
2. **Confidence interpretation:** The confidence score is the maximum softmax output. It is not necessarily a calibrated probability that the prediction is correct.
3. **Integration testing:** The current API test module mocks the predictor. It verifies request validation and route behavior, not complete inference using the real model artifact.
4. **Inference test coverage:** `tests/test_inference.py` is currently empty.
5. **Docker compatibility:** The Dockerfile installs a CUDA-specific PyTorch build. Compatibility and image size should be evaluated for the target deployment environment.
6. **Dependency management:** `requirements.txt` does not independently describe every dependency required for all training workflows.
7. **Experiment reproducibility:** A complete dependency lockfile and verified clean-environment reproduction procedure are not currently provided.

## License and Dataset Attribution

A project-level license has not yet been established.

An explicit license should be added after deciding which license applies to the project's original code.

Before redistributing the BANKING77 dataset or its contents, review the original dataset distribution terms and attribution requirements.