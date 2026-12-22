# Deployment

## Current Deployment Approach

The repository includes a Dockerfile for containerizing the FastAPI inference application.

The Dockerfile performs the following operations:

1. Uses `python:3.13-slim` as its base image.
2. Installs `torch==2.14.1` from the CUDA 13.0 PyTorch wheel index.
3. Installs the packages listed in `requirements.txt`.
4. Copies the `src/` directory into the image.
5. Copies the fine-tuned DistilBERT model directory expected by the predictor.
6. Exposes port `8000`.
7. Starts the FastAPI application using Uvicorn.

**Important:** The project has been tested through local API execution. Docker-based deployment has not yet been verified end to end.

## Build and Run

Run the following commands from the repository root:

Build the Docker image:

```bash
docker build -t banking77-api .
```

Start the container:

```bash
docker run --rm -p 8000:8000 banking77-api
```

If the image builds and the container starts successfully, the API should be accessible at:

`http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

You can submit prediction requests through Swagger UI or use the `/predict` endpoint directly.

## GPU and CUDA Compatibility

The current Dockerfile explicitly installs a CUDA 13.0 PyTorch wheel. However, it does not configure NVIDIA Container Toolkit or request GPU access through the Docker run command.

A CUDA-enabled PyTorch installation does not automatically provide GPU access inside a container.

For CPU deployment, use a CPU-compatible PyTorch installation and verify that the application and model run correctly.

For GPU deployment, verify compatibility among:

- The host NVIDIA driver.
- Docker's NVIDIA container runtime configuration.
- CUDA user-space libraries.
- The installed PyTorch build.

Do not assume that the current Dockerfile is portable across CPU-only and GPU-enabled environments.

## Dependency Management and Image Size

The repository manages dependencies through both `requirements.txt` and `pyproject.toml`.

The current Dockerfile:

- Installs PyTorch separately.
- Installs packages from `requirements.txt`.
- Does not install the project using `pip install -e .`.
- Does not provide a complete, unified dependency lockfile.

The PyTorch installation and other dependencies should be reviewed together to avoid version conflicts.

The model artifacts are also copied into the Docker image. This increases the image size and can make image distribution slower.

## Verification Before Deployment

Before considering the Dockerfile ready for deployment, perform the following checks:

1. Build the image from a clean environment.
2. Start the container successfully.
3. Confirm that the model artifacts are present inside the container.
4. Send a real `POST /predict` request.
5. Verify that inference works on the intended CPU or GPU runtime.
6. Measure image size, container startup time, and inference latency.

Additional production considerations may include:

- Health-check endpoints.
- Resource limits.
- Structured logging and monitoring.
- Environment-specific configuration.
- Model artifact versioning.
- Secure API access and deployment-specific networking.

These features are not claimed as implemented in the current project.

## Model Storage

The current Dockerfile copies the fine-tuned DistilBERT model into the Docker image.

This makes the image self-contained with respect to the model artifacts, but it has two trade-offs:

- The image becomes larger.
- Updating the model requires rebuilding the image.

For larger models or more frequently updated artifacts, mounting a model volume or using an external artifact store may be more appropriate.
