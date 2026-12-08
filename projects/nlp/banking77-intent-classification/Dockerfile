
FROM python:3.13-slim

WORKDIR / app

COPY requirements.txt .

RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

COPY artifacts/transformer/distilbert-banking77-best-colab/distilbert-banking77-best/ ./artifacts/transformer/distilbert-banking77-best-colab/distilbert-banking77-best/

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
