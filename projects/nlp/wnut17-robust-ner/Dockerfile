FROM banking77-api:latest

WORKDIR /opt/wnut17

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY src/ ./src/
COPY artifacts/bert_wnut17/ ./artifacts/bert_wnut17/

EXPOSE 8000

CMD ["uvicorn", "wnut_ner.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]