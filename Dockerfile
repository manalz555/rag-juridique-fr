FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    RAG_DATA_DIR=/app/data \
    RAG_RESULTS_DIR=/app/results

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir .

COPY app ./app
COPY scripts ./scripts
COPY results ./results

EXPOSE 8000 8501
CMD ["uvicorn", "rag_juridique.api:app", "--host", "0.0.0.0", "--port", "8000"]
