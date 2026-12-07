FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/hf-cache

# CPU-only PyTorch first (much smaller than the default CUDA build)
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 \
    torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements.txt

COPY src ./src

EXPOSE 8000
CMD ["uvicorn", "rageval.api:app", "--host", "0.0.0.0", "--port", "8000"]
