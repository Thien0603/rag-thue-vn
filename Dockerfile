# Dockerfile cho RAG Thuế Việt Nam v2 (mặc định tối ưu 512MB RAM cho Render Free / Cloud nhẹ)
# Nếu chạy trên máy có >= 2GB RAM và muốn bật Hybrid ONNX:
#   docker build --build-arg REQ_FILE=requirements.txt -t rag-thue-v2 .
FROM python:3.10-slim

ARG REQ_FILE=requirements-cloud.txt

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENABLE_DENSE=false \
    LLM_BACKEND=extractive \
    HOST=0.0.0.0 \
    PORT=7860 \
    FASTEMBED_CACHE_PATH=/tmp/fastembed_cache \
    HF_HOME=/tmp/hf_cache

COPY requirements.txt requirements-cloud.txt ./
RUN pip install --no-cache-dir -r ${REQ_FILE}

COPY app ./app
COPY web ./web
COPY data/index ./data/index
RUN mkdir -p /app/data/uploads /tmp/fastembed_cache /tmp/hf_cache \
    && chmod -R 777 /app/data /tmp/fastembed_cache /tmp/hf_cache

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
