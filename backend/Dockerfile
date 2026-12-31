# Build từ gốc repo: docker compose build backend
# Cần data/processed/ đã tạo bằng scripts/indexing/run_ingestion.py. Đổi alias Qdrant thì phải build lại image.
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 API_HOST=0.0.0.0

# Giữ đúng bố cục repo: code tìm data/processed ở thư mục cha của backend/.
WORKDIR /app/backend

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/main.py backend/config.yaml ./
COPY backend/scripts/cleanup_expired.py scripts/
COPY data/processed/processed_chunks.jsonl data/processed/ingestion_manifest.json /app/data/processed/
COPY backend/src src/

RUN useradd --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --start-interval=3s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["python", "main.py"]
