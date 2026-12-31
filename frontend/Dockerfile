FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py ./
COPY .streamlit .streamlit/
COPY src src/

RUN useradd --uid 1000 --create-home app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=3s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]

# Một worker: phiên Streamlit và mã trao cookie nằm trong bộ nhớ tiến trình.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8501"]
