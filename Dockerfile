FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    GOFISH_TORCH_THREADS=1 \
    GOFISH_STORAGE_BACKEND=firestore \
    GOFISH_SECURE_COOKIES=1 \
    GOFISH_TRUST_PROXY=1 \
    GOFISH_MAX_ACTIVE_ROOMS=5 \
    GOFISH_MAX_TOTAL_ROOMS=20 \
    GOFISH_MAX_BOT_WORKERS=1 \
    GOFISH_REQUIRE_ROOM_FOR_LAB=1 \
    PORT=8080

WORKDIR /app

COPY requirements.txt requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-cloud.txt \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"

COPY app.py ./
COPY bots/ ./bots/
COPY game/ ./game/
COPY ml/ ./ml/
COPY models/ ./models/
COPY static/ ./static/
COPY templates/ ./templates/

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

CMD ["sh", "-c", "exec gunicorn --workers 1 --threads 8 --timeout 30 --bind 0.0.0.0:${PORT:-8080} app:app"]
