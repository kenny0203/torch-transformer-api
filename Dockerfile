# Two-stage build: train in the builder, ship only runtime + weights.
FROM python:3.11-slim AS builder

WORKDIR /build
ENV PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY train.py .

# Bake a checkpoint into the image so the container is self-contained. The
# original Dockerfile COPYed ./artifacts, which is gitignored -- so a clean
# clone could never build.
ARG TRAIN_EPOCHS=20
RUN python train.py --epochs ${TRAIN_EPOCHS} --out /build/artifacts/model.pt


FROM python:3.11-slim AS runtime

# Run unprivileged.
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CKPT_PATH=/app/artifacts/model.pt

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder --chown=appuser:appuser /build/artifacts /app/artifacts
COPY --chown=appuser:appuser app /app/app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
