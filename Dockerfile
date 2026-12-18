FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install --no-deps .

ENTRYPOINT ["weather-pipeline"]
CMD ["run", "--config", "configs/pipeline.yaml", "--synthetic"]
