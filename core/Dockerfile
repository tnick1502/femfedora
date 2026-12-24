# Сборка из корня репозитория:  docker build -f core/Dockerfile -t femcore .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/core:/app \
    FEMCORE_KB=/app/core/knowledge FEMCORE_RULES_ROOT=/app
WORKDIR /app

COPY core/requirements.txt core/requirements.txt
RUN pip install --no-cache-dir -r core/requirements.txt

# Калькуляторы clinical_rules — часть версии движка (engine_version считает и их хэш).
COPY src/__init__.py src/__init__.py
COPY src/clinical_rules src/clinical_rules
COPY core/pregnancy_core core/pregnancy_core
COPY core/knowledge core/knowledge

RUN chmod -R a+rX core src && useradd --system --uid 10001 femcore
USER femcore
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "pregnancy_core.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
