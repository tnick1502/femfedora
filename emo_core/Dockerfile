FROM python:3.12-slim AS build
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 POETRY_VIRTUALENVS_CREATE=false
WORKDIR /app
RUN pip install --no-cache-dir poetry==2.1.3
RUN python -m venv --without-pip /opt/emo-venv
ENV VIRTUAL_ENV=/opt/emo-venv PATH="/opt/emo-venv/bin:$PATH"
COPY pyproject.toml poetry.lock ./
RUN poetry install --only main --no-root --no-interaction
COPY . .
RUN poetry install --only-root --no-interaction

FROM python:3.12-slim
RUN python -m pip uninstall --yes pip && useradd --uid 10001 --create-home emo
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 VIRTUAL_ENV=/opt/emo-venv PATH="/opt/emo-venv/bin:$PATH"
WORKDIR /app
COPY --from=build /opt/emo-venv /opt/emo-venv
COPY --from=build --chown=emo:emo /app /app
USER emo
EXPOSE 8000
CMD ["uvicorn", "emo_core.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
