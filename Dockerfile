# -*- mode: dockerfile; coding: utf-8; fill-column: 80; -*-
FROM python:3.13-slim-bullseye AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --compile-bytecode --no-dev --no-editable --no-install-project
ADD . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --compile-bytecode

FROM python:3.13-slim
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=builder --chown=app:app /app/model/model.onnx /model/model.onnx
COPY --from=builder --chown=app:app /app/model/model.onnx.data /model/model.onnx.data
CMD ["/app/.venv/bin/start_server", "--host", "0.0.0.0", "--port", "8080"]
