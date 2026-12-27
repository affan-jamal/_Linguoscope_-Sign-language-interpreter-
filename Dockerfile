FROM python:3.13-slim AS build
RUN pip install --no-cache-dir --root-user-action=ignore uv==0.14.0
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

FROM python:3.13-slim
# MediaPipe and OpenCV link against these libraries. The app never needs pip, whose bundled
# packages would only add security findings.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libegl1 libgl1 libgles2 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip uninstall --yes --root-user-action=ignore pip \
    && useradd --system --uid 10001 --no-create-home app
WORKDIR /srv
COPY --from=build /srv/.venv .venv
COPY models models
COPY app app
# Matplotlib, which MediaPipe imports, wants a folder it can write to. ONNX Runtime reports usage
# to Microsoft unless it is told not to.
ENV ORT_DISABLE_TELEMETRY=1 PATH=/srv/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/matplotlib
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--no-server-header", "--limit-concurrency", "100"]
