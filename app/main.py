import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.requests import ClientDisconnect

from app.recognition import Picture, Recogniser, Recognition

logger = logging.getLogger("uvicorn.error")

MAX_BYTES = 1_000_000
MAX_SIDE = 1280
MAX_SCANS = 20
MAX_WAIT_SECONDS = 2

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; object-src 'none'; base-uri 'none'; "
        "form-action 'none'; frame-ancestors 'none'"
    ),
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.recogniser = Recogniser()
    app.state.lock = Lock()
    logger.info("Models loaded")
    yield


docs_url = "/docs" if os.getenv("ENABLE_DOCS") == "true" else None
app = FastAPI(title="Linguoscope", lifespan=lifespan, docs_url=docs_url, redoc_url=None)


@app.middleware("http")
async def add_security_headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        # Swagger UI loads its scripts from a CDN, so the local-only docs page goes without a CSP.
        if name != "Content-Security-Policy" or request.url.path != docs_url:
            response.headers[name] = value
    return response


@app.exception_handler(ClientDisconnect)
async def ignore_dropped_upload(request: Request, error: Exception) -> Response:
    # Nobody is left to answer. Without this, every dropped upload logs a full traceback.
    return Response(status_code=400)


async def read_limited(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "The picture is larger than 1 MB.")
    return bytes(body)


def decode(data: bytes) -> Picture:
    # Cameras write 1 scan and progressive pictures about 10. A 1 MB file can hold 99,000, and
    # unpacking those keeps a processor busy for over ten seconds.
    if data.count(b"\xff\xda") > MAX_SCANS:
        raise HTTPException(422, "The picture has too many scans.")
    try:
        # Opening reads only the header, so an oversized picture is refused before it is unpacked.
        with Image.open(BytesIO(data), formats=["JPEG"]) as picture:
            if max(picture.size) > MAX_SIDE:
                raise HTTPException(413, f"The picture is larger than {MAX_SIDE} pixels.")
            return np.array(picture.convert("RGB"))
    except Image.DecompressionBombError as error:
        raise HTTPException(413, f"The picture is larger than {MAX_SIDE} pixels.") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise HTTPException(422, "The body is not a readable JPEG picture.") from error


def recognise(app: FastAPI, data: bytes) -> Recognition:
    # shortcut: MediaPipe is not thread-safe, so each process reads one picture at a time.
    # Unpacking waits its turn too, which keeps memory use flat. Raise WEB_CONCURRENCY when the
    # server starts answering 503.
    if not app.state.lock.acquire(timeout=MAX_WAIT_SECONDS):
        raise HTTPException(503, "The server is busy.", headers={"Retry-After": "1"})
    try:
        recogniser: Recogniser = app.state.recogniser
        return recogniser.recognise(decode(data))
    finally:
        app.state.lock.release()


@app.get("/healthz")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post(
    "/api/v1/recognise",
    openapi_extra={"requestBody": {"required": True, "content": {"image/jpeg": {}}}},
)
async def recognise_picture(request: Request) -> Recognition:
    """Reads the sign in one JPEG picture sent as the raw request body. Nothing is stored."""
    return await run_in_threadpool(recognise, request.app, await read_limited(request))


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
