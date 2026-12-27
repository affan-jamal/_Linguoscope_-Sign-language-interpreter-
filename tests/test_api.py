import asyncio
from collections.abc import Iterator, MutableMapping
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main

URL = "/api/v1/recognise"
PHOTO = Path(__file__).parent / "letter_l.jpg"


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    with TestClient(main.app) as client:
        yield client


def encode(picture: Image.Image, kind: str = "JPEG") -> bytes:
    buffer = BytesIO()
    picture.convert("RGB").save(buffer, kind)
    return buffer.getvalue()


def test_reads_a_real_photo(client: TestClient) -> None:
    body = client.post(URL, content=PHOTO.read_bytes()).json()
    assert body["sign"] == "L"
    assert body["confidence"] > 0.9
    assert [len(hand) for hand in body["hands"]] == [21]


def test_picture_without_a_hand(client: TestClient) -> None:
    response = client.post(URL, content=encode(Image.new("RGB", (640, 480), "gray")))
    assert response.status_code == 200
    assert response.json() == {"sign": None, "confidence": 0.0, "hands": []}


SMALL = Image.new("RGB", (64, 64))


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (b"", 422),
        (b"not a picture", 422),
        (encode(SMALL, "PNG"), 422),
        (encode(Image.effect_noise((640, 480), 50))[:5000], 422),
        (encode(SMALL) + b"\xff\xda" * main.MAX_SCANS, 422),
        (b"x" * (main.MAX_BYTES + 1), 413),
        (encode(Image.new("RGB", (main.MAX_SIDE + 1, 10))), 413),
        # A small file whose header claims 65,000 x 65,000 pixels.
        (encode(SMALL).replace(b"\x08\x00\x40\x00\x40", b"\x08\xfd\xe8\xfd\xe8"), 413),
    ],
    ids=["empty", "text", "png", "cut off", "too many scans", "too many bytes", "too wide", "bomb"],
)
def test_bad_pictures_are_refused(client: TestClient, body: bytes, status: int) -> None:
    assert client.post(URL, content=body).status_code == status


def test_busy_server_says_so(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "MAX_WAIT_SECONDS", 0)
    with main.app.state.lock:
        response = client.post(URL, content=encode(SMALL))
    assert response.status_code == 503
    assert response.headers["retry-after"] == "1"


def test_dropped_upload_is_not_an_error(client: TestClient) -> None:
    async def receive() -> dict[str, str]:
        return {"type": "http.disconnect"}

    sent: list[MutableMapping[str, Any]] = []

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": URL, "headers": [], "query_string": b""}
    asyncio.run(main.app(scope, receive, send))
    assert sent[0]["status"] == 400


def test_page_and_health(client: TestClient) -> None:
    page = client.get("/")
    assert "Linguoscope" in page.text
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/docs").status_code == 404
