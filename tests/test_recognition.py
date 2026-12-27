import json
from pathlib import Path

import pytest

from app.recognition import MODELS, Point, Recogniser

STATIC = Path(__file__).parent.parent / "app/static"
POSES: dict[str, list[tuple[int, int, int]]] = json.loads((STATIC / "poses.json").read_text())


@pytest.fixture(scope="module")
def recogniser() -> Recogniser:
    return Recogniser()


def place(pose: list[tuple[int, int, int]], size: float = 0.1, flip: int = 1) -> list[Point]:
    scale = size / 100
    return [(0.5 + flip * x * scale, 0.5 + y * scale, z * scale) for x, y, z in pose]


@pytest.mark.parametrize("sign", POSES)
def test_every_sign_is_read_from_its_own_pose(recogniser: Recogniser, sign: str) -> None:
    assert recogniser.read(place(POSES[sign]), 1)[0] == sign


def test_distance_hand_and_picture_shape_do_not_matter(recogniser: Recogniser) -> None:
    near, far = place(POSES["L"], 0.2), place(POSES["L"], 0.02)
    other_hand = place(POSES["L"], 0.1, flip=-1)
    in_wide_picture = [(0.5 + (x - 0.5) / 2, y, z / 2) for x, y, z in near]
    assert recogniser.read(near, 1)[1] == pytest.approx(recogniser.read(far, 1)[1], abs=1e-3)
    assert recogniser.read(in_wide_picture, 2)[1] == pytest.approx(recogniser.read(near, 1)[1])
    assert recogniser.read(other_hand, 1)[0] == "L"


def test_something_that_is_no_hand_stays_unread(recogniser: Recogniser) -> None:
    assert recogniser.read([(0.5, 0.5, 0.0)] * 21, 1)[0] is None


def test_page_shows_the_signs_the_model_knows() -> None:
    labels = (MODELS / "labels.txt").read_text().splitlines()
    casts = {path.stem.replace("-", " ") for path in (STATIC / "signs").glob("*.webp")}
    assert labels == list(POSES)
    assert set(labels) == casts
