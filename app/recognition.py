"""Finds the hands in a picture and reads the sign they make."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions, vision

MODELS = Path(__file__).resolve().parent.parent / "models"
# Below this the reader stays silent: a wrong letter is worse than a missing one.
SURE = 0.6
WRIST, MIDDLE_KNUCKLE = 0, 9

# Across and down as fractions of the picture, and depth on the same scale as across.
Point = tuple[float, float, float]
Picture = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class Recognition:
    sign: str | None = None
    confidence: float = 0.0
    hands: list[list[Point]] = field(default_factory=list)


class Recogniser:
    def __init__(self) -> None:
        # Read by Python: MediaPipe's own file loader fails on some Windows paths.
        hand_model = (MODELS / "hand_landmarker.task").read_bytes()
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=hand_model), num_hands=2
            )
        )
        self._reader: Any = ort.InferenceSession(
            str(MODELS / "signs.onnx"), providers=["CPUExecutionProvider"]
        )
        self._labels = (MODELS / "labels.txt").read_text(encoding="utf-8").splitlines()

    def recognise(self, image: Picture) -> Recognition:
        """Returns the 21 joints of each hand and the sign the nearest hand makes."""
        found = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image))
        hands: list[list[Point]] = [
            [(round(joint.x, 4), round(joint.y, 4), round(joint.z, 4)) for joint in hand]
            for hand in found.hand_landmarks
        ]
        if not hands:
            return Recognition()
        aspect = image.shape[1] / image.shape[0]
        nearest = max(hands, key=lambda hand: palm_length(hand, aspect))
        sign, confidence = self.read(nearest, aspect)
        return Recognition(sign, confidence, hands)

    def read(self, hand: list[Point], aspect: float) -> tuple[str | None, float]:
        # The reader sees only where the joints are, never the picture, so the room, the light and
        # the colour of the skin cannot mislead it.
        joints = np.array([[(x * aspect, y) for x, y, _ in hand]], np.float32)
        scores = self._reader.run(None, {"joints": joints})[0][0]
        best = int(scores.argmax())
        confidence = float(scores[best])
        # The last score, which has no label, stands for "none of these signs".
        known = best < len(self._labels) and confidence >= SURE
        return (self._labels[best] if known else None), confidence


def palm_length(hand: list[Point], aspect: float) -> float:
    (x1, y1, _), (x2, y2, _) = hand[WRIST], hand[MIDDLE_KNUCKLE]
    return math.hypot((x2 - x1) * aspect, y2 - y1)
