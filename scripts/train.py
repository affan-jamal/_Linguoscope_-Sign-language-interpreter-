# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mediapipe>=1.5", "numpy", "onnx", "onnxruntime", "onnxscript", "pillow", "torch"]
# ///
"""Makes models/signs.onnx from pictures of hands.

    uv run scripts/train.py pictures            # writes the model
    uv run scripts/train.py pictures --test Ana # trains without Ana and scores on Ana

The folder holds one folder for each person or data set, and in each of those one for each letter:
pictures/Ana/A/1.jpg. All letters except J and Z are needed. The model learns only from the joints
MediaPipe finds, so rooms and skin colours do not matter, but many different hands do.

The model in this repository learned from the ASLNow! and asl_letters data sets and from pictures
of the author's own hand, which are private. Other pictures give another model, so test it.
"""

import argparse
from pathlib import Path

import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image
from torch import nn

MODELS = Path(__file__).resolve().parent.parent / "models"
LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")
LABELS = [*LETTERS, "Hi", "I Love You"]
HI, LOVE, NONE = len(LETTERS), len(LETTERS) + 1, len(LABELS)
SURE = 0.6  # The same limit as in app/recognition.py.

# Distances the reader looks at: from the thumb to everything, between fingertips, and each
# fingertip to its knuckle and to the wrist.
PAIRS = [(4, k) for k in range(5, 19)] + [(k, 0) for k in (4, 8, 12, 16, 20)]
PAIRS += [(8, 12), (7, 11), (6, 10), (12, 16), (16, 20), (10, 14), (3, 6), (3, 10), (3, 14)]
PAIRS += [(8, 5), (12, 9), (16, 13), (20, 17)]
ALONG_PALM = [4, 3, 6, 8, 10, 12, 14, 16, 18, 20]


def read_joints(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """The joints (n, 21, 3) and the letters of all pictures of one person."""
    model = (MODELS / "hand_landmarker.task").read_bytes()
    options = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_buffer=model))
    joints, letters = [], []
    with vision.HandLandmarker.create_from_options(options) as finder:
        for number, letter in enumerate(LETTERS):
            for path in sorted((folder / letter).glob("*")):
                pixels = np.array(Image.open(path).convert("RGB"))
                found = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
                if found.hand_landmarks:
                    wide = pixels.shape[1] / pixels.shape[0]
                    joints.append([(p.x * wide, p.y, p.z * wide) for p in found.hand_landmarks[0]])
                    letters.append(number)
    print(f"{folder.name}: found a hand in {len(joints)} pictures", flush=True)
    return np.array(joints, np.float32).reshape(-1, 21, 3), np.array(letters, int)


def same_size(joints: np.ndarray) -> np.ndarray:
    joints = joints - joints[:, :1]
    flat = joints[:, :, :2]
    size = np.sqrt(((flat - flat.mean(1, keepdims=True)) ** 2).sum(2)).mean(1)
    return joints / size[:, None, None]


def rotate(points: np.ndarray, angle: float, around: np.ndarray) -> np.ndarray:
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    return np.column_stack([(points[:, :2] - around[:2]) @ turn + around[:2], points[:, 2]])


def lay_onto(hand: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Moves, turns, scales and if needed mirrors a hand until its palm lies on the other palm."""
    target = other[:, 0] + 1j * other[:, 1]
    palm, best = [0, 5, 17], None
    for x, y in ((hand[:, 0], hand[:, 1]), (hand[:, 0], -hand[:, 1])):
        points = x + 1j * y
        a, b = points[palm] - points[palm].mean(), target[palm] - target[palm].mean()
        moved = (points - points[palm].mean()) * (b * a.conj()).sum() / (abs(a) ** 2).sum()
        moved += target[palm].mean()
        error = abs(moved[palm] - target[palm]).sum()
        if best is None or error < best[0]:
            best = (error, moved)
    return np.column_stack([best[1].real, best[1].imag, hand[:, 2]])


class MadeUp:
    """Signs without recordings, put together from fingers of other letters, and hands that mean
    nothing, from which the reader learns to stay silent."""

    THUMB, FIRST, ALL = slice(1, 5), slice(6, 9), slice(0, 21)

    def __init__(self, joints: np.ndarray, letters: np.ndarray, seed: int) -> None:
        self.joints, self.letters = same_size(joints), letters
        self.rng = np.random.default_rng(seed)

    def pick(self, choices: str) -> np.ndarray:
        letter = LETTERS.index(choices[self.rng.integers(len(choices))])
        return self.joints[self.rng.choice(np.flatnonzero(self.letters == letter))].copy()

    def swap(self, hand: np.ndarray, donors: str, finger: slice, share: float = 1) -> np.ndarray:
        donor = lay_onto(self.pick(donors), hand)
        hand[finger] = hand[finger] * (1 - share) + donor[finger] * share
        return hand

    def open_hand(self, spread: float) -> np.ndarray:
        hand = self.pick("B")
        (ax, ay), (bx, by) = hand[5, :2] - hand[0, :2], hand[17, :2] - hand[0, :2]
        side = 1 if ax * by - ay * bx >= 0 else -1
        for knuckle, angle in ((5, -0.22), (9, -0.06), (13, 0.1), (17, 0.3)):
            finger = slice(knuckle + 1, knuckle + 4)
            by_angle = side * (angle * spread + self.rng.normal(0, 0.04))
            hand[finger] = rotate(hand[finger], by_angle, hand[knuckle])
        return hand

    def other_gesture(self) -> np.ndarray:
        choice = self.rng.integers(4)
        if choice == 0:  # Four fingers up, thumb folded in.
            return self.open_hand(self.rng.uniform(0.5, 1.3))
        if choice == 1:  # Horns.
            return self.swap(self.pick("I"), "D", self.FIRST)
        if choice == 2:  # Two fingers and the thumb.
            return self.swap(self.pick("V"), "L", self.THUMB)
        hand = self.swap(self.pick("AS"), "Y", self.THUMB)  # Thumbs up and down.
        return rotate(hand, self.rng.choice([-1, 1]) * self.rng.uniform(1.1, 1.9), hand[0])

    def relaxed(self) -> np.ndarray:
        hand = self.swap(self.pick("BCO"), "SAEC", self.ALL, self.rng.uniform(0.15, 0.7))
        if self.rng.random() < 0.6:
            hand = self.swap(hand, "BLC", self.THUMB, 0.6)
        up = hand[9] - hand[0]
        angle = np.pi / 2 - np.arctan2(up[1], up[0]) + self.rng.normal(0, 0.5)
        return rotate(hand, angle, hand[0])

    def between_letters(self) -> np.ndarray:
        for _ in range(20):
            a, b = self.rng.choice(LETTERS, 2, replace=False)
            hand = self.pick(a)
            other = lay_onto(self.pick(b), hand)
            if np.hypot(*(hand - other)[:, :2].T).mean() > 0.55:  # Similar letters stay letters.
                break
        share = self.rng.uniform(0.35, 0.65)
        return hand * (1 - share) + other * share

    def make(self, rounds: int) -> tuple[np.ndarray, np.ndarray]:
        made, labels = [], []
        for _ in range(rounds):
            for _ in range(3):
                spread = self.rng.uniform(0.15, 1.3)
                made.append(self.swap(self.open_hand(spread), "LY", self.THUMB))
            made += [self.swap(self.pick("Y"), "DL", self.FIRST) for _ in range(2)]
            made += [self.other_gesture() for _ in range(3)]
            made += [self.relaxed() for _ in range(2)]
            made += [self.between_letters() for _ in range(2)]
            labels += [HI] * 3 + [LOVE] * 2 + [NONE] * 7
        return np.array(made, np.float32), np.array(labels)


class Reader(nn.Module):
    """Scores for all labels and "none", from joints in any place and at any size."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("first", torch.tensor([a for a, _ in PAIRS]))
        self.register_buffer("second", torch.tensor([b for _, b in PAIRS]))
        self.register_buffer("along", torch.tensor(ALONG_PALM))
        self.layers = nn.Sequential(
            *self.layer(42 + len(PAIRS) + len(ALONG_PALM) + 3, 256),
            *self.layer(256, 128),
            nn.Linear(128, NONE + 1),
        )

    @staticmethod
    def layer(size: int, out: int) -> list[nn.Module]:
        return [nn.Linear(size, out), nn.LayerNorm(out), nn.GELU(), nn.Dropout(0.2)]

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        def direction(a: int, b: int, least: float) -> torch.Tensor:
            line = at[:, b] - at[:, a]
            return line / line.pow(2).sum(1, keepdim=True).sqrt().clamp(min=least)

        at = joints - joints[:, :1]
        size = (at - at.mean(1, keepdim=True)).pow(2).sum(2).sqrt().mean(1).clamp(min=1e-4)
        at = at / size[:, None, None]
        far = (at[:, self.first] - at[:, self.second]).pow(2).sum(2).add(1e-9).sqrt()
        across = ((at[:, self.along] - at[:, 5:6]) * direction(5, 17, 0.15)[:, None]).sum(2)
        # Which of the first two fingers lies in front tells R from U.
        crossed = ((at[:, 10:13] - at[:, 6:9]) * direction(5, 9, 0.05)[:, None]).sum(2) * 3
        return self.layers(torch.cat([at.flatten(1), far, across, crossed], 1))


class Together(nn.Module):
    def __init__(self, readers: list[Reader]) -> None:
        super().__init__()
        self.readers = nn.ModuleList(readers)

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        return torch.stack([reader(joints).softmax(1) for reader in self.readers]).mean(0)


def vary(joints: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """The same hands from other angles, as the other hand, and found less exactly."""
    count = len(joints)

    def spread(limit: float) -> torch.Tensor:
        return (torch.rand(count, generator=rng) * 2 - 1) * limit

    for i, j in ((0, 2), (1, 2), (0, 1)):
        angle, turn = spread(0.45), torch.eye(3).repeat(count, 1, 1)
        turn[:, i, i] = turn[:, j, j] = angle.cos()
        turn[:, i, j], turn[:, j, i] = -angle.sin(), angle.sin()
        joints = joints @ turn
    mirrored = 1 - 2 * (torch.rand(count, generator=rng) < 0.5).float()
    joints = joints[:, :, :2].clone()
    joints[:, :, 0] *= ((1 + spread(0.1)) * mirrored)[:, None]
    return joints + torch.randn(joints.shape, generator=rng) * 0.018


def train(people: list[tuple[np.ndarray, np.ndarray]], seed: int, steps: int) -> Reader:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    everyone = np.concatenate([j for j, _ in people]), np.concatenate([k for _, k in people])
    sets = [(same_size(j), k) for j, k in people] + [MadeUp(*everyone, seed).make(330)]
    joints = torch.tensor(np.concatenate([j for j, _ in sets]))
    labels = torch.tensor(np.concatenate([k for _, k in sets]))
    # Each person counts the same within a letter, so one with many pictures cannot take over.
    weights = np.concatenate([1 / np.bincount(k, minlength=NONE + 1)[k] for _, k in sets])
    weights = torch.tensor(weights)
    weights[labels == NONE] *= 3
    weights[(labels == HI) | (labels == LOVE)] *= 1.5
    reader = Reader()
    optimiser = torch.optim.AdamW(reader.parameters(), 2e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 5e-3, total_steps=steps)
    for _ in range(steps):
        batch = torch.multinomial(weights, 384, replacement=True, generator=rng)
        scores = reader(vary(joints[batch], rng))
        loss = nn.functional.cross_entropy(scores, labels[batch], label_smoothing=0.05)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    print(f"Trained reader {seed + 1}, last loss {loss.item():.2f}", flush=True)
    return reader.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pictures", type=Path)
    parser.add_argument(
        "--test", metavar="NAME", help="train without this person and score on them"
    )
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--out", type=Path, default=MODELS / "signs.onnx")
    options = parser.parse_args()

    names = sorted(path.name for path in options.pictures.iterdir() if path.is_dir())
    people = {name: read_joints(options.pictures / name) for name in names}
    test = people.pop(options.test) if options.test else None
    known = {int(k) for _, letters in people.values() for k in letters}
    if missing := [letter for i, letter in enumerate(LETTERS) if i not in known]:
        raise SystemExit(f"No hands found to learn these letters from: {' '.join(missing)}")

    # Four readers that vote make fewer mistakes than one.
    reader = Together([train(list(people.values()), seed, options.steps) for seed in range(4)])
    if test:
        with torch.no_grad():
            sure, best = reader(torch.tensor(test[0][:, :, :2])).max(1)
        said, right = ((sure >= SURE) & (best != NONE)).numpy(), best.numpy() == test[1]
        shares = [(said & right).mean(), (said & ~right).mean(), (~said).mean()]
        print("{}: {:.1%} right, {:.1%} wrong, {:.1%} silent".format(options.test, *shares))
        return
    torch.onnx.export(
        reader.eval(),
        (torch.randn(1, 21, 2),),
        options.out,
        input_names=["joints"],
        output_names=["scores"],
        opset_version=18,
        external_data=False,
        dynamo=True,
    )
    options.out.with_name("labels.txt").write_text("\n".join(LABELS) + "\n", newline="\n")
    print(f"Wrote {options.out}")


if __name__ == "__main__":
    main()
