"""Shared test support: small parameterized energies and float64 loop construction."""

import hashlib
import os
import random
from pathlib import Path

import torch
from torch import Tensor, nn

from equipoise.config import ThinkingConfig
from equipoise.energy.energy import EnergyModel
from equipoise.energy.thinking import ThinkingLoop
from equipoise.tasks.characters import Vocabulary
from equipoise.tasks.mnist import ImageData, make_data
from equipoise.tasks.text8 import (
    FAST_SPLIT,
    SYMBOLS,
    TEXT8_FILE,
    MappedText,
    Text8Data,
    TrainingSplits,
    load_text8,
    load_training_splits,
)

CPU = torch.device("cpu")
"""The device of the CPU tests."""


def float64_loop(config: ThinkingConfig) -> ThinkingLoop:
    """A ThinkingLoop whose α is created in float64, so that values such as 0.2 are exact
    to float64 precision rather than rounded to float32 first."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        return ThinkingLoop(config)
    finally:
        torch.set_default_dtype(previous)


class TanhEnergy(EnergyModel):
    """E(x, y) = w_2 · tanh(W_1 [x; y] + b_1), applied independently to every leading index.

    Works for candidates (B, D) with context (B, C), and for sequences (B, S, D) with context
    (B, S, C), where it gives one energy per position. tanh gives non-zero third derivatives,
    so second-order gradients are exercised.
    """

    candidate_event_dims = 1

    def __init__(self, context_dim: int, candidate_dim: int, hidden: int, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.hidden = nn.Parameter(
            torch.randn(hidden, context_dim + candidate_dim, generator=generator) / 2
        )
        self.bias = nn.Parameter(torch.randn(hidden, generator=generator) / 2)
        self.output = nn.Parameter(torch.randn(hidden, generator=generator))

    def energy(self, context: Tensor | None, encoded: Tensor) -> Tensor:
        features = torch.cat([context, encoded], dim=-1)
        return torch.tanh(features @ self.hidden.T + self.bias) @ self.output


class TransformedTanhEnergy(TanhEnergy):
    """TanhEnergy with a learnable elementwise affine map after every step.

    Stands in for the text candidate RMSNorm (method.md section 4.1): a post-step transform
    with its own parameters.
    """

    def __init__(self, context_dim: int, candidate_dim: int, hidden: int, seed: int) -> None:
        super().__init__(context_dim, candidate_dim, hidden, seed)
        generator = torch.Generator().manual_seed(seed + 1)
        self.scale = nn.Parameter(1 + 0.1 * torch.randn(candidate_dim, generator=generator))
        self.shift = nn.Parameter(0.1 * torch.randn(candidate_dim, generator=generator))

    def after_step(self, candidate: Tensor) -> Tensor:
        return candidate * self.scale + self.shift


def synthetic_images() -> ImageData:
    """Bright squares at random positions on a dark background, 28 x 28 pixels."""
    generator = torch.Generator().manual_seed(0)
    images = torch.zeros(160, 28, 28, dtype=torch.uint8)
    corners = torch.randint(0, 20, (160, 2), generator=generator)
    for image, (row, column) in zip(images, corners.tolist(), strict=True):
        image[row : row + 8, column : column + 8] = 255
    return make_data(images[:128], images[128:], validation_size=32, seed=0)


SYNTHETIC_TEXT8 = "EQUIPOISE_SYNTHETIC_TEXT8"
"""Set to 1 to use the synthetic text even where `data/text8` is present, as continuous
integration, which has no data, does."""


def fast_text8_splits() -> tuple[TrainingSplits, Text8Data]:
    """The fast tier's data: the first 100 000 characters of text8, cut 90 000 / 5 000 / 5 000,
    when `data/text8` is present; otherwise a synthetic text of the same size over the 27
    symbols, so that the tests always run. The training and validation splits without the test
    split, and all three.

    The synthetic text is seeded: words of 2 to 7 letters from a lexicon of 3 000, the letters
    of each word drawn with weights 0.8^rank and the words with Zipf weights 1 / rank, then
    every single letter as a rare word. Like text, it has rare character pairs, so the 2-gram
    model of its training split has singletons and a positive discount (C3's judge refuses a
    discount of 0, `experiments/selection_v11.py`)."""
    directory = Path(__file__).resolve().parents[1] / "data" / "text8"
    novel = Path(__file__).resolve().parents[1] / "data" / "text" / "raw"
    present = (directory / TEXT8_FILE).exists() and novel.exists()
    if present and os.environ.get(SYNTHETIC_TEXT8) != "1":
        return load_training_splits(directory, True), load_text8(directory, novel, True)
    generator = random.Random(8)
    letters = SYMBOLS[1:]
    letter_weights = [0.8**rank for rank in range(len(letters))]
    lexicon = [
        "".join(generator.choices(letters, letter_weights, k=generator.randint(2, 7)))
        for _ in range(3000)
    ] + list(letters)
    word_weights = [1 / (rank + 1) for rank in range(len(lexicon))]
    words, size = [], 0
    while size < sum(FAST_SPLIT):
        word = generator.choices(lexicon, word_weights)[0]
        words.append(word)
        size += len(word) + 1
    text = (" " + " ".join(words))[: sum(FAST_SPLIT)]
    train, validation = text[: FAST_SPLIT[0]], text[FAST_SPLIT[0] : FAST_SPLIT[0] + FAST_SPLIT[1]]
    test = text[FAST_SPLIT[0] + FAST_SPLIT[1] :]
    vocabulary = Vocabulary.of(train)
    assert vocabulary.characters == SYMBOLS
    sha256 = hashlib.sha256(text.encode()).hexdigest()
    ood = MappedText(test[:2000], 2000, 0)
    return (
        TrainingSplits(vocabulary, train, validation, sha256),
        Text8Data(vocabulary, train, validation, test, ood, sha256),
    )


def unconfigure():
    """Every setting `configure_cuda` applies set to another value first: nondeterministic
    algorithms with warn_only, cuDNN benchmarking on and not deterministic, and TF32 allowed in
    each of the five `fp32_precision` settings of PyTorch 2.15 (which exist on the CPU too)."""
    torch.use_deterministic_algorithms(False, warn_only=True)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = True, False
    torch.backends.fp32_precision = "tf32"
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"
    torch.backends.cudnn.rnn.fp32_precision = "tf32"


EXPECTED_SETTINGS = {
    "deterministic_algorithms": True, "deterministic_warn_only": False,
    "cudnn_benchmark": False, "cudnn_deterministic": True,
    "cublas_workspace_config": ":4096:8", "triton_default_fp_fusion": "1",
    "fp32_precision": "ieee", "cuda_matmul_fp32_precision": "ieee",
    "cudnn_fp32_precision": "ieee", "cudnn_conv_fp32_precision": "ieee",
    "cudnn_rnn_fp32_precision": "ieee",
}  # fmt: skip
"""Written out here, not taken from `CONFIGURED`, so that a setting deleted from the module (from
`configure_cuda`, `cuda_settings` and `CONFIGURED` together) still fails the test."""
