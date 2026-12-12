"""The plate reader: a small all-convolution CTC network.

A 1 x 32 x 256 grey crop goes in; 64 time steps of 37 class scores come out
(blank + 0-9 + A-Z). Two-row plates are unfolded side by side before they get
here (see ``anpr.data.ocr_input``), so one network reads both layouts. There is
no recurrent layer, so TensorRT builds it in FP16 or INT8 without plugins.
"""

from __future__ import annotations

import torch
from torch import nn

from anpr.data.ocr_input import INPUT_WIDTH
from anpr.postprocess.text import ALPHABET

BLANK = 0
CHAR_TO_ID = {char: index + 1 for index, char in enumerate(ALPHABET)}
STEPS = INPUT_WIDTH // 4


def _conv(cin: int, cout: int, kernel=3, padding=1, dilation=1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, padding=padding, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class PlateRecognizer(nn.Module):
    """1 x 32 x 256 grey crop in [0, 1] -> (batch, 64 steps, 37 class logits)."""

    def __init__(self, classes: int = len(ALPHABET) + 1, width: float = 1.0) -> None:
        """Build the layers; ``width`` scales every channel count."""
        super().__init__()
        c1, c2, c3, c4 = (max(8, int(v * width)) for v in (32, 64, 128, 256))
        self.features = nn.Sequential(
            _conv(1, c1),
            nn.MaxPool2d(2),  # 16 x 128
            _conv(c1, c2),
            nn.MaxPool2d(2),  # 8 x 64
            _conv(c2, c3),
            _conv(c3, c3),
            nn.MaxPool2d((2, 1)),  # 4 x 64
            _conv(c3, c4),
            _conv(c4, c4),
            nn.MaxPool2d((2, 1)),  # 2 x 64
            _conv(c4, c4, kernel=(2, 1), padding=0),  # 1 x 64
        )
        self.context = nn.Sequential(  # along the width only
            _conv(c4, c4, kernel=(1, 3), padding=(0, 1)),
            _conv(c4, c4, kernel=(1, 3), padding=(0, 2), dilation=(1, 2)),
            nn.Dropout(0.1),
        )
        self.head = nn.Conv2d(c4, classes, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Class logits per step for a batch of crops."""
        features = self.features((image - 0.5) / 0.5)
        features = features + self.context(features)
        return self.head(features).squeeze(2).permute(0, 2, 1)  # (B, T, C)
