"""Residual disparity correction in a 33 by 33 neighborhood."""

from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from torch import nn

from .boundary import BASE_CHANNELS, BOUNDARY_CHANNELS, BOUNDARY_VARIANTS, PRIOR_DELTA, PRIOR_STRENGTH

HALO = 16
CHECKPOINT_FORMAT = 1
VARIANTS = ("full", "rgb-only", "no-confidence", *BOUNDARY_VARIANTS)


class Refiner(nn.Module):
    def __init__(self, variant: str = "full") -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown refiner variant: {variant}")
        self.variant = variant
        self.uses_boundary = variant in BOUNDARY_VARIANTS
        self.input_channels = BOUNDARY_CHANNELS if self.uses_boundary else BASE_CHANNELS
        mask = torch.ones((1, self.input_channels, 1, 1))
        if variant == "rgb-only":
            mask[:, 1:7] = 0
        elif variant == "no-confidence":
            mask[:, 3:7] = 0
        self.register_buffer("input_mask", mask, persistent=False)
        layers = []
        in_channels = self.input_channels
        for dilation in (1, 2, 4, 8):
            layers.extend(
                (nn.Conv2d(in_channels, 24, 3, padding=dilation, dilation=dilation), nn.SiLU())
            )
            in_channels = 24
        output = nn.Conv2d(in_channels, 2 if self.uses_boundary else 1, 3, padding=1)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.net = nn.Sequential(*layers, output)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        base = features[:, 0] * 255
        masked = features * self.input_mask if self.variant in ("rgb-only", "no-confidence") else features
        logits = self.net(masked)
        correction = 32 * torch.tanh(logits[:, 0])
        if self.uses_boundary:
            prior_delta = features[:, PRIOR_DELTA] * 255
            gate = torch.sigmoid(logits[:, 1]) if self.variant == "boundary" else 0.5
            prior_weight = features[:, PRIOR_STRENGTH] * gate
            base = base + prior_delta * prior_weight
        return base + correction


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Verify the PyTorch build or pass --device cpu.")
    return torch.device(name)


def load_refiner(source: Path | BinaryIO, device: torch.device) -> Refiner:
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Unsupported refiner checkpoint format")
    model = Refiner(checkpoint.get("variant", "full")).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def predict_tiles(
    model: Refiner, features: np.ndarray, device: torch.device, tile: int = 384
) -> np.ndarray:
    _, height, width = features.shape
    result = np.empty((height, width), dtype=np.float32)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            stop_y, stop_x = min(y + tile, height), min(x + tile, width)
            y0, y1 = max(y - HALO, 0), min(stop_y + HALO, height)
            x0, x1 = max(x - HALO, 0), min(stop_x + HALO, width)
            crop = np.array(features[:, y0:y1, x0:x1])
            refined = model(torch.from_numpy(crop[None]).to(device))[0]
            result[y:stop_y, x:stop_x] = refined[
                y - y0 : stop_y - y0, x - x0 : stop_x - x0
            ].cpu().numpy()
    return result
