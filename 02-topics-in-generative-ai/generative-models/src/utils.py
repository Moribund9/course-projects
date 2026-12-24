from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def set_seed(seed: int = 5494) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str = "auto") -> torch.device:
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable in this Python environment. Select the VS Code MPS kernel or use --device cpu explicitly.")
        return torch.device("mps")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in this Python environment. Use --device cpu explicitly.")
        return torch.device("cuda")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def prepare_output_dirs(root: Path | None = None) -> dict[str, Path]:
    root = root or project_root()
    dirs = {
        "figures": root / "outputs" / "figures",
        "samples": root / "outputs" / "samples",
        "checkpoints": root / "outputs" / "checkpoints",
        "histories": root / "outputs" / "histories",
        "runs": root / "runs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def save_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def timed() -> float:
    return time.perf_counter()


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def save_grid(images: torch.Tensor, path: Path, nrow: int = 5, labels=None) -> None:
    """Save a dependency-light grayscale image grid for the report."""
    images = images.detach().float().cpu().clamp(0, 1)
    if images.ndim == 2:
        images = images.unsqueeze(1)
    if images.shape[1] != 1:
        images = images[:, :1]
    b, _, h, w = images.shape
    nrow = max(1, min(nrow, b))
    ncol = (b + nrow - 1) // nrow
    canvas = torch.zeros((ncol * h, nrow * w), dtype=torch.float32)
    for i, image in enumerate(images[:, 0]):
        row, col = divmod(i, nrow)
        canvas[row * h : (row + 1) * h, col * w : (col + 1) * w] = image
    array = (canvas.numpy() * 255).astype(np.uint8)
    Image.fromarray(array, mode="L").save(path)


def save_history(history: dict[str, list], path: Path) -> None:
    save_json(history, path)

