"""Evaluation adapter for an unmodified upstream RAFT-Stereo checkout."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


class RaftReference:
    def __init__(self, source: Path, checkpoint: Path, device: torch.device) -> None:
        upstream = source.resolve()
        if not (upstream / "core" / "raft_stereo.py").is_file():
            raise FileNotFoundError(f"Missing upstream RAFT-Stereo source: {upstream}")
        upstream_path = str(upstream)
        sys.path.insert(0, upstream_path)
        try:
            from core.raft_stereo import RAFTStereo
            from core.utils.utils import InputPadder
        finally:
            sys.path.remove(upstream_path)

        args = SimpleNamespace(
            context_norm="batch", hidden_dims=[128] * 3, shared_backbone=False,
            corr_implementation="reg", corr_levels=4, corr_radius=4, n_downsample=2,
            slow_fast_gru=False, n_gru_layers=3, mixed_precision=device.type == "cuda",
        )
        self.device = device
        self.padder = InputPadder
        self.model = RAFTStereo(args)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        self.model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        images = [
            torch.from_numpy(image[:, :, ::-1].copy())[None].permute(0, 3, 1, 2).to(
                device=self.device, dtype=torch.float32
            )
            for image in (left, right)
        ]
        pad = self.padder(images[0].shape, divis_by=32)
        _, right_flow = self.model(*pad.pad(*images), iters=32, test_mode=True)
        return -pad.unpad(right_flow)[0, 0].float().cpu().numpy()
