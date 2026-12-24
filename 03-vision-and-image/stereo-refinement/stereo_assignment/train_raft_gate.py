"""Train a small per-pixel scale gate while keeping RAFT-Stereo frozen."""

import argparse
import csv
import json
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from torch import nn

from .raft_multiscale import CACHE, NATIVE, eligible, measure, predict, samples
from .refiner import select_device
from .stereo import encode_disparity


HALO = 4
GATE_VERSION = 1


class ScaleGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(8, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 2, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -5)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        native = features[:, :1]
        delta = features[:, 1:3] - native
        support = features[:, 6:8]
        inputs = torch.cat((native / 255, delta.clamp(-64, 64) / 32, features[:, 3:]), dim=1)
        alternatives = self.net(inputs).masked_fill(support == 0, -torch.inf)
        weights = torch.softmax(torch.cat((torch.zeros_like(native), alternatives), dim=1), dim=1)
        return native[:, 0] + (weights[:, 1:] * delta).sum(1)


def sample_batch(dataset, rng: np.random.Generator, batch: int, crop: int):
    patches, targets = [], []
    width = crop + 2 * HALO
    for _ in range(batch):
        for _ in range(100):
            _, features, truth = dataset[rng.integers(len(dataset))]
            y = rng.integers(truth.shape[0] - width + 1)
            x = rng.integers(truth.shape[1] - width + 1)
            target = truth[y + HALO:y + HALO + crop, x + HALO:x + HALO + crop]
            if np.any(target > 0):
                break
        else:
            raise ValueError("No crop with known truth was found")
        patches.append(features[:, y:y + width, x:x + width])
        targets.append(target)
    return torch.from_numpy(np.stack(patches)), torch.from_numpy(np.stack(targets))


@torch.inference_mode()
def gated_prediction(model: ScaleGate, features: np.ndarray, device: torch.device) -> np.ndarray:
    prediction = model(torch.from_numpy(np.array(features))[None].to(device))[0]
    return encode_disparity(prediction.cpu().numpy())


def load_gate(source: Path | BinaryIO, device: torch.device) -> ScaleGate:
    state = torch.load(source, map_location="cpu", weights_only=True)
    if state.get("format") != GATE_VERSION:
        raise ValueError("Unsupported scale-gate checkpoint")
    model = ScaleGate().to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def save_state(path: Path, model: ScaleGate, epoch: int, seed: int, scores: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(
        {"format": GATE_VERSION, "model": model.state_dict(), "epoch": epoch, "seed": seed, "metrics": scores},
        temporary,
    )
    temporary.replace(path)


def train(args) -> None:
    if min(args.epochs, args.steps, args.batch, args.crop) < 1:
        raise ValueError("Training dimensions and counts must be positive")
    if args.seed < 0:
        raise ValueError("Seed must be nonnegative")
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    training = samples("train", args.cache)
    validation = samples("validation", args.cache)
    if args.crop + 2 * HALO > min(min(truth.shape) for _, _, truth in training):
        raise ValueError("Training crop and context exceed scene dimensions")
    reference = measure(validation, lambda data: predict(data, NATIVE))
    model = ScaleGate().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    args.run.mkdir(parents=True, exist_ok=False)
    settings = {
        "epochs": args.epochs, "steps_per_epoch": args.steps, "batch_size": args.batch,
        "crop": args.crop, "seed": args.seed, "learning_rate": 3e-4, "native_validation": reference,
    }
    (args.run / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    best = float("-inf")
    with (args.run / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        log = csv.DictWriter(stream, fieldnames=["epoch", "loss", *reference, "eligible"])
        log.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = torch.zeros((), device=device)
            for _ in range(args.steps):
                patch, target = sample_batch(training, rng, args.batch, args.crop)
                target = target.to(device=device, dtype=torch.float32)
                optimizer.zero_grad(set_to_none=True)
                predictions = model(patch.to(device))[:, HALO:-HALO, HALO:-HALO]
                known = target > 0
                loss = (((predictions - target) / 16).square() * known).sum() / known.sum()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
                loss_sum += loss.detach()
            model.eval()
            scores = measure(validation, lambda data: gated_prediction(model, data, device))
            usable = eligible(scores, reference, 0)
            if usable and scores["full_psnr_db"] > best:
                best = scores["full_psnr_db"]
                save_state(args.run / "best.pt", model, epoch, args.seed, scores)
            save_state(args.run / "last.pt", model, epoch, args.seed, scores)
            log.writerow({"epoch": epoch, "loss": loss_sum.item() / args.steps, **scores, "eligible": usable})
            stream.flush()
            print(f"epoch {epoch:02d} {scores} eligible={usable}", flush=True)
    print(f"Selected checkpoint: {args.run / 'best.pt' if best > float('-inf') else 'none passed validation'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--run", type=Path, default=Path("runs/raft-scale-gate"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
