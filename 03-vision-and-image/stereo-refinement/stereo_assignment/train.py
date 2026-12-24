"""Train a stereo refiner on externally prepared features."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .boundary import BASE_CHANNELS, BOUNDARY_CHANNELS, BOUNDARY_VARIANTS
from .data import TRAIN_SCENES, VALIDATION_SCENES, cache_path
from .metrics import psnr, squared_error
from .refiner import CHECKPOINT_FORMAT, HALO, Refiner, predict_tiles, select_device
from .stereo import encode_disparity


def open_split(cache: Path, names: tuple[str, ...], boundary: bool = False) -> list[np.ndarray]:
    paths = [cache_path(cache, name, boundary=boundary) for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        command = "prepare --with-boundary" if boundary else "prepare"
        raise FileNotFoundError(f"Run {command} first. Missing " + ", ".join(missing))
    channels = BOUNDARY_CHANNELS if boundary else BASE_CHANNELS
    scenes = [np.load(path, mmap_mode="r", allow_pickle=False) for path in paths]
    for path, scene in zip(paths, scenes):
        if scene.ndim != 3 or scene.shape[0] != channels + 1 or scene.dtype != np.float32:
            raise ValueError(f"Unexpected training cache layout: {path}")
    return scenes


def sample_batch(
    scenes: list[np.ndarray], rng: np.random.Generator, batch: int, crop: int
) -> tuple[torch.Tensor, torch.Tensor]:
    patches, targets = [], []
    width = crop + 2 * HALO
    for _ in range(batch):
        for _ in range(100):
            scene = scenes[int(rng.integers(len(scenes)))]
            _, h, w = scene.shape
            y = int(rng.integers(h - width + 1))
            x = int(rng.integers(w - width + 1))
            target = scene[-1, y + HALO : y + HALO + crop, x + HALO : x + HALO + crop]
            if np.any(target > 0):
                break
        else:
            raise ValueError("Failed to sample a crop with known ground truth")
        patches.append(scene[:-1, y : y + width, x : x + width])
        targets.append(target)
    return torch.from_numpy(np.stack(patches)), torch.from_numpy(np.stack(targets))


def training_loss(model: Refiner, inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = model(inputs)[:, HALO:-HALO, HALO:-HALO]
    error = (prediction - target) / 32
    known = (target > 0).to(error.dtype)
    return (error.square() * known).sum() / known.sum()


def validation_mse(model: Refiner, validation: list[np.ndarray], device: torch.device) -> float:
    errors = []
    for scene in validation:
        predicted = encode_disparity(predict_tiles(model, scene[:-1], device))
        error = squared_error(predicted, scene[-1])
        errors.append(float(error[scene[-1] > 0].mean()))
    return float(np.mean(errors))


def save_checkpoint(
    model: Refiner, run: Path, filename: str, epoch: int, mse: float, seed: int
) -> None:
    destination = run / filename
    temporary = destination.with_suffix(".tmp")
    torch.save(
        {"format": CHECKPOINT_FORMAT, "variant": model.variant, "model": model.state_dict(), "epoch": epoch,
         "validation_mse": mse, "seed": seed},
        temporary,
    )
    temporary.replace(destination)


def train(args) -> None:
    if min(args.epochs, args.steps_per_epoch, args.batch_size, args.crop) < 1:
        raise ValueError("Epochs, steps, batch size and crop size must be positive")
    if not 0 < args.lr or args.seed < 0:
        raise ValueError("Learning rate must be positive and seed nonnegative")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    boundary = args.variant in BOUNDARY_VARIANTS
    training = open_split(args.cache, TRAIN_SCENES, boundary=boundary)
    validation = open_split(args.cache, VALIDATION_SCENES, boundary=boundary)
    if args.crop + 2 * HALO > min(min(s.shape[1:]) for s in training):
        raise ValueError("Crop plus halo does not fit in the smallest training image")
    model = Refiner(args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "metrics.csv").open("x", newline="", encoding="utf-8") as stream:
        settings = {
            "variant": args.variant,
            "epochs": args.epochs,
            "steps_per_epoch": args.steps_per_epoch,
            "batch_size": args.batch_size,
            "crop": args.crop,
            "learning_rate": args.lr,
            "seed": args.seed,
            "device": str(device),
            "pytorch": torch.__version__,
            "training_scenes": TRAIN_SCENES,
            "validation_scenes": VALIDATION_SCENES,
        }
        (args.run / "settings.json").write_text(
            json.dumps(settings, indent=2) + "\n", encoding="utf-8"
        )
        log = csv.writer(stream)
        log.writerow(("epoch", "train_loss", "validation_mse", "validation_psnr_db"))
        best = validation_mse(model.eval(), validation, device)
        save_checkpoint(model, args.run, "best.pt", 0, best, args.seed)
        log.writerow((0, "", best, psnr(best)))
        stream.flush()
        print(f"{device} | {args.variant} | epoch 0: validation PSNR {psnr(best):.3f} dB", flush=True)
        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_loss = torch.zeros((), device=device)
            for _ in range(args.steps_per_epoch):
                inputs, target = sample_batch(training, rng, args.batch_size, args.crop)
                optimizer.zero_grad(set_to_none=True)
                loss = training_loss(model, inputs.to(device), target.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                epoch_loss += loss.detach()
            mse = validation_mse(model.eval(), validation, device)
            save_checkpoint(model, args.run, "last.pt", epoch, mse, args.seed)
            if mse < best:
                best = mse
                save_checkpoint(model, args.run, "best.pt", epoch, mse, args.seed)
            average_loss = epoch_loss.item() / args.steps_per_epoch
            log.writerow((epoch, average_loss, mse, psnr(mse)))
            stream.flush()
            print(f"epoch {epoch:03d}: loss {average_loss:.5f}, validation PSNR {psnr(mse):.3f} dB",
                  flush=True)
