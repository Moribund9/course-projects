"""Check spatial geometry, scalar tuning, map calibration and blind noise estimation."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from evaluate import DenoisingCNN, FIELDS, ROOT, noise_map, quality, write_summary


SIZES = {"BSD68": 68, "Set12": 12}
SEEDS = (5187, 5188, 5189)
SHIFTS = (0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5)
SCALAR_GRID = np.arange(5, 52.5, 2.5)


def corruptions(clean, seed, image_index, dataset, rms=25):
    generator = np.random.default_rng(np.random.SeedSequence([seed, image_index]))
    axis = int(generator.integers(2))
    phase = generator.uniform(0, 2 * np.pi)
    noise = generator.standard_normal(clean.shape, dtype=np.float32)
    length = clean.shape[axis]
    cosine = np.cos(2 * np.pi * (np.arange(length) / length) + phase)
    profiles = (("cosine", cosine),)
    if dataset == "BSD68":
        # Match the cosine's spread before the final RMS scaling. The step
        # field has a distinct boundary while keeping similar noise levels.
        step = np.where(cosine >= 0, 1, -1)
        step = (step - step.mean()) / (step.std() * np.sqrt(2))
        profiles += (("step", step),)

    for pattern, profile in profiles:
        for contrast in (0.4, 0.7):
            if pattern == "cosine":
                sigma = noise_map(clean.shape, rms, contrast, axis, phase)
            else:
                values = 1 + contrast * profile
                values *= (rms / 255) / np.sqrt(np.mean(values**2))
                shape = (-1, 1) if axis == 0 else (1, -1)
                sigma = np.broadcast_to(values.reshape(shape), clean.shape).astype(np.float32)
            yield f"{pattern}-{contrast:g}", clean + sigma * noise, sigma, axis


def estimate_map(noisy, block_size=32):
    """Estimate noise from the normalized diagonal Haar coefficients of each block."""
    height, width = noisy.shape
    padded = np.pad(noisy, ((0, -height % block_size), (0, -width % block_size)), mode="reflect")
    diagonal = (padded[0::2, 0::2] - padded[0::2, 1::2]
                - padded[1::2, 0::2] + padded[1::2, 1::2]) / 2
    half = block_size // 2
    rows, cols = padded.shape[0] // block_size, padded.shape[1] // block_size
    blocks = diagonal.reshape(rows, half, cols, half).transpose(0, 2, 1, 3)
    coefficients = blocks.reshape(rows, cols, -1)
    centered = coefficients - np.median(coefficients, axis=-1, keepdims=True)
    local = np.median(np.abs(centered), axis=-1) / 0.6744897501960817
    local = np.clip(local, 0, 75 / 255)
    levels = cv2.resize(local, (padded.shape[1], padded.shape[0]), interpolation=cv2.INTER_LINEAR)
    return levels[:height, :width], float(np.median(local))


def load_models():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    torch.backends.cudnn.allow_tf32 = False
    ffdnet = DenoisingCNN("ffdnet_gray.pth", 15, 5, 4).eval().cuda()
    dncnn = DenoisingCNN("dncnn_gray_blind.pth", 20, 1, 1).eval().cuda()
    return ffdnet, dncnn


def predict_map(ffdnet, observed, levels):
    levels = np.ascontiguousarray(np.broadcast_to(levels, observed.shape[-2:]), dtype=np.float32)
    tensor = torch.from_numpy(levels.copy()).cuda()[None, None]
    return ffdnet(observed, tensor)[0, 0].cpu().numpy()


def grid_oracle(ffdnet, observed, clean):
    """Use the reference only to choose an ex-post best scalar on the stated grid."""
    candidates = torch.tensor(SCALAR_GRID / 255, device="cuda", dtype=torch.float32)
    truth = torch.from_numpy(clean).cuda()
    losses = []
    images = []
    for values in candidates.split(4):
        batch = observed.expand(len(values), -1, -1, -1)
        maps = values[:, None, None, None].expand_as(batch)
        predicted = ffdnet(batch, maps).clamp(0, 1)[:, 0]
        losses.extend((predicted - truth).square().mean(dim=(-2, -1)).cpu().tolist())
        images.extend(predicted.cpu().numpy())
    best = int(np.argmin(losses))
    return images[best], SCALAR_GRID[best]


@torch.inference_mode()
def run(dataset, output, limit):
    paths = sorted((ROOT / "data" / dataset).glob("*.png"))
    if len(paths) != SIZES[dataset]:
        raise ValueError(f"Expected {SIZES[dataset]} images for {dataset}, got {len(paths)}")
    paths = paths[:limit]
    ffdnet, dncnn = load_models()
    print(f"{dataset} | {torch.__version__} | {torch.cuda.get_device_name()}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (output / "images.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image", "seed", "condition", "method", *FIELDS,
                                                    "selected_sigma", "map_mae_sigma"))
        writer.writeheader()
        for image_index, path in enumerate(paths):
            with Image.open(path) as image:
                clean = np.asarray(image.convert("L"), dtype=np.float32) / 255
            for seed in SEEDS:
                for condition, noisy, sigma, axis in corruptions(clean, seed, image_index, dataset):
                    observed = torch.from_numpy(noisy).cuda()[None, None]
                    estimated, scalar = estimate_map(noisy)
                    best, best_value = grid_oracle(ffdnet, observed, clean)
                    variant_maps = {
                        "FFDNet-global": 25 / 255,
                        "FFDNet-aligned": sigma,
                        "FFDNet-estimated-local": estimated,
                        "FFDNet-estimated-global": scalar,
                        "FFDNet-aligned-scale-0.8": 0.8 * sigma,
                        "FFDNet-aligned-scale-1.2": 1.2 * sigma,
                    }
                    for fraction in SHIFTS:
                        offset = round(fraction * sigma.shape[axis])
                        variant_maps[f"FFDNet-shift-{fraction:g}"] = np.roll(sigma, offset, axis=axis)
                    predictions = {
                        "noisy": noisy,
                        "DnCNN-B": dncnn(observed)[0, 0].cpu().numpy(),
                        "FFDNet-grid-oracle": best,
                    }
                    predictions.update({
                        method: predict_map(ffdnet, observed, levels)
                        for method, levels in variant_maps.items()
                    })
                    low = sigma <= np.median(sigma)
                    if condition.startswith("step-"):
                        low = sigma < (sigma.min() + sigma.max()) / 2
                    if low.all() or not low.any():
                        raise ValueError(f"Empty region for {path.name}, {condition}")
                    for method, prediction in predictions.items():
                        if prediction.shape != clean.shape or not np.isfinite(prediction).all():
                            raise ValueError(f"Invalid prediction for {path.name}, {method}")
                        mae = ""
                        if method in variant_maps:
                            mae = 255 * np.mean(np.abs(variant_maps[method] - sigma))
                        row = dict(image=path.name, seed=seed, condition=condition, method=method,
                                   selected_sigma=best_value if method == "FFDNet-grid-oracle" else "",
                                   map_mae_sigma=mae, **quality(clean, prediction, sigma, True, low))
                        writer.writerow(row)
                        rows.append(row)
            stream.flush()
            print(f"{image_index + 1}/{len(paths)} {path.name}", flush=True)
    write_summary(output / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SIZES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, choices=range(1, 69))
    args = parser.parse_args()
    run(args.dataset, args.output, args.limit)
