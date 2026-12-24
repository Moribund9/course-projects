"""Evaluate published denoisers on paired synthetic corruptions of BSD68."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
FIELDS = ("psnr", "ssim", "psnr_low", "psnr_high")


class DenoisingCNN(nn.Module):
    def __init__(self, name, layers, input_channels, output_channels):
        super().__init__()
        widths = (input_channels,) + (64,) * (layers - 1) + (output_channels,)
        convolutions = []
        for index, (in_channels, out_channels) in enumerate(zip(widths, widths[1:])):
            convolutions.append(nn.Conv2d(in_channels, out_channels, 3, padding=1))
            if index < layers - 1:
                convolutions.append(nn.ReLU())
        self.model = nn.Sequential(*convolutions)
        state = torch.load(ROOT / "weights" / name, map_location="cpu", weights_only=True)
        self.load_state_dict(state, strict=True)

    def forward(self, image, sigma=None):
        if sigma is None:
            return image - self.model(image)

        # FFDNet downsamples the noise map but rearranges the image into channels.
        height, width = image.shape[-2:]
        padding = (0, width % 2, 0, height % 2)
        packed_image = F.pixel_unshuffle(F.pad(image, padding, mode="replicate"), 2)
        packed_sigma = F.interpolate(
            F.pad(sigma, padding, mode="replicate"),
            size=packed_image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        restored = F.pixel_shuffle(self.model(torch.cat((packed_image, packed_sigma), dim=1)), 2)
        return restored[..., :height, :width]


def noise_map(shape, sigma, contrast, axis, phase):
    length = shape[axis]
    position = np.arange(length, dtype=np.float64) / length
    profile = 1 + contrast * np.cos(2 * np.pi * position + phase)
    profile *= (sigma / 255) / np.sqrt(np.mean(profile**2))
    return np.broadcast_to(profile.reshape((-1, 1) if axis == 0 else (1, -1)), shape).astype(np.float32)


def quality(reference, prediction, sigma_map, spatial, low_mask=None):
    prediction = np.clip(prediction, 0, 1).astype(np.float64)
    reference = reference.astype(np.float64)
    error = (reference - prediction) ** 2

    def psnr(values):
        mse = values.mean()
        return -10 * math.log10(mse) if mse else math.inf

    def smooth(image):
        return cv2.GaussianBlur(image, (11, 11), 1.5)

    x, y = smooth(reference), smooth(prediction)
    vx, vy = smooth(reference**2) - x**2, smooth(prediction**2) - y**2
    xy = smooth(reference * prediction) - x * y
    ssim = ((2 * x * y + 0.01**2) * (2 * xy + 0.03**2)) / (
        (x**2 + y**2 + 0.01**2) * (vx + vy + 0.03**2)
    )
    low = sigma_map <= np.median(sigma_map) if low_mask is None else low_mask
    return {
        "psnr": psnr(error),
        "ssim": ssim[5:-5, 5:-5].mean(),
        "psnr_low": psnr(error[low]) if spatial else "",
        "psnr_high": psnr(error[~low]) if spatial else "",
    }


def write_summary(path, rows):
    groups = defaultdict(list)
    lookup = {}
    for row in rows:
        groups[row["condition"], row["method"]].append(row)
        lookup[row["condition"], row["image"], row["seed"], row["method"]] = row["psnr"]

    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=("condition", "method", "samples", *FIELDS, "delta_vs_global_db")
        )
        writer.writeheader()
        for (condition, method), samples in groups.items():
            averages = {
                key: np.mean([row[key] for row in samples]) if samples[0][key] != "" else ""
                for key in FIELDS
            }
            paired_delta = [
                row["psnr"] - lookup[condition, row["image"], row["seed"], "FFDNet-global"]
                for row in samples
            ]
            writer.writerow(dict(condition=condition, method=method, samples=len(samples),
                                 delta_vs_global_db=np.mean(paired_delta), **averages))


@torch.inference_mode()
def evaluate(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    print(f"PyTorch {torch.__version__} | {torch.cuda.get_device_name(device)}", flush=True)
    ffdnet = DenoisingCNN("ffdnet_gray.pth", 15, 5, 4).eval().to(device)
    dncnn = DenoisingCNN("dncnn_gray_blind.pth", 20, 1, 1).eval().to(device)
    sys.path.insert(0, str(ROOT / "vendor"))
    from bm3d import bm3d

    paths = sorted((ROOT / "data" / "BSD68").glob("*.png"))
    if len(paths) != 68:
        raise RuntimeError(f"Expected 68 BSD68 images, found {len(paths)}.")
    if args.limit:
        paths = paths[:args.limit]

    conditions = [
        ("uniform-15", 15, 0), ("uniform-25", 25, 0), ("uniform-50", 50, 0),
        ("spatial-0.4", 25, 0.4), ("spatial-0.7", 25, 0.7),
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.output / "images.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=("image", "seed", "condition", "method", *FIELDS)
        )
        writer.writeheader()
        for image_index, path in enumerate(paths):
            with Image.open(path) as image:
                clean = np.asarray(image.convert("L"), dtype=np.float32) / 255
            for seed in args.seeds:
                generator = np.random.default_rng(np.random.SeedSequence([seed, image_index]))
                axis = int(generator.integers(2))
                phase = generator.uniform(0, 2 * np.pi)
                unit_noise = generator.standard_normal(clean.shape, dtype=np.float32)
                for condition, sigma, contrast in conditions:
                    sigma_map = noise_map(clean.shape, sigma, contrast, axis, phase)
                    noisy = clean + sigma_map * unit_noise
                    observed = torch.from_numpy(noisy).to(device)[None, None]

                    def ffdnet_prediction(levels):
                        level_tensor = torch.from_numpy(levels).to(device)[None, None]
                        return ffdnet(observed, level_tensor)[0, 0].cpu().numpy()

                    predictions = {
                        "noisy": noisy,
                        "BM3D": bm3d(noisy, sigma_psd=sigma / 255),
                        "DnCNN-B": dncnn(observed)[0, 0].cpu().numpy(),
                        "FFDNet-global": ffdnet_prediction(np.full_like(noisy, sigma / 255)),
                    }
                    if contrast:
                        predictions["FFDNet-aligned"] = ffdnet_prediction(sigma_map)
                        for fraction in (1 / 8, 1 / 4, 3 / 8, 1 / 2):
                            offset = round(fraction * clean.shape[axis])
                            name = f"FFDNet-shift-{fraction:g}"
                            predictions[name] = ffdnet_prediction(
                                np.roll(sigma_map, offset, axis=axis)
                            )
                    for method, prediction in predictions.items():
                        if prediction.shape != clean.shape or not np.isfinite(prediction).all():
                            raise RuntimeError(f"Invalid prediction for {path.name}, {method}.")
                        row = dict(image=path.name, seed=seed, condition=condition, method=method,
                                   **quality(clean, prediction, sigma_map, bool(contrast)))
                        writer.writerow(row)
                        rows.append(row)
            output.flush()
            print(f"{image_index + 1}/{len(paths)} {path.name}", flush=True)
    write_summary(args.output / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=range(1, 69))
    parser.add_argument("--seeds", type=int, nargs="+", default=[5187])
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())
