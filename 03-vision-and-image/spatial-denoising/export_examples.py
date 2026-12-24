"""Regenerate representative and adverse cases from the verified result keys."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import quality
from evaluate_robustness import ROOT, corruptions, estimate_map, load_models, predict_map


CONDITION = "cosine-0.7"
SEED = 5187
OUTPUT = ROOT / "results" / "example-assets"


def choose_cases():
    source = ROOT / "results" / "robustness-bsd68" / "images.csv"
    scores = {}
    with source.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["seed"] == str(SEED) and row["condition"] == CONDITION:
                scores.setdefault(row["image"], {})[row["method"]] = float(row["psnr"])
    if len(scores) != 68 or any(len(methods) != 15 for methods in scores.values()):
        raise RuntimeError("Expected a complete robustness run for example selection")
    gains = {name: row["FFDNet-aligned"] - row["FFDNet-global"] for name, row in scores.items()}
    median_gain = np.median(list(gains.values()))
    typical = min(sorted(scores), key=lambda name: abs(gains[name] - median_gain))
    adverse = min(sorted(scores), key=lambda name: scores[name]["FFDNet-estimated-local"]
                  - scores[name]["DnCNN-B"])
    return {
        "representative": (typical, scores[typical]),
        "estimator_failure": (adverse, scores[adverse]),
    }


def center_crop(sigma, axis, high, size=90):
    profile = sigma[:, 0] if axis == 0 else sigma[0, :]
    candidates = np.arange(size // 2, len(profile) - size // 2 + 1)
    choose = np.argmax if high else np.argmin
    near_extreme = int(candidates[choose(profile[candidates])])
    center = [length // 2 for length in sigma.shape]
    center[axis] = near_extreme
    y, x = (coordinate - size // 2 for coordinate in center)
    return [y, x, size, size]


@torch.inference_mode()
def main():
    cases = choose_cases()
    images = sorted((ROOT / "data" / "BSD68").glob("*.png"))
    ffdnet, dncnn = load_models()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for label, (name, expected) in cases.items():
        index = next(i for i, path in enumerate(images) if path.name == name)
        with Image.open(images[index]) as image:
            clean = np.asarray(image.convert("L"), dtype=np.float32) / 255
        _, noisy, sigma, axis = next(
            record for record in corruptions(clean, SEED, index, "BSD68") if record[0] == CONDITION
        )
        shifted = np.roll(sigma, round(sigma.shape[axis] / 4), axis=axis)
        estimated, _ = estimate_map(noisy)
        obs = torch.from_numpy(noisy).cuda()[None, None]
        outputs = {
            "FFDNet-global": predict_map(ffdnet, obs, 25 / 255),
            "FFDNet-aligned": predict_map(ffdnet, obs, sigma),
            "FFDNet-shift-0.25": predict_map(ffdnet, obs, shifted),
            "FFDNet-estimated-local": predict_map(ffdnet, obs, estimated),
            "DnCNN-B": dncnn(obs)[0, 0].cpu().numpy(),
            "noisy": noisy,
        }
        for method, prediction in outputs.items():
            actual = quality(clean, prediction, sigma, True)["psnr"]
            np.testing.assert_allclose(actual, expected[method], atol=1e-4, rtol=0)
        np.savez_compressed(OUTPUT / f"{label}.npz", clean=clean, sigma=sigma, shifted=shifted,
                            estimated=estimated, **outputs)
        metadata[label] = {
            "image": name, "dataset": "BSD68", "seed": SEED, "condition": CONDITION,
            "psnr": {method: expected[method] for method in outputs},
            "crop_low_yxhw": center_crop(sigma, axis, high=False),
            "crop_high_yxhw": center_crop(sigma, axis, high=True),
        }
    (OUTPUT / "cases.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
