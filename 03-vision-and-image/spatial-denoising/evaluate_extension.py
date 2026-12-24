"""Test three overall powers and a second noise-map-conditioned architecture."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from evaluate import FIELDS, ROOT, quality
from evaluate_robustness import SCALAR_GRID, SEEDS, corruptions, estimate_map, load_models


SHIFTS = (0.0625, 0.125, 0.1875, 0.25, 0.5)
POWER_LEVELS = (15, 35)
UNIFORM = (15, 25, 50)
UPPER_SCALARS = np.arange(52.5, 77.5, 2.5)


def build_drunet(device, dtype=torch.float32):
    sys.path.insert(0, str(ROOT / "vendor-source" / "dpir"))
    from models.network_unet import UNetRes

    state = torch.load(ROOT / "weights" / "drunet_gray.pth", map_location="cpu", weights_only=True)
    network = UNetRes(in_nc=2, out_nc=1, nc=[64, 128, 256, 512], nb=4, act_mode="R",
                      downsample_mode="strideconv", upsample_mode="convtranspose")
    network.load_state_dict(state, strict=True)
    network.eval().to(device=device, dtype=dtype, memory_format=torch.channels_last)

    def predict(image, maps):
        height, width = image.shape[-2:]
        joined = torch.cat((image, maps), dim=1)
        padded = F.pad(joined, (0, -width % 8, 0, -height % 8), mode="replicate")
        prediction = network(padded.to(dtype=dtype, memory_format=torch.channels_last))
        return prediction[..., :height, :width].float()

    return predict


def choose_inputs(spatial, noisy, sigma, axis, rms):
    values = {"global": rms / 255}
    if spatial:
        estimated, scalar = estimate_map(noisy)
        values.update({"aligned": sigma, "estimated-local": estimated, "estimated-global": scalar})
        for fraction in SHIFTS:
            offset = round(sigma.shape[axis] * fraction)
            values[f"shift-{fraction:g}"] = np.roll(sigma, offset, axis=axis)
    return values


def score_predictions(model, observed, clean, maps, spatial, batch_size, scalar_grid=SCALAR_GRID):
    shape = clean.shape
    candidate_keys = list(maps)
    scalar_keys = [f"grid-{sigma:g}" for sigma in scalar_grid] if spatial else []
    candidate_keys.extend(scalar_keys)
    levels = list(maps.values()) + (list(scalar_grid / 255) if spatial else [])
    reference = torch.from_numpy(clean).cuda()
    supplied = torch.from_numpy(np.stack([np.broadcast_to(x, shape) for x in levels])
                               .astype(np.float32)).cuda()[:, None]
    predictions = {}
    best_loss = float("inf")
    best_sigma = None
    for start in range(0, len(candidate_keys), batch_size):
        names = candidate_keys[start:start + batch_size]
        batch = model(observed.expand(len(names), -1, -1, -1), supplied[start:start + len(names)])
        batch = batch[:, 0].clamp(0, 1)
        if not torch.isfinite(batch).all():
            raise ValueError("Non-finite model output")
        host_batch = batch.cpu().numpy()
        grid_indices = [i for i, name in enumerate(names) if name.startswith("grid-")]
        if grid_indices:
            mse = (batch[grid_indices] - reference).square().mean(dim=(-2, -1)).cpu().tolist()
            for index, loss in zip(grid_indices, mse):
                if loss < best_loss:
                    best_loss = loss
                    best_sigma = float(names[index].removeprefix("grid-"))
                    predictions["grid-oracle"] = host_batch[index]
        for index, name in enumerate(names):
            if name in maps:
                predictions[name] = host_batch[index]
    return predictions, best_sigma


def observations(clean, index, seed, suite):
    if suite == "drunet":
        for condition, noisy, sigma, axis in corruptions(clean, seed, index, "BSD68"):
            yield condition, noisy, sigma, axis, 25, True
        if seed == SEEDS[0]:
            # Recreate the exact AWGN generator used for the published core results.
            rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
            rng.integers(2)
            rng.uniform(0, 2 * np.pi)
            noise = rng.standard_normal(clean.shape, dtype=np.float32)
            for rms in UNIFORM:
                sigma = np.full_like(clean, rms / 255)
                yield f"uniform-{rms}", clean + sigma * noise, sigma, 0, rms, False
    else:
        for rms in ((35,) if suite == "power-tail" else POWER_LEVELS):
            for condition, noisy, sigma, axis in corruptions(clean, seed, index, "BSD68", rms=rms):
                if condition.startswith("cosine-"):
                    yield f"{condition}-rms{rms}", noisy, sigma, axis, rms, True


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    suite = args.suite
    if suite == "drunet":
        dtype = torch.float16 if args.precision == "fp16" else torch.float32
        model = build_drunet("cuda", dtype)
        family = "DRUNet"
        blind = None
    else:
        model, blind = load_models()
        family = "FFDNet"
    upper_grid_only = suite == "power-tail"
    paths = sorted((ROOT / "data" / "BSD68").glob("*.png"))
    if len(paths) != 68:
        raise ValueError(f"Expected 68 input images, found {len(paths)}")
    paths = paths[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"{suite} | {args.precision} | {torch.__version__} | {torch.cuda.get_device_name()}", flush=True)
    with (args.output / "images.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image", "seed", "condition", "method", *FIELDS,
                                                    "rms_sigma", "selected_sigma"))
        writer.writeheader()
        for index, path in enumerate(paths):
            with Image.open(path) as image:
                clean = np.asarray(image.convert("L"), dtype=np.float32) / 255
            for seed in SEEDS:
                for condition, noisy, sigma, axis, rms, spatial in observations(clean, index, seed, suite):
                    observed = torch.from_numpy(noisy).cuda()[None, None]
                    maps = {} if upper_grid_only else choose_inputs(spatial, noisy, sigma, axis, rms)
                    scalar_grid = UPPER_SCALARS if upper_grid_only else SCALAR_GRID
                    restored, selected = score_predictions(
                        model, observed, clean, maps, spatial, args.batch, scalar_grid
                    )
                    predictions = {f"{family}-{method}": value for method, value in restored.items()}
                    if not upper_grid_only:
                        predictions["noisy"] = noisy
                    if blind is not None and not upper_grid_only:
                        predictions["DnCNN-B"] = blind(observed)[0, 0].cpu().numpy()
                    low = sigma <= np.median(sigma)
                    if condition.startswith("step-"):
                        low = sigma < (sigma.min() + sigma.max()) / 2
                    for method, prediction in predictions.items():
                        score = quality(clean, prediction, sigma, spatial, low)
                        writer.writerow(dict(image=path.name, seed=seed, condition=condition, method=method,
                                             rms_sigma=rms, selected_sigma=selected
                                             if method.endswith("-grid-oracle") else "", **score))
            stream.flush()
            print(f"{index + 1}/{len(paths)} {path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("drunet", "power", "power-tail"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, choices=range(1, 69))
    parser.add_argument("--batch", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    run(parser.parse_args())
