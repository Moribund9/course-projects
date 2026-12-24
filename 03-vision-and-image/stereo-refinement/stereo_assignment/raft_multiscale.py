"""Prepare and evaluate full-resolution RAFT-Stereo predictions at three scales."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .data import DATA_URL, HOLDOUT_SCENES, TRAIN_SCENES, VALIDATION_SCENES, unpack_scene
from .metrics import REGION_FIELDS, psnr, region_masks, region_rows, region_totals
from .raft_fusion import match_confidence, write_csv
from .raft_reference import RaftReference
from .refiner import select_device
from .stereo import TEST_SCENES, encode_disparity, read_image, read_pair, write_png


SCALES = (1.0, 0.75, 1.25)
AUDIT = ("Baby3", "Cloth3", "Cloth4", "Lampshade2", "Midd2", "Rocks2", "Wood2")
assert not set(AUDIT).intersection(TRAIN_SCENES + VALIDATION_SCENES + HOLDOUT_SCENES + TEST_SCENES)
ARCHIVES = Path("data/middlebury-final-zips")
SPLITS = {
    "train": (TRAIN_SCENES, Path("data/middlebury2006")),
    "validation": (VALIDATION_SCENES, Path("data/middlebury2006")),
    "audit": (AUDIT, Path("data/middlebury-final")),
    "official": (TEST_SCENES, Path("data/StereoMatchingTestings")),
}
SOURCE = Path("data/reference-raft-stereo/RAFT-Stereo-main")
WEIGHTS = Path("data/reference-raft-stereo/raftstereo-sceneflow.pth")
CACHE = Path("data/raft-scales-v1")
OUTPUT = Path("results/raft-scales-v1")


@dataclass(frozen=True)
class Config:
    family: str
    alpha: float = 0.0
    margin: float = 0.0
    protect: bool = False
    border_margin_px: int = 0


NATIVE = Config("native")
GRID = (
    NATIVE, Config("low"), Config("high"), Config("median"),
    *(Config("fixed", alpha, protect=protect) for alpha, protect in product(
        (0.25, 0.50, 1.0), (False, True)
    )),
    *(Config("confidence", alpha, margin, True) for alpha, margin in product(
        (0.5, 1.0, 2.0), (0.03, 0.12)
    )),
    *(Config("high-protected", alpha, protect=True, border_margin_px=border)
      for alpha, border in product((0.50, 1.0), (4, 16))),
)


def scaled_prediction(raft: RaftReference, left: np.ndarray, right: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1:
        return raft(left, right)
    height, width = left.shape[:2]
    size = (round(width * scale), round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    small_left = cv2.resize(left, size, interpolation=interpolation)
    small_right = cv2.resize(right, size, interpolation=interpolation)
    disparity = raft(small_left, small_right)
    return cv2.resize(disparity, (width, height), interpolation=cv2.INTER_LINEAR) * (width / size[0])


def feature_stack(raft: RaftReference, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    mirrored = (right[:, ::-1].copy(), left[:, ::-1].copy())
    disparities, confidences = [], []
    for scale in SCALES:
        disparity = scaled_prediction(raft, left, right, scale)
        reverse = scaled_prediction(raft, *mirrored, scale)[:, ::-1].copy()
        disparities.append(disparity)
        confidences.append(match_confidence(left, right, disparity, reverse))
    planes = np.stack(disparities)
    x = np.arange(planes.shape[-1], dtype=np.float32)[None, :]
    support = (
        (planes[0] >= 0) & (planes[1:] >= 0) & ((x - np.maximum(planes[0], planes[1:])) >= 4)
    )
    stack = np.concatenate((planes, np.stack(confidences), support)).astype(np.float32)
    if not np.isfinite(stack).all():
        raise ValueError("RAFT returned a non-finite disparity or confidence")
    return stack


def prepare(split: str, cache: Path, device_name: str) -> None:
    names, root = SPLITS[split]
    folder = cache / split
    folder.mkdir(parents=True, exist_ok=True)
    pending = [name for name in names if not (folder / f"{name}.npy").is_file()]
    if not pending:
        print(f"{split}: {len(names)} feature caches already exist")
        return
    raft = RaftReference(SOURCE, WEIGHTS, select_device(device_name))
    for name in pending:
        scene = root / name
        if split == "audit" and not (scene / "disp1.png").exists():
            unpack_scene(ARCHIVES, root, name, DATA_URL)
        features = feature_stack(raft, *read_pair(scene))
        stream = NamedTemporaryFile(dir=folder, suffix=".npy", delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                np.save(stream, features)
            temporary.replace(folder / f"{name}.npy")
        finally:
            temporary.unlink(missing_ok=True)
        print(f"{split}: cached {name}", flush=True)


def samples(split: str, cache: Path):
    names, root = SPLITS[split]
    return [
        (
            name,
            np.load(cache / split / f"{name}.npy", mmap_mode="r", allow_pickle=False),
            read_image(root / name / "disp1.png"),
        )
        for name in names
    ]


def predict(features: np.ndarray, config: Config) -> np.ndarray:
    disparity, confidence, support = features[:3], features[3:6], features[6:]
    native, low, high = disparity
    if config.family == "native":
        answer = native
    elif config.family == "low":
        answer = low
    elif config.family == "high":
        answer = high
    elif config.family == "median":
        answer = np.median(disparity, axis=0)
    elif config.family == "fixed":
        delta = config.alpha * (disparity[1:].mean(axis=0) - native)
        answer = native + (np.where(support.all(axis=0), delta, 0) if config.protect else delta)
    elif config.family == "high-protected":
        x = np.arange(native.shape[1], dtype=np.float32)[None, :]
        interior = (support[1] != 0) & (x - np.maximum(native, high) >= config.border_margin_px)
        answer = native + config.alpha * np.where(interior, high - native, 0)
    elif config.family == "confidence":
        advantage = ((confidence[1:] - confidence[0] - config.margin) / 0.25).clip(0, 1)
        weight = config.alpha * advantage * support * (confidence[1:] >= 0.30)
        answer = native + (weight * (disparity[1:] - native)).sum(axis=0) / (1 + weight.sum(axis=0))
    else:
        raise ValueError(f"Unknown fusion family: {config.family}")
    return encode_disparity(answer)


def measure(dataset, predictor, output: Path | None = None) -> dict:
    rows, metrics, stats = [], [], []
    for name, features, target in dataset:
        predicted = predictor(features)
        totals = region_totals(predicted, target)
        metrics.append(totals)
        known = totals[:-1].sum(axis=0)
        all_pixels = totals.sum(axis=0)
        rows.append((name, psnr(all_pixels[2] / all_pixels[0]), psnr(known[2] / known[0])))
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
            write_png(output / f"{name}.png", predicted)
            stats.extend(region_rows(name, totals))
    pooled = np.sum(metrics, axis=0)
    if output is not None:
        write_csv(output / "psnr.csv", ("scene", "psnr_all_db", "psnr_known_db"), rows)
        write_csv(output / "regions.csv", REGION_FIELDS, stats + region_rows("pooled", pooled))
    return {
        "full_psnr_db": float(np.mean([row[1] for row in rows])),
        "known_psnr_db": psnr(float(np.mean([
            image[:-1, 2].sum() / image[:-1, 0].sum() for image in metrics
        ]))),
        "outside_rmse_px": float(np.sqrt(pooled[0, 2] / pooled[0, 0])),
    }


def eligible(result: dict, base: dict, minimum_full_gain: float) -> bool:
    return (
        result["full_psnr_db"] >= base["full_psnr_db"] + minimum_full_gain
        and result["known_psnr_db"] >= base["known_psnr_db"]
        and result["outside_rmse_px"] <= base["outside_rmse_px"] + 0.01
    )


def calibrate(cache: Path, output: Path) -> None:
    dataset = samples("validation", cache)
    results = {config: measure(dataset, lambda data: predict(data, config)) for config in GRID}
    rows = [{**asdict(config), **result} for config, result in results.items()]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "validation_grid.csv", rows[0].keys(), (row.values() for row in rows))
    base = results[NATIVE]
    viable = [config for config, result in results.items() if eligible(result, base, 0)]
    selected = max(viable, key=lambda config: results[config]["full_psnr_db"])
    decision = {"config": asdict(selected), "selected": results[selected], "native": base}
    (output / "validation_choice.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


def confirm(cache: Path, output: Path, device: str, gate_checkpoint: Path | None) -> None:
    calibration = json.loads((output / "validation_choice.json").read_text(encoding="utf-8"))
    config = Config(**calibration["config"])
    predictors = {
        "native": lambda data: predict(data, NATIVE),
        "deterministic": lambda data: predict(data, config),
    }
    validation_scores = {"native": calibration["native"], "deterministic": calibration["selected"]}
    checkpoint_hash = None
    if gate_checkpoint is not None:
        from .train_raft_gate import gated_prediction, load_gate

        predictor_device = select_device(device)
        checkpoint = gate_checkpoint.read_bytes()
        checkpoint_hash = hashlib.sha256(checkpoint).hexdigest()
        model = load_gate(BytesIO(checkpoint), predictor_device)
        predictors["learned"] = lambda data: gated_prediction(model, data, predictor_device)
        validation_scores["learned"] = measure(samples("validation", cache), predictors["learned"])
    viable = [
        name for name, result in validation_scores.items()
        if eligible(result, validation_scores["native"], 0)
    ]
    selected = max(viable, key=lambda name: validation_scores[name]["full_psnr_db"])
    comparison = {
        "selected": selected,
        "deterministic_config": asdict(config),
        "learned_checkpoint_sha256": checkpoint_hash,
        "validation": validation_scores,
    }
    record = output / "audit_decision.json"
    if record.exists():
        previous = json.loads(record.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in comparison.items()):
            raise ValueError("The audit candidates have already been frozen with different inputs")
        if "audit" in previous and (not previous["passed"] or "official" in previous):
            print(json.dumps(previous, indent=2))
            return
    else:
        record.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    prepare("audit", cache, device)
    dataset = samples("audit", cache)
    audit = {
        name: measure(dataset, predictor, output / "audit" / name)
        for name, predictor in predictors.items()
    }
    base, candidate = audit["native"], audit[selected]
    passed = eligible(candidate, base, 0.05)
    comparison.update(audit=audit, passed=passed)
    record.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    if passed:
        prepare("official", cache, device)
        dataset = samples("official", cache)
        comparison["official"] = measure(dataset, predictors[selected], output / "official")
        record.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparison, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "calibrate", "confirm"))
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--gate-checkpoint", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.split, args.cache, args.device)
    elif args.command == "calibrate":
        calibrate(args.cache, args.output)
    else:
        confirm(args.cache, args.output, args.device, args.gate_checkpoint)


if __name__ == "__main__":
    main()
