"""Evaluate a texture-aware veto of high-resolution RAFT-Stereo predictions."""

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .metrics import psnr, squared_error
from .raft_fusion import write_csv
from .raft_multiscale import CACHE, SOURCE, SPLITS, WEIGHTS, samples, scaled_prediction
from .raft_reference import RaftReference
from .refiner import select_device
from .stereo import encode_disparity, read_image, read_pair, write_png


AUDIT_NAMES = ("Adirondack", "Jadeplant", "Motorcycle", "Piano", "Playroom", "Vintage")
GRID = tuple(product((3.0, 6.0, 9.0), (1.5, 3.0, 6.0, 12.0)))
REGION_THRESHOLD = 6.0
OUTPUT = Path("results/raft-texture-v1")
ARCHIVES = Path("data/texture-audit-archives")
IMAGES = Path("data/middlebury-texture-audit")
REFERENCE_FORMAT = "eval3-pfm-pixels"


def local_texture(left: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY).astype(np.float32)
    window = (11, 11)
    mean = cv2.blur(gray, window)
    variance = cv2.blur(gray * gray, window) - mean * mean
    return np.sqrt(variance.clip(0))


def read_pfm(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        if stream.readline().strip() != b"Pf":
            raise ValueError(f"Expected a grayscale PFM: {path}")
        width, height = (int(item) for item in stream.readline().split())
        scale = float(stream.readline())
        if min(width, height) < 1 or not np.isfinite(scale) or scale == 0:
            raise ValueError(f"Invalid PFM header: {path}")
        pixels = np.frombuffer(stream.read(), dtype="<f4" if scale < 0 else ">f4")
    if pixels.size != width * height:
        raise ValueError(f"Wrong PFM byte count: {path}")
    # Eval3 stores pixel disparities directly. Only the scale sign indicates endianness.
    return pixels.reshape(height, width)[::-1].astype(np.float32)


def unpack_audit(archives: Path, images: Path) -> None:
    with (
        ZipFile(archives / "MiddEval3-data-Q.zip") as views,
        ZipFile(archives / "MiddEval3-GT0-Q.zip") as ground_truth,
    ):
        for name in AUDIT_NAMES:
            path = images / name
            path.mkdir(parents=True, exist_ok=True)
            for archive, filename in (
                (views, "im0.png"), (views, "im1.png"), (ground_truth, "disp0GT.pfm"),
            ):
                (path / filename).write_bytes(archive.read(f"MiddEval3/trainingQ/{name}/{filename}"))


@dataclass(frozen=True)
class Scene:
    name: str
    native: np.ndarray
    high: np.ndarray
    allowed: np.ndarray
    texture: np.ndarray
    truth: np.ndarray
    known: np.ndarray
    low_texture: np.ndarray
    outside: np.ndarray


def make_scene(
    name: str, left: np.ndarray, native: np.ndarray, high: np.ndarray, truth: np.ndarray, known: np.ndarray,
) -> Scene:
    if not (left.shape[:2] == native.shape == high.shape == truth.shape == known.shape):
        raise ValueError(f"Disparity or mask shape mismatch for {name}")
    if not known.any() or np.any((truth[known] < 0) | (truth[known] > 255)):
        raise ValueError(f"{name} has unsupported reference disparities")
    x = np.arange(native.shape[1], dtype=np.float32)[None, :]
    texture = local_texture(left)
    outside = known & (x < truth)
    allowed = (native >= 0) & (high >= 0) & (x - np.maximum(native, high) >= 4)
    truth_png = encode_disparity(np.where(known, truth, 0))
    return Scene(name, native, high, allowed, texture, truth_png, known,
                 known & ~outside & (texture < REGION_THRESHOLD), outside)


def development(cache: Path) -> list[Scene]:
    scenes = []
    for split in ("validation", "audit"):
        _, root = SPLITS[split]
        for name, features, truth in samples(split, cache):
            left, _ = read_pair(root / name)
            scenes.append(make_scene(name, left, features[0], features[2], truth, truth > 0))
    return scenes


def infer_audit(raft: RaftReference, directory: Path) -> list[Scene]:
    scenes = []
    for name in AUDIT_NAMES:
        case = directory / name
        left, right = [read_image(case / f"im{i}.png", cv2.IMREAD_COLOR) for i in range(2)]
        truth = read_pfm(case / "disp0GT.pfm")
        scenes.append(make_scene(
            name, left, raft(left, right), scaled_prediction(raft, left, right, 1.25),
            truth, np.isfinite(truth),
        ))
        print(f"Independent: predicted {name}", flush=True)
    return scenes


def predict(scene: Scene, method: str, thresholds: tuple[float, float] | None = None) -> np.ndarray:
    if method == "native":
        return encode_disparity(scene.native)
    allowed = scene.allowed
    if method == "texture-protected":
        texture, difference = thresholds
        veto = (scene.texture < texture) & (np.abs(scene.high - scene.native) > difference)
        allowed = allowed & ~veto
    return encode_disparity(np.where(allowed, scene.high, scene.native))


def masked_rmse(squared_sum, count):
    return float(np.sqrt(squared_sum / count)) if count else None


def evaluate(scenes: list[Scene], method: str, thresholds=None, output: Path | None = None) -> dict:
    rows, known_mse = [], []
    outside_sse = low_sse = 0.0
    outside_count = low_count = changed = total_pixels = 0
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        prediction = predict(scene, method, thresholds)
        error = squared_error(prediction, scene.truth)
        within_mse = float(error[scene.known].mean(dtype=np.float64))
        low_error, outside_error = error[scene.low_texture], error[scene.outside]
        low_square = float(low_error.sum(dtype=np.float64))
        outside_square = float(outside_error.sum(dtype=np.float64))
        rows.append((
            scene.name, psnr(float(error.mean(dtype=np.float64))), psnr(within_mse),
            masked_rmse(low_square, low_error.size), low_error.size,
            masked_rmse(outside_square, outside_error.size), outside_error.size,
        ))
        known_mse.append(within_mse)
        low_sse += low_square
        low_count += low_error.size
        outside_sse += outside_square
        outside_count += outside_error.size
        changed += int(np.count_nonzero(prediction != encode_disparity(scene.native)))
        total_pixels += prediction.size
        if output is not None:
            write_png(output / f"{scene.name}.png", prediction)
    if output is not None:
        write_csv(
            output / "psnr.csv",
            ("scene", "psnr_all_db", "psnr_known_db", "rmse_low_texture_px", "low_texture_pixels",
             "rmse_outside_px", "outside_pixels"),
            rows,
        )
    return {
        "full_psnr_db": float(np.mean([row[1] for row in rows])),
        "known_psnr_db": psnr(float(np.mean(known_mse))),
        "low_rmse_px": masked_rmse(low_sse, low_count),
        "outside_rmse_px": masked_rmse(outside_sse, outside_count),
        "low_pixels": low_count,
        "outside_pixels": outside_count,
        "changed_fraction": changed / total_pixels,
    }


def preserves(candidate: dict, native: dict, full_gain: float) -> bool:
    return (
        candidate["full_psnr_db"] >= native["full_psnr_db"] + full_gain
        and candidate["known_psnr_db"] >= native["known_psnr_db"]
        and (native["outside_rmse_px"] is None or candidate["outside_rmse_px"] <= native["outside_rmse_px"] + 0.01)
    )


def run(args) -> None:
    dev = development(args.cache)
    native = evaluate(dev, "native")
    protected = evaluate(dev, "border-protected")
    grid = {config: evaluate(dev, "texture-protected", config) for config in GRID}
    viable = [
        cfg for cfg, result in grid.items()
        if preserves(result, native, 0) and result["low_rmse_px"] < protected["low_rmse_px"]
    ]
    chosen = max(viable or GRID, key=lambda cfg: grid[cfg]["full_psnr_db"])
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output / "development_grid.csv", ("std_threshold", "disparity_threshold_px", *native.keys()),
        ((*pair, *result.values()) for pair, result in grid.items()),
    )
    decision = {
        "chosen": list(chosen), "development_eligible": bool(viable),
        "development": {"native": native, "border-protected": protected, "texture-protected": grid[chosen]},
    }
    decision_path = args.output / "decision.json"
    rerun_reference = True
    if decision_path.exists():
        previous = json.loads(decision_path.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in decision.items()):
            raise ValueError("This study already froze a different configuration")
        rerun_reference = previous.get("independent_reference") != REFERENCE_FORMAT
        if not rerun_reference and "independent" in previous and (not previous["advances"] or "official" in previous):
            print(json.dumps(previous, indent=2))
            return
    decision["independent_reference"] = REFERENCE_FORMAT
    if rerun_reference:
        decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen on development: sigma={chosen[0]}, disparity difference={chosen[1]}", flush=True)
    del dev

    unpack_audit(args.archives, args.images)
    raft = RaftReference(SOURCE, WEIGHTS, select_device(args.device))
    audit = infer_audit(raft, args.images)
    measures = {
        method: evaluate(audit, method, chosen, args.output / "independent" / method)
        for method in ("native", "border-protected", "texture-protected")
    }
    a, b, c = (measures[method] for method in ("native", "border-protected", "texture-protected"))
    advances = (
        bool(viable) and preserves(c, a, 0.05)
        and c["low_rmse_px"] < a["low_rmse_px"] and c["low_rmse_px"] < b["low_rmse_px"]
    )
    decision.update(independent=measures, advances=advances)
    decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    if advances:
        names, root = SPLITS["official"]
        scenes = []
        for name in names:
            path = root / name
            left, right = read_pair(path)
            truth = read_image(path / "disp1.png")
            scenes.append(make_scene(
                name, left, raft(left, right), scaled_prediction(raft, left, right, 1.25), truth, truth > 0,
            ))
        decision["official"] = {
            method: evaluate(scenes, method, chosen, args.output / "official" / method)
            for method in measures
        }
        decision_path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
