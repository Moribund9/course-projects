"""Test whether stereo confidence improves a frozen RAFT-Stereo prediction."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .boundary import boundary_features
from .data import HOLDOUT_SCENES, VALIDATION_SCENES
from .metrics import REGION_FIELDS, psnr, region_masks, region_rows, region_totals, score, squared_error
from .raft_reference import RaftReference
from .refiner import load_refiner, predict_tiles, select_device
from .stereo import (
    TEST_SCENES, blend_candidates, encode_disparity, evidence, read_image, read_pair,
    stereo_features, wls_baseline, write_png,
)


@dataclass(frozen=True)
class Config:
    kind: str
    weight: float
    minimum_alternate: float = 0.0
    minimum_advantage: float = 0.0


@dataclass(frozen=True)
class Matches:
    raft: np.ndarray
    alternate: np.ndarray
    raft_confidence: np.ndarray
    alternate_confidence: np.ndarray
    inside: np.ndarray


@dataclass(frozen=True)
class Scene:
    name: str
    matches: Matches
    truth: np.ndarray
    outside: np.ndarray


REFERENCE = Config("raft", 0.0)
FIXED = tuple(Config("fixed", weight) for weight in (0.05, 0.10, 0.25, 0.50))
GATED = tuple(
    Config("gated", weight, minimum, advantage)
    for minimum, advantage, weight in product((0.35, 0.55), (0.10, 0.20), (0.25, 0.50, 1.0))
)


def match_confidence(
    left: np.ndarray, right: np.ndarray, forward: np.ndarray, reverse: np.ndarray,
) -> np.ndarray:
    width = forward.shape[1]
    x = np.arange(width, dtype=np.float32)[None, :]
    supported_forward = np.where((forward >= 0) & (forward <= x), forward, np.nan)
    supported_reverse = np.where((reverse >= 0) & (reverse <= width - 1 - x), reverse, np.nan)
    confidence, _ = evidence(left, right, supported_forward, supported_reverse)
    return confidence


def estimate(
    raft: RaftReference, alternate, left: np.ndarray, right: np.ndarray,
) -> Matches:
    mirrored_pair = (right[:, ::-1].copy(), left[:, ::-1].copy())
    base = raft(left, right)
    alt = alternate(left, right)
    base_reverse = raft(*mirrored_pair)[:, ::-1].copy()
    alt_reverse = alternate(*mirrored_pair)[:, ::-1].copy()
    x = np.arange(base.shape[1], dtype=np.float32)[None, :]
    inside = (base >= 0) & (alt >= 0) & ((x - np.maximum(base, alt)) >= 4)
    return Matches(
        base, alt, match_confidence(left, right, base, base_reverse),
        match_confidence(left, right, alt, alt_reverse), inside,
    )


def fused_disparity(matches: Matches, config: Config) -> np.ndarray:
    if config.kind == "raft":
        return encode_disparity(matches.raft)
    delta = config.weight * (matches.alternate - matches.raft)
    if config.kind == "gated":
        accepted = (
            matches.inside
            & (matches.raft_confidence <= 0.40)
            & (matches.alternate_confidence >= config.minimum_alternate)
            & ((matches.alternate_confidence - matches.raft_confidence) >= config.minimum_advantage)
        )
        delta = np.where(accepted, delta, 0)
    return encode_disparity(matches.raft + delta)


def scene_predictions(names: tuple[str, ...], directory: Path, raft, alternate) -> list[Scene]:
    scenes = []
    for name in names:
        path = directory / name
        matches = estimate(raft, alternate, *read_pair(path))
        truth = read_image(path / "disp1.png")
        scenes.append(Scene(name, matches, truth, region_masks(truth)[0]))
        print(f"Predicted both directions for {name}", flush=True)
    return scenes


def write_csv(path: Path, fields, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def evaluate(scenes: list[Scene], config: Config, output: Path | None = None) -> dict:
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    scores, known_mse, diagnostics, region_sums = [], [], [], []
    outside_squared = outside_count = changed_pixels = total_pixels = 0
    for scene in scenes:
        prediction = fused_disparity(scene.matches, config)
        full, known = score(prediction, scene.truth)
        scores.append((scene.name, full, known))
        # Invert per-scene PSNR to obtain the same scene-balanced MSE as evaluate.
        known_mse.append(255**2 * 10**(-known / 10))
        squared = squared_error(prediction, scene.truth)
        outside_squared += squared[scene.outside].sum(dtype=np.float64)
        outside_count += int(scene.outside.sum())
        changed_pixels += int(np.count_nonzero(prediction != encode_disparity(scene.matches.raft)))
        total_pixels += prediction.size
        if output is not None:
            write_png(output / f"{scene.name}.png", prediction)
            totals = region_totals(prediction, scene.truth)
            diagnostics.extend(region_rows(scene.name, totals))
            region_sums.append(totals)
    if output is not None:
        write_csv(output / "psnr.csv", ("scene", "psnr_all_db", "psnr_known_db"), scores)
        diagnostics.extend(region_rows("pooled", np.sum(region_sums, axis=0)))
        write_csv(output / "regions.csv", REGION_FIELDS, diagnostics)
    return {
        **asdict(config),
        "mean_full_psnr_db": float(np.mean([row[1] for row in scores])),
        "balanced_known_psnr_db": psnr(float(np.mean(known_mse))),
        "outside_rmse_px": float(np.sqrt(outside_squared / outside_count)),
        "changed_pixels": changed_pixels,
        "total_pixels": total_pixels,
    }


def evaluate_selected(scenes: list[Scene], configs: tuple[Config, ...], output: Path) -> dict:
    rows = {config.kind: evaluate(scenes, config, output / config.kind) for config in configs}
    write_csv(output / "summary.csv", next(iter(rows.values())).keys(), (row.values() for row in rows.values()))
    for kind, row in rows.items():
        print(
            f"{output.name} {kind}: full={row['mean_full_psnr_db']:.4f} dB, "
            f"known={row['balanced_known_psnr_db']:.4f} dB, "
            f"out-of-view RMSE={row['outside_rmse_px']:.4f} px, "
            f"changed={row['changed_pixels']}/{row['total_pixels']}",
            flush=True,
        )
    return rows


def run(args) -> None:
    device = select_device(args.device)
    raft = RaftReference(args.raft_source, args.raft_checkpoint, device)
    refiner = load_refiner(args.refiner_checkpoint, device)
    if refiner.variant != "boundary":
        raise ValueError("The alternate candidate requires the trained V2 checkpoint")

    def alternate(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        features = boundary_features(stereo_features(left, right))
        prediction = predict_tiles(refiner, features, device)
        return blend_candidates(wls_baseline(left, right), prediction, visibility_aware=True)

    args.output.mkdir(parents=True, exist_ok=False)
    validation = scene_predictions(VALIDATION_SCENES, Path("data/middlebury2006"), raft, alternate)
    grid = {config: evaluate(validation, config) for config in (REFERENCE, *FIXED, *GATED)}
    write_csv(args.output / "validation_grid.csv", grid[REFERENCE].keys(), (r.values() for r in grid.values()))
    fixed = max(FIXED, key=lambda config: grid[config]["balanced_known_psnr_db"])
    gated = max(GATED, key=lambda config: grid[config]["balanced_known_psnr_db"])
    selected = (REFERENCE, fixed, gated)
    decision = {
        "selected_on": "validation",
        "configs": [asdict(config) for config in selected],
        "validation": evaluate_selected(validation, selected, args.output / "validation"),
    }
    record = args.output / "decision.json"
    record.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    del validation

    holdout = scene_predictions(HOLDOUT_SCENES, Path("data/middlebury-holdout"), raft, alternate)
    measured = evaluate_selected(holdout, selected, args.output / "holdout")
    baseline, candidate = measured["raft"], measured["gated"]
    checks = {
        "validation_known_gain": (
            grid[gated]["balanced_known_psnr_db"] > grid[REFERENCE]["balanced_known_psnr_db"]
        ),
        "holdout_full_gain_at_least_0.05_db": (
            candidate["mean_full_psnr_db"] >= baseline["mean_full_psnr_db"] + 0.05
        ),
        "holdout_known_preserved": (
            candidate["balanced_known_psnr_db"] >= baseline["balanced_known_psnr_db"]
        ),
        "holdout_outside_rmse_within_0.01_px": (
            candidate["outside_rmse_px"] <= baseline["outside_rmse_px"] + 0.01
        ),
    }
    decision.update(holdout=measured, checks=checks, advances_to_official=all(checks.values()))
    record.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    if decision["advances_to_official"]:
        official = scene_predictions(TEST_SCENES, Path("data/StereoMatchingTestings"), raft, alternate)
        decision["official"] = evaluate_selected(official, selected, args.output / "official")
        record.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(f"Advances to official evaluation: {decision['advances_to_official']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/raft-fusion-study"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--raft-source", type=Path, default=Path("data/reference-raft-stereo/RAFT-Stereo-main"))
    parser.add_argument(
        "--raft-checkpoint", type=Path, default=Path("data/reference-raft-stereo/raftstereo-sceneflow.pth"),
    )
    parser.add_argument("--refiner-checkpoint", type=Path, default=Path("runs/boundary-v2/best.pt"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
