"""Prepare data, train, evaluate or package Assignment 2."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .boundary import BOUNDARY_VARIANTS, boundary_features, fixed_prior_prediction
from .data import HOLDOUT_SCENES, VALIDATION_SCENES, prepare, prepare_boundary, prepare_holdout
from .metrics import REGION_FIELDS, psnr, region_rows, region_totals, score
from .stereo import (
    TEST_SCENES, baseline, blend_candidates, encode_disparity, read_image, read_pair, stereo_features,
    wls_baseline, write_png,
)


METRIC_FIELDS = ("scene", "psnr_all_db", "psnr_known_db")
OFFICIAL_DATA = Path("data/StereoMatchingTestings")
EXTERNAL_DATA = Path("data/middlebury2006")
HOLDOUT_DATA = Path("data/middlebury-holdout")
HOLDOUT_ARCHIVES = Path("data/middlebury-holdout-zips")
BASE_CACHE = Path("data/cache")
BOUNDARY_CACHE = Path("data/cache-boundary")
HYBRID_METHODS = ("hybrid-flat", "hybrid")
RAFT_SOURCE = Path("data/reference-raft-stereo/RAFT-Stereo-main")


def publish_file(source: Path, output: Path) -> None:
    # Moving directly from a private staging directory preserves its restrictive ACL on Windows.
    stream = NamedTemporaryFile(dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream, source.open("rb") as content:
            copyfileobj(content, stream)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def evaluate(args) -> None:
    model = None
    raft = None
    checkpoint_bytes = None
    tag = args.method
    if args.method == "refined" or args.method in HYBRID_METHODS:
        if args.checkpoint is None:
            raise ValueError(f"{args.method} evaluation needs --checkpoint")
        from .refiner import load_refiner, predict_tiles, select_device

        device = select_device(args.device)
        checkpoint_bytes = args.checkpoint.read_bytes()
        model = load_refiner(BytesIO(checkpoint_bytes), device)
        if args.method in HYBRID_METHODS and model.variant != "boundary":
            raise ValueError("The hybrid uses a trained boundary (V2) checkpoint")
        if args.method == "refined" and model.variant != "full":
            tag = model.variant
    elif args.method == "raft-stereo":
        if args.checkpoint is None:
            raise ValueError("RAFT-Stereo evaluation needs --checkpoint")
        from .raft_reference import RaftReference
        from .refiner import select_device

        raft = RaftReference(args.raft_source, args.checkpoint, select_device(args.device))
    names, default_source = {
        "official": (TEST_SCENES, OFFICIAL_DATA),
        "validation": (VALIDATION_SCENES, EXTERNAL_DATA),
        "holdout": (HOLDOUT_SCENES, HOLDOUT_DATA),
    }[args.split]
    source = args.data or default_source
    root = Path("results") if args.split == "official" else Path("results") / args.split
    output = args.output or root / tag
    predictions = {}
    rows = []
    diagnostics = []
    totals_by_scene = []
    known_mse = []
    for scene in names:
        path = source / scene
        left, right = read_pair(path)
        if args.method == "baseline":
            disparity = baseline(left, right)
        elif args.method == "wls":
            disparity = wls_baseline(left, right)
        elif raft is not None:
            disparity = raft(left, right)
        else:
            features = stereo_features(left, right)
            fixed_prior = args.method in ("boundary-prior", "spatial-prior")
            if fixed_prior or (model is not None and model.uses_boundary):
                features = boundary_features(features, color_aware=args.method != "spatial-prior")
            if model is not None:
                disparity = predict_tiles(model, features, device)
                if args.method in HYBRID_METHODS:
                    disparity = blend_candidates(
                        wls_baseline(left, right), disparity, visibility_aware=args.method == "hybrid",
                    )
            elif fixed_prior:
                disparity = fixed_prior_prediction(features)
            else:
                disparity = features[0] * 255
        predictions[scene] = encode_disparity(disparity)
        truth = read_image(path / "disp1.png")
        full, known = score(predictions[scene], truth)
        totals = region_totals(predictions[scene], truth)
        totals_by_scene.append(totals)
        diagnostics.extend(region_rows(scene, totals))
        valid = totals[:-1].sum(axis=0)
        known_mse.append(valid[2] / valid[0])
        rows.append((scene, full, known))
        print(f"{tag} | {scene}: all={full:.4f} dB  known={known:.4f} dB", flush=True)
    diagnostics.extend(region_rows("pooled", np.sum(totals_by_scene, axis=0)))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as stage:
        staging = Path(stage)
        for scene, prediction in predictions.items():
            write_png(staging / f"{scene}.png", prediction)
        with (staging / "psnr.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(METRIC_FIELDS)
            writer.writerows(rows)
        with (staging / "regions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(REGION_FIELDS)
            writer.writerows(diagnostics)
        if checkpoint_bytes is not None:
            (staging / "refiner.pt").write_bytes(checkpoint_bytes)
        for path in staging.iterdir():
            publish_file(path, output / path.name)
    if model is None:
        (output / "refiner.pt").unlink(missing_ok=True)
    print(f"Mean scene PSNR: all={np.mean([row[1] for row in rows]):.4f} dB")
    print(f"PSNR from mean scene known-pixel MSE: {psnr(float(np.mean(known_mse))):.4f} dB")
    print(f"Outputs: {output}")


def compare(args) -> None:
    from .figure import comparison_figure

    results = []
    for spec in args.result:
        label, separator, path = spec.partition("=")
        if not separator or not label.strip() or not path.strip():
            raise ValueError("Each --result must be in LABEL=DIRECTORY form")
        results.append((label.strip(), Path(path)))
    scene = args.data / args.scene
    comparison_figure(scene, results, tuple(args.roi), args.output)
    print(f"Comparison figure: {args.output}")


def package(args) -> None:
    if not args.report.is_file() or not args.report.read_bytes().startswith(b"%PDF-"):
        raise ValueError("Provide the completed 1–6 page report as a PDF")
    results = args.results
    with (results / "psnr.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [row["scene"] for row in rows] != list(TEST_SCENES):
        raise ValueError("PSNR CSV must have one row for each official scene in order")
    for scene, row in zip(TEST_SCENES, rows):
        target = read_image(args.data / scene / "disp1.png")
        predicted = read_image(results / f"{scene}.png")
        measured = score(predicted, target)
        reported = tuple(float(row[field]) for field in METRIC_FIELDS[1:])
        if not np.allclose(measured, reported, rtol=0, atol=0.0001):
            raise ValueError(f"Stored PSNR does not match the disparity PNG for {scene}")
    project = Path(__file__).resolve().parent.parent
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        archive_path = Path(stage) / "submission.zip"
        with ZipFile(archive_path, "w", ZIP_DEFLATED) as bundle:
            bundle.write(args.report, "report.pdf")
            for name in ("README.md", "requirements.txt"):
                bundle.write(project / name, name)
            for source in sorted(Path(__file__).parent.glob("*.py")):
                bundle.write(source, f"stereo_assignment/{source.name}")
            for name in (*[f"{scene}.png" for scene in TEST_SCENES], "psnr.csv"):
                bundle.write(results / name, f"results/{name}")
            if (results / "refiner.pt").is_file():
                bundle.write(results / "refiner.pt", "results/refiner.pt")
        publish_file(archive_path, args.output)
    print(f"Submission ZIP: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="Prepare external training and validation data")
    prepare_parser.add_argument("--archives", type=Path)
    prepare_parser.add_argument("--data", type=Path)
    prepare_parser.add_argument("--holdout", action="store_true", help="Unpack the six frozen holdout scenes")
    prepare_parser.add_argument("--cache", type=Path, default=BASE_CACHE)
    prepare_parser.add_argument("--with-boundary", action="store_true")
    prepare_parser.add_argument("--boundary-cache", type=Path, default=BOUNDARY_CACHE)

    train_parser = commands.add_parser("train", help="Train the residual CNN")
    train_parser.add_argument("--cache", type=Path)
    train_parser.add_argument("--run", type=Path)
    train_parser.add_argument("--variant", choices=("full", "rgb-only", "no-confidence", *BOUNDARY_VARIANTS), default="full")
    train_parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--steps-per-epoch", type=int, default=100)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--crop", type=int, default=128)
    train_parser.add_argument("--lr", type=float, default=3e-4)
    train_parser.add_argument("--seed", type=int, default=42)

    evaluate_parser = commands.add_parser("evaluate", help="Predict and score the selected scenes")
    evaluate_parser.add_argument("--split", choices=("official", "validation", "holdout"), default="official")
    evaluate_parser.add_argument("--data", type=Path)
    evaluate_parser.add_argument(
        "--method",
        choices=("baseline", "wls", "fusion", "spatial-prior", "boundary-prior", "refined", "raft-stereo",
                 *HYBRID_METHODS),
        required=True,
    )
    evaluate_parser.add_argument("--checkpoint", type=Path)
    evaluate_parser.add_argument("--raft-source", type=Path, default=RAFT_SOURCE)
    evaluate_parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    evaluate_parser.add_argument("--output", type=Path)

    compare_parser = commands.add_parser("compare", help="Make a disparity and error panel for one crop")
    compare_parser.add_argument("--data", type=Path, default=OFFICIAL_DATA)
    compare_parser.add_argument("--scene", choices=TEST_SCENES + VALIDATION_SCENES + HOLDOUT_SCENES, required=True)
    compare_parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"), required=True)
    compare_parser.add_argument("--result", metavar="LABEL=DIRECTORY", action="append", required=True)
    compare_parser.add_argument("--output", type=Path, required=True)

    package_parser = commands.add_parser("package", help="Build a Canvas submission ZIP")
    package_parser.add_argument("--data", type=Path, default=OFFICIAL_DATA)
    package_parser.add_argument("--results", type=Path, required=True)
    package_parser.add_argument("--report", type=Path, required=True)
    package_parser.add_argument("--output", type=Path, default=Path("submission.zip"))
    args = parser.parse_args()
    if args.command == "prepare" and args.holdout:
        prepare_holdout(args.archives or HOLDOUT_ARCHIVES, args.data or HOLDOUT_DATA)
    elif args.command == "prepare":
        prepare(args.archives or Path("data/middlebury2006-zips"), args.data or EXTERNAL_DATA, args.cache)
        if args.with_boundary:
            prepare_boundary(args.cache, args.boundary_cache)
    elif args.command == "train":
        from .train import train

        args.cache = args.cache or (BOUNDARY_CACHE if args.variant in BOUNDARY_VARIANTS else BASE_CACHE)
        args.run = args.run or Path("runs") / ("refiner" if args.variant == "full" else args.variant)
        train(args)
    elif args.command == "evaluate":
        evaluate(args)
    elif args.command == "compare":
        compare(args)
    else:
        package(args)


if __name__ == "__main__":
    main()
