"""Compare practical grayscale denoising on published PolyU camera-noise pairs."""

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import ROOT, quality
from evaluate_extension import build_drunet, score_predictions
from evaluate_robustness import estimate_map, load_models


DATA = ROOT / "data" / "PolyU"
LUMA = np.asarray([0.299, 0.587, 0.114], dtype=np.float32)


def camera_pairs():
    tree = json.loads((DATA / "source-tree.json").read_text(encoding="utf-8"))["tree"]
    pairs = {}
    for entry in tree:
        match = re.fullmatch(r"CroppedImages/(.+)_(mean|real)\.JPG", entry["path"], re.IGNORECASE)
        if not match:
            continue
        name, role = match.groups()
        local = DATA / Path(entry["path"]).name
        blob = local.read_bytes()
        prefix = f"blob {len(blob)}\0".encode()
        if len(blob) != entry["size"] or hashlib.sha1(prefix + blob).hexdigest() != entry["sha"]:
            raise ValueError(f"Repository blob mismatch: {local.name}")
        pairs.setdefault(name, {})[role.lower()] = local
    if len(pairs) != 100 or any(set(paths) != {"mean", "real"} for paths in pairs.values()):
        raise ValueError("Expected 100 clean-reference/noisy pairs")
    return sorted(pairs.items())


def read_luma(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    if rgb.shape != (512, 512, 3):
        raise ValueError(f"Unexpected shape {rgb.shape} for {path.name}")
    return (rgb @ LUMA / 255).astype(np.float32)


@torch.inference_mode()
def run(output, limit):
    print(f"PolyU | {torch.__version__} | {torch.cuda.get_device_name()}", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    ffdnet, dncnn = load_models()
    drunet = build_drunet("cuda")
    sys.path.insert(0, str(ROOT / "vendor"))
    from bm3d import bm3d

    output.mkdir(parents=True, exist_ok=True)
    pairs = camera_pairs()[:limit]
    with (output / "images.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("pair", "capture_group", "camera", "method",
                                                    "psnr", "ssim", "estimated_sigma"))
        writer.writeheader()
        for count, (name, files) in enumerate(pairs, 1):
            noisy = read_luma(files["real"])
            estimated, scalar = estimate_map(noisy)
            observed = torch.from_numpy(noisy).cuda()[None, None]
            maps = {"estimated-local": estimated, "estimated-global": scalar}
            predictions = {
                "noisy": noisy,
                "DnCNN-B": dncnn(observed)[0, 0].cpu().numpy(),
                "BM3D-estimated-global": bm3d(noisy, sigma_psd=scalar),
            }
            for name_of_model, model in (("FFDNet", ffdnet), ("DRUNet", drunet)):
                restored, _ = score_predictions(
                    model, observed, noisy, maps, spatial=False, batch_size=2
                )
                predictions.update({f"{name_of_model}-{tag}": image
                                    for tag, image in restored.items()})
            clean = read_luma(files["mean"])
            capture_group = name.rsplit("_", 1)[0]
            camera = name.split("_", 1)[0]
            for method, prediction in predictions.items():
                if prediction.shape != clean.shape or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid prediction: {name}, {method}")
                score = quality(clean, prediction, estimated, False)
                writer.writerow(dict(pair=name, capture_group=capture_group, camera=camera,
                                     method=method, psnr=score["psnr"], ssim=score["ssim"],
                                     estimated_sigma=255 * scalar))
            stream.flush()
            print(f"{count}/{len(pairs)} {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=range(1, 101))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.limit)
