"""Compute transparent diversity diagnostics for report tables."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def split_grid(path: Path):
    image = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    h, w = image.shape
    return np.array([image[r:r+28, c:c+28] for r in range(0, h, 28) for c in range(0, w, 28)])


def stats(path: Path):
    x = split_grid(path)
    distances = np.abs(x[:, None] - x[None]).mean(axis=(2, 3))
    pairwise = distances[np.triu_indices(len(x), 1)]
    return {
        "n_samples": int(len(x)),
        "mean_pixel": float(x.mean()),
        "mean_pairwise_l1": float(pairwise.mean()),
        "minimum_pairwise_l1": float(pairwise.min()),
        "exact_duplicate_pairs": int((pairwise < 1e-8).sum()),
    }


def main():
    paths = {
        "fvsbn": ROOT / "outputs/samples/fvsbn/final_grid.png",
        "made": ROOT / "outputs/samples/autoregressive/final_grid.png",
        "gan": ROOT / "outputs/samples/gan/final_grid.png",
    }
    result = {name: stats(path) for name, path in paths.items() if path.exists()}
    if not result:
        raise SystemExit("No final grids found. Run the model scripts first.")
    out = ROOT / "outputs/histories/sample_diversity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()

