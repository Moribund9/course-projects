"""Sample one trained MADE checkpoint at several temperatures.

This isolates sampling-temperature effects from training effects for the report.
Run from Assignment/ after a MADE checkpoint has been created.
"""
from pathlib import Path
import argparse
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.autoregressive import MADE
from src.utils import get_device, prepare_output_dirs, save_grid, set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(ROOT / "outputs/checkpoints/autoregressive_made.pt"))
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--n-samples", type=int, default=20)
    p.add_argument("--seed", type=int, default=5494)
    args = p.parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    model = MADE(hidden=args.hidden, seed=args.seed).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    out = prepare_output_dirs()["samples"] / "autoregressive_temperature"
    out.mkdir(parents=True, exist_ok=True)
    for temperature in (1.0, 0.8, 0.7):
        samples = model.sample(args.n_samples, device, temperature)
        path = out / f"temperature_{temperature:.1f}.png"
        save_grid(samples.view(-1, 1, 28, 28), path, nrow=5)
        print(f"saved temperature={temperature:.1f}: {path}")


if __name__ == "__main__":
    main()

