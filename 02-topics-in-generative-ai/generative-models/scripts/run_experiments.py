"""Run all three assignment experiments with reproducible defaults.

Run from Assignment/: python scripts/run_experiments.py --device auto
Use --quick for a smoke test before a full run.
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(); p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]); p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        commands = [
            [sys.executable, "-m", "src.fvsbn", "--device", args.device, "--max-samples", "512", "--epochs", "1", "--n-samples", "20"],
            [sys.executable, "-m", "src.autoregressive", "--device", args.device, "--max-samples", "512", "--epochs", "1", "--n-samples", "20"],
            [sys.executable, "-m", "src.gan", "--device", args.device, "--max-samples", "512", "--epochs", "1", "--n-samples", "20"],
        ]
    else:
        commands = [
            [sys.executable, "-m", "src.fvsbn", "--device", args.device, "--max-samples", "10000", "--epochs", "30", "--n-samples", "20"],
            [sys.executable, "-m", "src.autoregressive", "--device", args.device, "--max-samples", "10000", "--epochs", "50", "--hidden", "512", "--n-samples", "20"],
            [sys.executable, "-m", "src.gan", "--device", args.device, "--max-samples", "20000", "--epochs", "30", "--n-samples", "20", "--architecture", "dcgan"],
        ]
    for command in commands:
        print("\n$", " ".join(command), flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

