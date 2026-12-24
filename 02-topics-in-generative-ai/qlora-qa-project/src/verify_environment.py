"""Verify the local CS5494 GPU environment before downloading a model."""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

REQUIRED = (
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "peft",
    "trl",
    "bitsandbytes",
    "pandas",
    "sklearn",
    "matplotlib",
)


def version(module_name: str) -> str:
    module = importlib.import_module(module_name)
    return getattr(module, "__version__", "unknown")


def main() -> None:
    print("Python:", sys.version.replace("\n", " "))
    print("Executable:", sys.executable)
    print("Platform:", platform.platform())

    failures: list[str] = []
    for name in REQUIRED:
        try:
            print(f"{name}: {version(name)}")
        except (ImportError, OSError, RuntimeError) as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")

    if failures:
        print("\nPACKAGE FAILURES:")
        for failure in failures:
            print("-", failure)
        raise SystemExit(1)

    import torch

    print("PyTorch CUDA runtime:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is unavailable. Check the active environment and PyTorch wheel."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print("Compute capability:", torch.cuda.get_device_capability(0))
    properties = torch.cuda.get_device_properties(0)
    print("GPU memory GiB:", round(properties.total_memory / 1024**3, 2))

    root = Path(__file__).resolve().parents[1]
    for name in ("dataset.zip", "CS5494_train_val_split.csv", "CS5494_evaluate.py"):
        path = root / name
        print(f"{name}: {'OK' if path.is_file() else 'MISSING'}")
        if not path.is_file():
            failures.append(f"missing project file: {path}")

    if failures:
        raise SystemExit(1)
    print("\nENVIRONMENT CHECK PASSED")


if __name__ == "__main__":
    main()
