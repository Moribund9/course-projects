"""Create report-ready loss/runtime figures from outputs/histories/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / "outputs" / "histories"
FIG = ROOT / "outputs" / "figures"


def load(name):
    with (HIST / name).open() as f:
        return json.load(f)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    files = {"FVSBN": "fvsbn.json", "MADE": "autoregressive.json", "GAN": "gan.json"}
    data = {k: load(v) for k, v in files.items() if (HIST / v).exists()}
    if not data:
        raise SystemExit("No history JSON files found. Run the training scripts first.")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax_bce, ax_gan, ax_runtime = axes
    for name, h in data.items():
        if "train_bce" in h:
            epochs = range(1, len(h["train_bce"]) + 1)
            ax_bce.plot(epochs, h["train_bce"], label=f"{name} ({len(h['train_bce'])} epochs)")
            ax_bce.scatter([len(h["train_bce"])], [h["train_bce"][-1]], s=20)
        if "g_loss" in h:
            epochs = range(1, len(h["g_loss"]) + 1)
            ax_gan.plot(epochs, h["g_loss"], label="Generator")
            ax_gan.plot(epochs, h["d_loss"], label="Discriminator")
    ax_bce.set_title("Binarized models: BCE"); ax_bce.set_xlabel("Epoch"); ax_bce.set_ylabel("BCE"); ax_bce.legend(); ax_bce.grid(alpha=.25)
    ax_bce.text(0.02, 0.04, "FVSBN stops at 30; MADE continues to 80", transform=ax_bce.transAxes, fontsize=8, color="dimgray")
    ax_gan.set_title("GAN losses"); ax_gan.set_xlabel("Epoch"); ax_gan.set_ylabel("BCE-with-logits"); ax_gan.legend(); ax_gan.grid(alpha=.25)
    labels, train, infer = [], [], []
    for name, h in data.items(): labels.append(name); train.append(h["train_seconds"]); infer.append(h["inference_seconds"])
    x = range(len(labels)); bars_train = ax_runtime.bar([i-.18 for i in x], train, width=.36, label="Training"); bars_infer = ax_runtime.bar([i+.18 for i in x], infer, width=.36, label="Inference")
    ax_runtime.set_xticks(list(x), labels); ax_runtime.set_ylabel("Seconds (log scale)"); ax_runtime.set_title("Runtime"); ax_runtime.set_yscale("log"); ax_runtime.legend(); ax_runtime.grid(axis="y", alpha=.25)
    for bars in (bars_train, bars_infer):
        for bar in bars:
            value = bar.get_height()
            ax_runtime.annotate(f"{value:.3g}s", (bar.get_x() + bar.get_width()/2, value), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7, rotation=90)
    fig.tight_layout(); fig.savefig(FIG / "loss_and_runtime.png", dpi=180); plt.close(fig)
    print("Saved", FIG / "loss_and_runtime.png")


if __name__ == "__main__": main()

