"""Create compact report-ready ablation, temperature, and reproducibility artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_ablation_summary():
    specs = [
        ("FVSBN\n5k/30", OUT / "ablations/fvsbn_5000_e30/fvsbn.json", "bce"),
        ("FVSBN\n10k/30", OUT / "ablations/fvsbn_10000/fvsbn.json", "bce"),
        ("MADE\nh=256/50", OUT / "ablations/made_hidden256_e50/autoregressive.json", "bce"),
        ("MADE\nh=512/50", OUT / "ablations/made_hidden512/autoregressive.json", "bce"),
        ("MLP-GAN", OUT / "ablations/gan_mlp/gan.json", "g"),
        ("DCGAN", OUT / "ablations/gan_dcgan/gan.json", "g"),
    ]
    labels, values, times, colors = [], [], [], []
    for label, path, kind in specs:
        if not path.exists():
            continue
        d = read_json(path); labels.append(label); times.append(d["train_seconds"])
        values.append(d["train_bce"][-1] if kind == "bce" else d["g_loss"][-1])
        colors.append("#2f6f9f" if kind == "bce" else "#d47d2f")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = range(len(labels))
    axes[0].bar(list(x), values, color=colors)
    axes[0].set_title("Final training objective (within model family)")
    axes[0].set_ylabel("BCE / generator loss")
    axes[0].set_xticks(list(x), labels, rotation=25, ha="right")
    axes[0].grid(axis="y", alpha=.25)
    axes[0].text(.02, .02, "Do not compare BCE and GAN losses directly", transform=axes[0].transAxes, fontsize=8, color="dimgray")
    axes[1].bar(list(x), times, color=colors)
    axes[1].set_title("Training time")
    axes[1].set_ylabel("Seconds")
    axes[1].set_xticks(list(x), labels, rotation=25, ha="right")
    axes[1].grid(axis="y", alpha=.25)
    for i, value in enumerate(times):
        axes[1].text(i, value, f"{value:.1f}s", ha="center", va="bottom", fontsize=8, rotation=90)
    fig.tight_layout(); FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "ablation_summary.png", dpi=200); plt.close(fig)


def make_temperature_grid():
    paths = [OUT / "samples/autoregressive_temperature" / f"temperature_{t:.1f}.png" for t in (1.0, .8, .7)]
    if not all(p.exists() for p in paths):
        return
    tiles = [Image.open(p).convert("L") for p in paths]
    label_h = 28
    canvas = Image.new("L", (tiles[0].width * 3, tiles[0].height + label_h), color=255)
    draw = ImageDraw.Draw(canvas)
    for i, (tile, temp) in enumerate(zip(tiles, (1.0, .8, .7))):
        x = i * tile.width; canvas.paste(tile, (x, label_h)); draw.text((x + 4, 5), f"temperature={temp:.1f}", fill=0)
    canvas.save(FIG / "made_temperature_comparison.png")


def make_reproducibility_table():
    specs = [
        ("FVSBN", "Binarized MNIST", OUT / "histories/fvsbn.json", "0.8", "Adam, 1e-3"),
        ("MADE", "Binarized MNIST", OUT / "histories/autoregressive.json", "0.8", "Adam, 1e-3"),
        ("DCGAN", "Original MNIST", OUT / "histories/gan.json", "n/a", "Adam, 2e-4, beta1=.5"),
    ]
    rows = []
    for model, data, path, temperature, optimizer in specs:
        if not path.exists():
            continue
        d = read_json(path)
        rows.append([
            model,
            data,
            f"{d['dataset_size']:,}",
            str(d["epochs"]),
            str(d["batch_size"]),
            optimizer,
            temperature,
            str(d["device"]).upper(),
            f"{d['train_seconds']:.2f}",
            f"{d['inference_seconds']:.3f}",
        ])
    headers = ["Model", "Data", "Train samples", "Epochs", "Batch", "Optimizer", "Sampling temp", "Device", "Train s", "Inference s"]
    path = OUT / "reproducibility_table.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(headers); writer.writerows(rows)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    (OUT / "reproducibility_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make_ablation_summary(); make_temperature_grid(); make_reproducibility_table()
    print("Saved report figures and reproducibility tables under outputs/")

