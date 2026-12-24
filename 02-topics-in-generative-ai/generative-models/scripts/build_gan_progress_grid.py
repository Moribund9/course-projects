"""Select GAN checkpoints and make a report-ready 5x4 progress grid."""
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "samples" / "gan"
OUT = ROOT / "outputs" / "figures" / "gan_progress_5x4.png"


def main():
    files = sorted(SRC.glob("epoch_*.png"), key=lambda p: int(p.stem.split("_")[1]))
    if len(files) < 4:
        raise SystemExit("Need at least four GAN epoch grids first.")
    selected = [files[round(i * (len(files) - 1) / 19)] for i in range(20)] if len(files) >= 20 else files
    # A shorter diagnostic run still gets a fixed 5x4 layout by repeating its final stage.
    selected = (selected + [selected[-1]] * 20)[:20]
    tile = Image.open(selected[0]).convert("L")
    label_h = 24
    canvas = Image.new("L", (tile.width * 4, (tile.height + label_h) * 5), color=255)
    draw = ImageDraw.Draw(canvas)
    for i, path in enumerate(selected):
        tile_i = Image.open(path).convert("L")
        row, col = divmod(i, 4)
        x, y = col * tile.width, row * (tile.height + label_h)
        canvas.paste(tile_i, (x, y + label_h))
        draw.text((x + 3, y + 3), path.stem.replace("epoch_", "epoch "), fill=0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print("Saved", OUT)


if __name__ == "__main__":
    main()

