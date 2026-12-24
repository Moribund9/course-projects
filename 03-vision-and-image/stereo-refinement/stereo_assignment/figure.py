"""Build a report panel from disparity PNGs at fixed display scales."""

from pathlib import Path

import cv2
import numpy as np

from .stereo import read_image, write_png


UNKNOWN_COLOR = (170, 35, 170)
ERROR_LIMIT = 32


def comparison_figure(
    scene: Path,
    results: list[tuple[str, Path]],
    roi: tuple[int, int, int, int],
    output: Path,
) -> None:
    image = read_image(scene / "view1.png", cv2.IMREAD_COLOR)
    reference = read_image(scene / "disp1.png")
    if reference.shape != image.shape[:2]:
        raise ValueError("Reference disparity and left image dimensions differ")
    x, y, width, height = roi
    if width < 1 or height < 1 or min(x, y) < 0 or x + width > image.shape[1] or y + height > image.shape[0]:
        raise ValueError("ROI must be a positive rectangle inside the left image")
    crop = np.s_[y:y + height, x:x + width]
    truth = reference[crop]
    known = truth > 0
    truth_panel = cv2.cvtColor(truth, cv2.COLOR_GRAY2BGR)
    truth_panel[~known] = UNKNOWN_COLOR
    columns = [("Left RGB", image[crop], None), ("Reference", truth_panel, None)]
    for label, folder in results:
        prediction = read_image(folder / f"{scene.name}.png")
        if prediction.shape != reference.shape:
            raise ValueError(f"Unexpected disparity shape for {label}: {prediction.shape}")
        predicted_crop = prediction[crop]
        disparity = cv2.cvtColor(predicted_crop, cv2.COLOR_GRAY2BGR)
        absolute = np.abs(predicted_crop.astype(np.int16) - truth)
        scaled = np.rint(absolute.clip(0, ERROR_LIMIT) * (255 / ERROR_LIMIT)).astype(np.uint8)
        error = cv2.applyColorMap(scaled, cv2.COLORMAP_VIRIDIS)
        error[~known] = UNKNOWN_COLOR
        columns.append((label, disparity, error))

    panel_w = max(width, 175)
    gap, header, footer = 8, 58, 60
    panel_pitch = panel_w + gap
    canvas_w = max(panel_pitch * len(columns) + gap, 650)
    canvas = np.full((header + 2 * height + 3 * gap + footer, canvas_w, 3), 255, np.uint8)
    ink = (30, 30, 30)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, f"{scene.name} | crop x={x}, y={y}, {width} x {height}",
                (gap, 20), font, 0.52, ink, 1, cv2.LINE_AA)
    for column, (label, top, bottom) in enumerate(columns):
        left = gap + column * panel_pitch
        top_y = header + gap
        short_label = label if len(label) <= 22 else label[:19] + "..."
        cv2.putText(canvas, short_label, (left, 49), font, 0.54, ink, 1, cv2.LINE_AA)
        canvas[top_y:top_y + height, left:left + width] = top
        bottom_y = top_y + height + gap
        if bottom is not None:
            canvas[bottom_y:bottom_y + height, left:left + width] = bottom

    legend_y = header + 2 * height + 3 * gap + 8
    gray = np.tile(np.arange(256, dtype=np.uint8), (9, 1))
    canvas[legend_y:legend_y + 9, gap:gap + 256] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    start = gap + 290
    canvas[legend_y:legend_y + 9, start:start + 256] = cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)
    for left, caption in ((gap, "Disparity: 0 to 255 px"), (start, "Absolute error: 0 to 32+ px")):
        cv2.putText(canvas, caption, (left, legend_y + 27), font, 0.44, ink, 1, cv2.LINE_AA)
    canvas[legend_y + 34:legend_y + 44, gap:gap + 10] = UNKNOWN_COLOR
    cv2.putText(canvas, "Unknown reference", (gap + 16, legend_y + 43),
                font, 0.4, ink, 1, cv2.LINE_AA)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_png(output, canvas)
