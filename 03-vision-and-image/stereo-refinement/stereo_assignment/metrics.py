"""PSNR on the submitted uint8 pixel values."""

import math

import cv2
import numpy as np


REGION_NAMES = ("outside_right_view", "in_bounds_near_disparity_edge", "other_known", "unknown_reference")
REGION_FIELDS = ("scene", "region", "pixels", "mae_px", "rmse_px", "psnr_db")


def squared_error(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    if prediction.shape != target.shape or target.ndim != 2:
        raise ValueError(f"Expected matching 2D shapes, got {prediction.shape} and {target.shape}")
    return np.square(prediction.astype(np.float32) - target.astype(np.float32))


def psnr(mse: float) -> float:
    return math.inf if mse == 0 else 10 * math.log10(255**2 / mse)


def score(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    error = squared_error(prediction, target)
    known = target > 0
    if not known.any():
        raise ValueError("Ground truth has no known pixels")
    return psnr(float(error.mean())), psnr(float(error[known].mean()))


def region_masks(target: np.ndarray) -> tuple[np.ndarray, ...]:
    known = target > 0
    x = np.arange(target.shape[1], dtype=np.int32)[None, :]
    outside = known & (x < target)
    kernel = np.ones((5, 5), dtype=np.uint8)
    neighborhood_known = cv2.erode(known.astype(np.uint8), kernel) > 0
    low = cv2.erode(target, kernel).astype(np.int16)
    high = cv2.dilate(target, kernel).astype(np.int16)
    near_edge = neighborhood_known & ~outside & ((high - low) >= 8)
    return outside, near_edge, known & ~outside & ~near_edge, ~known


def region_totals(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    squared = squared_error(prediction, target)
    absolute = np.sqrt(squared)
    return np.array([
        (mask.sum(), absolute[mask].sum(dtype=np.float64), squared[mask].sum(dtype=np.float64))
        for mask in region_masks(target)
    ])


def region_rows(scene: str, totals: np.ndarray) -> list[tuple]:
    rows = []
    for name, (count, absolute, squared) in zip(REGION_NAMES, totals):
        if count == 0 or name == "unknown_reference":
            # Zero denotes unknown disparity. Report coverage but no accuracy for it.
            rows.append((scene, name, int(count), "", "", ""))
        else:
            mse = squared / count
            rows.append((scene, name, int(count), absolute / count, math.sqrt(mse), psnr(mse)))
    return rows
