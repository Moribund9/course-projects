"""Left-view disparity from rectified uint8 BGR images."""

from pathlib import Path

import cv2
import numpy as np


DISPARITIES = 256
TEST_SCENES = ("Art", "Dolls", "Reindeer")


def read_image(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    # imdecode also supports Unicode project paths on Windows.
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)
    if image is None or image.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit image: {path}")
    return image


def read_pair(scene: Path) -> tuple[np.ndarray, np.ndarray]:
    left = read_image(scene / "view1.png", cv2.IMREAD_COLOR)
    right = read_image(scene / "view5.png", cv2.IMREAD_COLOR)
    if left.shape != right.shape:
        raise ValueError(f"Left and right image sizes differ: {scene}")
    return left, right


def create_sgbm(max_disparity: int):
    block = 5
    if max_disparity <= 0 or max_disparity % 16:
        raise ValueError("max_disparity must be a positive multiple of 16")
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=max_disparity,
        blockSize=block,
        P1=8 * 3 * block**2,
        P2=32 * 3 * block**2,
        disp12MaxDiff=1,
        uniquenessRatio=8,
        speckleWindowSize=75,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def match(left: np.ndarray, right: np.ndarray, max_disparity: int) -> np.ndarray:
    """Run color SGBM and mark matches outside the real images as invalid."""
    matcher = create_sgbm(max_disparity)
    # Avoid losing the entire search-width strip in the left view.
    left_pad = cv2.copyMakeBorder(left, 0, 0, max_disparity, 0, cv2.BORDER_REPLICATE)
    right_pad = cv2.copyMakeBorder(right, 0, 0, max_disparity, 0, cv2.BORDER_REPLICATE)
    disparity = matcher.compute(left_pad, right_pad)[:, max_disparity:].astype(np.float32) / 16
    x = np.arange(left.shape[1], dtype=np.float32)[None, :]
    disparity[(disparity < 0) | (disparity > x)] = np.nan
    return disparity


def fill_scanlines(disparity: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """In holes, prefer the smaller of the two nearest horizontal disparities."""
    if not valid.any():
        raise ValueError("Stereo matching found no valid correspondences")
    height, width = disparity.shape
    xs = np.broadcast_to(np.arange(width, dtype=np.int32), disparity.shape)
    left_index = np.maximum.accumulate(np.where(valid, xs, -1), axis=1)
    right_index = np.minimum.accumulate(np.where(valid, xs, width)[:, ::-1], axis=1)[:, ::-1]
    before = np.take_along_axis(disparity, left_index.clip(0, width - 1), axis=1)
    after = np.take_along_axis(disparity, right_index.clip(0, width - 1), axis=1)
    filled = np.minimum(
        np.where(left_index >= 0, before, np.inf),
        np.where(right_index < width, after, np.inf),
    )
    good_rows = np.flatnonzero(valid.any(axis=1))
    for row in np.flatnonzero(~valid.any(axis=1)):
        closest = good_rows[np.argmin(np.abs(good_rows - row))]
        filled[row] = filled[closest]
    return filled


def baseline(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    disparity = match(left, right, DISPARITIES)
    return fill_scanlines(disparity, np.isfinite(disparity))


def wls_baseline(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """OpenCV SGBM with its reference confidence-weighted disparity filter."""
    if not hasattr(cv2, "ximgproc"):
        raise RuntimeError("The wls baseline requires the optional opencv-contrib-python build")
    padding = DISPARITIES
    left_pad = cv2.copyMakeBorder(left, 0, 0, padding, padding, cv2.BORDER_REPLICATE)
    right_pad = cv2.copyMakeBorder(right, 0, 0, padding, padding, cv2.BORDER_REPLICATE)
    left_matcher = create_sgbm(DISPARITIES)
    right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)
    disparity_filter = cv2.ximgproc.createDisparityWLSFilter(left_matcher)
    disparity_filter.setLambda(8000)
    disparity_filter.setSigmaColor(1.5)
    left_raw = left_matcher.compute(left_pad, right_pad)
    right_raw = right_matcher.compute(right_pad, left_pad)
    filtered = disparity_filter.filter(left_raw, left_pad, disparity_map_right=right_raw)
    disparity = filtered[:, padding:-padding].astype(np.float32) / 16
    valid = disparity >= 0
    return fill_scanlines(disparity, valid) if not valid.all() else disparity


def blend_candidates(wls: np.ndarray, refined: np.ndarray, *, visibility_aware: bool) -> np.ndarray:
    """Blend uint8 candidates using the right-view coordinate estimated by WLS."""
    reference = encode_disparity(wls).astype(np.float32)
    delta = encode_disparity(refined).astype(np.float32) - reference
    weight = 0.5
    if visibility_aware:
        x = np.arange(reference.shape[1], dtype=np.float32)[None, :]
        weight = 0.5 * ((x - reference) / 16).clip(0, 1)
    return reference + weight * delta


def evidence(
    left: np.ndarray, right: np.ndarray, disparity: np.ndarray, reverse: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute left-right disagreement and RGB reprojection error."""
    h, w = disparity.shape
    y, x = np.indices((h, w), dtype=np.float32)
    right_x = x - np.nan_to_num(disparity, nan=-w)
    sampled = cv2.remap(
        reverse, right_x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan"),
    )
    lr_error = np.abs(disparity - sampled)
    warped = cv2.remap(right, right_x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    photo = np.abs(left.astype(np.float32) - warped).mean(axis=2) / 255
    photo = cv2.blur(photo, (3, 3))
    confidence = np.exp(-np.nan_to_num(lr_error, nan=100) / 2 - 4 * photo)
    confidence[~np.isfinite(lr_error)] = 0
    return confidence, photo


def scale_features(
    left: np.ndarray, right: np.ndarray, max_disparity: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = match(left, right, max_disparity)
    reverse = match(right[:, ::-1], left[:, ::-1], max_disparity)[:, ::-1].copy()
    confidence, photo = evidence(left, right, forward, reverse)
    valid = np.isfinite(forward)
    filled = fill_scanlines(forward, valid)
    return filled, confidence, np.where(valid, photo, 1)


def stereo_features(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Produce confidence fusion and the inputs shared by training and inference."""
    fine, fine_conf, fine_photo = scale_features(left, right, DISPARITIES)
    h, w = fine.shape
    half_size = (max(1, w // 2), max(1, h // 2))
    coarse_image = cv2.resize(left, half_size, interpolation=cv2.INTER_AREA)
    coarse_right = cv2.resize(right, half_size, interpolation=cv2.INTER_AREA)
    coarse, coarse_conf, coarse_photo = scale_features(coarse_image, coarse_right, DISPARITIES // 2)
    coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST) * (w / half_size[0])
    coarse_conf = cv2.resize(coarse_conf, (w, h), interpolation=cv2.INTER_LINEAR)
    coarse_photo = cv2.resize(coarse_photo, (w, h), interpolation=cv2.INTER_LINEAR)

    # Favor full resolution on ties and let strong evidence override fine matches.
    fine_weight = 2 * fine_conf
    coarse_weight = coarse_conf
    blend = coarse_weight / np.maximum(fine_weight + coarse_weight, 1e-6)
    consistent = np.abs(fine - coarse) <= 3
    fused = np.where(
        consistent, fine + blend * (coarse - fine),
        np.where(coarse_weight > fine_weight, coarse, fine),
    )
    # For unsupported pixels, keep the scanline background prior or use a
    # nearby coarse match that still has local evidence.
    reliability = np.maximum(fine_conf, coarse_conf)
    fused = np.where(reliability < 0.05, fine, fused)
    rgb = left[:, :, ::-1].astype(np.float32) / 255
    geometry = np.stack(
        (fused / 255, (fine - fused) / 255, (coarse - fused) / 255,
         fine_conf, coarse_conf, fine_photo, coarse_photo),
    )
    return np.concatenate((geometry, rgb.transpose(2, 0, 1))).astype(np.float32)


def encode_disparity(disparity: np.ndarray) -> np.ndarray:
    if disparity.ndim != 2 or not np.isfinite(disparity).all():
        raise ValueError("Expected a finite two-dimensional disparity map")
    return np.rint(disparity.clip(0, 255)).astype(np.uint8)


def write_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode PNG: {path}")
    path.write_bytes(encoded.tobytes())
