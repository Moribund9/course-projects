"""Color-aware propagation from reliable stereo matches in the left view."""

import numpy as np


SEED_CONFIDENCE = 0.30
BASE_CHANNELS = 10
PRIOR_DELTA, PRIOR_STRENGTH, BORDER_RISK = range(BASE_CHANNELS, BASE_CHANNELS + 3)
BOUNDARY_CHANNELS = BASE_CHANNELS + 3
BOUNDARY_VARIANTS = ("boundary", "boundary-fixed")


def propagate_axis(
    cost: np.ndarray, disparity: np.ndarray, edge_cost: np.ndarray, axis: int
) -> tuple[np.ndarray, np.ndarray]:
    """Extend candidate paths in both directions along one image axis."""
    best = np.moveaxis(cost.copy(), axis, 0)
    values = np.moveaxis(disparity.copy(), axis, 0)
    edges = np.moveaxis(edge_cost, axis, 0)
    length = best.shape[0]
    for start, stop, step in ((1, length, 1), (length - 2, -1, -1)):
        for index in range(start, stop, step):
            neighbor = index - step
            candidate = best[neighbor] + edges[min(neighbor, index)]
            better = candidate < best[index]
            best[index, better] = candidate[better]
            values[index, better] = values[neighbor, better]
    return np.moveaxis(best, 0, axis), np.moveaxis(values, 0, axis)


def boundary_features(features: np.ndarray, *, color_aware: bool = True) -> np.ndarray:
    """Append propagated offset, prior strength and estimated border risk."""
    base = features[0]
    # A scale can support the fused value only if their disparities agree.
    fine = np.where(np.abs(features[1]) <= 3 / 255, features[3], 0)
    coarse = np.where(np.abs(features[2]) <= 3 / 255, features[4], 0)
    confidence = np.maximum(fine, coarse)
    seed_cost = np.where(confidence >= SEED_CONFIDENCE, 8 * (1 - confidence), np.inf)
    if color_aware:
        rgb = features[7:10]
        horizontal_edges = 1 + 20 * np.abs(np.diff(rgb, axis=2)).mean(axis=0)
        vertical_edges = 1 + 20 * np.abs(np.diff(rgb, axis=1)).mean(axis=0)
    else:
        height, width = base.shape
        horizontal_edges = np.ones((height, width - 1), dtype=np.float32)
        vertical_edges = np.ones((height - 1, width), dtype=np.float32)

    cost_h, value_h = propagate_axis(seed_cost, base, horizontal_edges, axis=1)
    cost_hv, value_hv = propagate_axis(cost_h, value_h, vertical_edges, axis=0)
    cost_v, value_v = propagate_axis(seed_cost, base, vertical_edges, axis=0)
    cost_vh, value_vh = propagate_axis(cost_v, value_v, horizontal_edges, axis=1)
    use_hv = cost_hv <= cost_vh
    cost = np.where(use_hv, cost_hv, cost_vh)
    prior = np.where(use_hv, value_hv, value_vh)

    x = np.arange(base.shape[1], dtype=np.float32)[None, :]
    border_risk = ((prior * 255 - x) / 32).clip(0, 1)
    border_risk = np.where(np.isfinite(cost), border_risk, 0)
    weak_match = (1 - confidence / SEED_CONFIDENCE).clip(0, 1)
    strength = weak_match * np.exp(-cost / 128) * (0.35 + 0.65 * border_risk)
    extra = np.stack((prior - base, strength, border_risk)).astype(np.float32)
    return np.concatenate((features, extra))


def fixed_prior_prediction(features: np.ndarray) -> np.ndarray:
    """Use the same half-strength prior as the zero-initialized boundary model."""
    return features[0] * 255 + features[PRIOR_DELTA] * 255 * features[PRIOR_STRENGTH] * 0.5
