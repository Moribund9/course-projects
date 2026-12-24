"""Validate the supplemental runs and export figures and paired effects."""

import numpy as np
import pandas as pd

from prepare_results import (
    FIGURES, METRICS, RESULTS, ROOT, SEEDS, TABLES, checked_run, plt, save_figure,
)


SHIFTS = (0, 0.0625, 0.125, 0.1875, 0.25, 0.5)
VARIANTS = {"global", "aligned", "estimated-local", "estimated-global", "grid-oracle",
            *(f"shift-{value:g}" for value in SHIFTS[1:])}
CAMERA_METHODS = {
    "noisy", "DnCNN-B", "BM3D-estimated-global",
    *(f"{model}-estimated-{scope}" for model in ("FFDNet", "DRUNet")
      for scope in ("local", "global")),
}


def synthetic_inputs():
    ffdnet = {f"FFDNet-{name}" for name in VARIANTS}
    drunet = {f"DRUNet-{name}" for name in VARIANTS}
    cosine = ("cosine-0.4", "cosine-0.7")
    spatial = (*cosine, "step-0.4", "step-0.7")
    power = checked_run("extension-power", "power", "BSD68", SEEDS, {
        f"{condition}-rms{rms}": ffdnet | {"noisy", "DnCNN-B"}
        for condition in cosine for rms in (15, 35)
    })
    source = pd.read_csv(RESULTS / "extension-drunet-fp16" / "images.csv")
    source = source.assign(dataset="BSD68", suite="drunet")
    index = ["condition", "image", "seed", "method"]
    paths = sorted(p.name for p in (ROOT / "data" / "BSD68").glob("*.png"))
    expected = {(condition, image, seed, method)
                for condition in spatial for image in paths for seed in SEEDS
                for method in drunet | {"noisy"}}
    expected |= {(f"uniform-{sigma}", image, SEEDS[0], method)
                 for sigma in (15, 25, 50) for image in paths for method in ("DRUNet-global", "noisy")}
    if len(source) != len(expected) or set(source[index].itertuples(index=False, name=None)) != expected:
        raise ValueError("DRUNet comparison grid is incomplete")
    spatial_rows = source.condition.isin(spatial)
    if (not np.isfinite(source.loc[:, ["psnr", "ssim"]].to_numpy()).all()
            or not np.isfinite(source.loc[spatial_rows, ["psnr_low", "psnr_high"]].to_numpy()).all()
            or source.loc[~spatial_rows, ["psnr_low", "psnr_high"]].notna().any().any()):
        raise ValueError("Invalid DRUNet metrics")
    prior = pd.read_csv(RESULTS / "robustness-bsd68" / "images.csv")
    prior = prior[prior.method.isin(ffdnet | {"noisy", "DnCNN-B"})]
    prior = prior.assign(dataset="BSD68", suite="reference", rms_sigma=25)
    previous_core = pd.read_csv(RESULTS / "full" / "images.csv")
    expected_noisy = pd.concat([
        prior[prior.method.eq("noisy")],
        previous_core[previous_core.method.eq("noisy")
                      & previous_core.condition.str.startswith("uniform-")],
    ]).set_index(index).sort_index()
    actual_noisy = source[source.method.eq("noisy")].set_index(index).sort_index()
    pd.testing.assert_index_equal(actual_noisy.index, expected_noisy.index)
    np.testing.assert_allclose(actual_noisy[list(METRICS)], expected_noisy[list(METRICS)],
                               atol=1e-12, rtol=0, equal_nan=True)
    for dataset, model in ((power, "FFDNet"), (source[spatial_rows], "DRUNet")):
        scores = dataset.pivot(index=index[:-1], columns="method", values="psnr")
        if (scores[f"{model}-grid-oracle"] < scores[f"{model}-global"] - 1e-4).any():
            raise ValueError("The grid includes each known RMS, so its best PSNR must match or improve it")
        oracle = dataset[dataset.method.eq(f"{model}-grid-oracle")]
        if not (oracle.selected_sigma.between(5, 50) & ((oracle.selected_sigma * 2) % 5 == 0)).all():
            raise ValueError("Selected oracle sigma is outside the tested grid")
    return pd.concat([power, source, prior], ignore_index=True), len(power) + len(source)


def effect(scores, group_level):
    """Average within sample units before an image- or capture-cluster bootstrap."""
    pairs = scores.groupby(level=group_level).mean().to_numpy()
    rng = np.random.default_rng(20261121)
    draws = rng.integers(0, len(pairs), size=(10_000, len(pairs)))
    low, high = np.percentile(pairs[draws].mean(axis=1), (2.5, 97.5))
    return {"delta": pairs.mean(), "ci95_lower": low, "ci95_upper": high,
            "units": len(pairs), "positive_units": int((pairs > 0).sum())}


def synthetic_effects(data):
    rows = []
    for metric in METRICS:
        for (suite, condition), group in data.groupby(["suite", "condition"], sort=True):
            if condition.startswith("uniform-"):
                continue
            wide = group.pivot(index=["image", "seed"], columns="method", values=metric)
            model = "DRUNet" if suite == "drunet" else "FFDNet"
            shifted = [f"shift-{value:g}" for value in SHIFTS[1:]]
            requests = [
                (f"{model}-{variant}", f"{model}-{baseline}")
                for variant in ["aligned", *shifted] for baseline in ["global", "grid-oracle"]
            ]
            requests.append((f"{model}-estimated-local", f"{model}-estimated-global"))
            if "DnCNN-B" in wide:
                requests.extend((f"{model}-{variant}", "DnCNN-B")
                                for variant in ("aligned", "estimated-local"))
            for method, baseline in requests:
                delta = wide[method] - wide[baseline]
                if delta.isna().any():
                    raise ValueError(f"Missing paired scores in {condition}: {method}, {baseline}")
                rows.append(dict(suite=suite, condition=condition, metric=metric,
                                 method=method, baseline=baseline, **effect(delta, "image")))
    return pd.DataFrame(rows)


def extended_scalar_grid(data):
    conditions = [f"cosine-{contrast}-rms35" for contrast in (0.4, 0.7)]
    tail = checked_run("extension-power-tail", "power-tail", "BSD68", SEEDS,
                       {condition: {"FFDNet-grid-oracle"} for condition in conditions})
    if not (tail.selected_sigma.between(52.5, 75) & ((tail.selected_sigma * 2) % 5 == 0)).all():
        raise ValueError("Upper-grid sigma falls outside the extension")
    keys = ["condition", "image", "seed"]
    source = data[(data.suite == "power") & data.condition.isin(conditions)]
    primary = source[source.method.eq("FFDNet-grid-oracle")].set_index(keys)
    added = tail.set_index(keys).reindex(primary.index)
    if added.psnr.isna().any():
        raise ValueError("Upper-grid scores do not pair with the original grid")
    picks_upper = added.psnr > primary.psnr
    best = primary[["psnr", "selected_sigma"]].where(~picks_upper, added[["psnr", "selected_sigma"]])
    best = best.rename(columns={"psnr": "oracle_psnr", "selected_sigma": "oracle_sigma"})
    best["original_psnr"] = primary.psnr
    best["original_sigma"] = primary.selected_sigma
    best.to_csv(TABLES / "power-expanded-oracle-per-image.csv", float_format="%.8f")
    rows = []
    for condition in conditions:
        subset = best.xs(condition, level="condition")
        metrics = source[source.condition.eq(condition)].pivot(
            index=["image", "seed"], columns="method", values="psnr"
        )
        for method in ("FFDNet-aligned", "FFDNet-shift-0.0625", "FFDNet-shift-0.125"):
            rows.append(dict(
                condition=condition, method=method, cases=len(subset),
                original_at_50=int(subset.original_sigma.eq(50).sum()),
                expanded_above_50=int(subset.oracle_sigma.gt(50).sum()),
                largest_selected_sigma=subset.oracle_sigma.max(),
                scalar_gain=(subset.oracle_psnr - subset.original_psnr).mean(),
                **effect(metrics[method] - subset.oracle_psnr, "image"),
            ))
    pd.DataFrame(rows).to_csv(TABLES / "power-expanded-oracle.csv", float_format="%.8f", index=False)
    return len(tail)


def camera_results():
    data = pd.read_csv(RESULTS / "extension-camera" / "images.csv")
    keys = ["capture_group", "pair", "method"]
    expected_groups = data["pair"].str.rsplit("_", n=1).str[0]
    if (data.duplicated(keys).any() or len(data) != 700 or data.pair.nunique() != 100
            or not data.capture_group.eq(expected_groups).all()
            or not np.isfinite(data[["psnr", "ssim", "estimated_sigma"]].to_numpy()).all()):
        raise ValueError("Incomplete or invalid PolyU score grid")
    if any(set(methods) != CAMERA_METHODS for _, methods in data.groupby("pair").method):
        raise ValueError("Expected seven methods per PolyU crop")
    group_means = data.groupby(["camera", "capture_group", "method"])[["psnr", "ssim"]].mean()
    group_means.groupby(level=["camera", "method"]).mean().to_csv(
        TABLES / "camera-by-device.csv", float_format="%.8f"
    )
    method_mean = group_means.groupby(level="method").mean()
    method_mean["capture_groups"] = data.capture_group.nunique()
    method_mean["crops"] = data.pair.nunique()
    method_mean.to_csv(TABLES / "camera-methods.csv", float_format="%.8f")
    pairs = []
    for metric in ("psnr", "ssim"):
        pivot = data.pivot(index=["capture_group", "pair"], columns="method", values=metric)
        comparisons = [(method, "noisy") for method in sorted(CAMERA_METHODS - {"noisy"})]
        for family in ("FFDNet", "DRUNet"):
            comparisons.extend([
                (f"{family}-estimated-local", f"{family}-estimated-global"),
                (f"{family}-estimated-local", "DnCNN-B"),
            ])
        comparisons.append(("DRUNet-estimated-local", "FFDNet-estimated-local"))
        for method, baseline in comparisons:
            pairs.append(dict(metric=metric, method=method, baseline=baseline,
                              **effect(pivot[method] - pivot[baseline], "capture_group")))
    return data, pd.DataFrame(pairs)


def plot_synthetic(results):
    paired = results[results.metric.eq("psnr")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), layout="constrained")
    for ax in axes:
        ax.axhline(0, color="#606060", linewidth=0.8, linestyle=":")
        ax.grid(axis="y", color="#dedede", linewidth=0.6)
    for contrast, color, marker, style in (
        (0.4, "#0072B2", "o", "-"), (0.7, "#D55E00", "s", "--")
    ):
        row = paired[paired.method.eq("FFDNet-aligned") & paired.baseline.eq("FFDNet-grid-oracle")]
        conditions = [f"cosine-{contrast}-rms15", f"cosine-{contrast}", f"cosine-{contrast}-rms35"]
        q = row.set_index("condition").loc[conditions]
        plot_ci(axes[0], (15, 25, 35), q, color, marker, style, f"Contrast {contrast}")
    axes[0].set(title="FFDNet across noise levels", xlabel="Global RMS noise (σ)", xticks=(15, 25, 35))
    axes[0].set_ylabel("PSNR difference vs. grid-best scalar (dB)")
    axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.26))
    for model, color, marker, style in (
        ("FFDNet", "#0072B2", "o", "-"), ("DRUNet", "#009E73", "^", "--")
    ):
        names = [f"{model}-aligned", *(f"{model}-shift-{x:g}" for x in SHIFTS[1:])]
        curve = paired[paired.condition.eq("cosine-0.7") & paired.baseline.eq(f"{model}-grid-oracle")]
        q = curve.set_index("method").loc[names]
        plot_ci(axes[1], np.array(SHIFTS) * 100, q, color, marker, style, model)
    axes[1].set(title="Two architectures at RMS 25", xlabel="Map shift (% of period)",
                xticks=np.array(SHIFTS) * 100,
                xticklabels=[f"{shift * 100:g}" for shift in SHIFTS])
    axes[1].tick_params(axis="x", labelsize=7)
    axes[1].legend(frameon=False)
    save_figure(fig, "power-and-architecture")


def plot_ci(ax, x, q, color, marker, style, label):
    mean = q.delta.to_numpy()
    ax.errorbar(x, mean, yerr=[mean - q.ci95_lower, q.ci95_upper - mean], color=color,
                marker=marker, linestyle=style, capsize=2, linewidth=1.25, markersize=4, label=label)


def plot_camera(rows):
    scores = rows[rows.metric.eq("psnr")].set_index(["method", "baseline"])
    methods = ["BM3D-estimated-global", "DnCNN-B", "FFDNet-estimated-global",
               "FFDNet-estimated-local", "DRUNet-estimated-global", "DRUNet-estimated-local"]
    labels = ["BM3D · global", "DnCNN-B", "FFDNet · global", "FFDNet · local",
              "DRUNet · global", "DRUNet · local"]
    left = [(name, "noisy") for name in methods]
    right = [(f"{name}-estimated-local", baseline)
             for name in ("FFDNet", "DRUNet") for baseline in (f"{name}-estimated-global", "DnCNN-B")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25), layout="constrained")
    for ax, keys, labels, title in zip(
        axes, (left, right), (labels, ["FFDNet vs. global", "FFDNet vs. DnCNN-B",
                                     "DRUNet vs. global", "DRUNet vs. DnCNN-B"]),
        ("Restoration vs. noisy input", "Local map vs. alternatives"),
    ):
        series = scores.loc[keys]
        y = np.arange(len(labels))[::-1]
        ax.axvline(0, color="#606060", linewidth=0.9, linestyle=":")
        for idx, ((name, _), row) in enumerate(series.iterrows()):
            local = name.endswith("-local")
            ax.errorbar(row.delta, y[idx], xerr=[[row.delta - row.ci95_lower],
                                               [row.ci95_upper - row.delta]],
                        color=("#D55E00" if local else "#0072B2"), fmt="s" if local else "o",
                        capsize=2.5, markersize=4)
        ax.set(yticks=y, yticklabels=labels, xlabel="Paired PSNR difference (dB)", title=title)
        ax.grid(axis="x", color="#dedede", linewidth=0.6)
    save_figure(fig, "camera-noise")


def main():
    data, new_rows = synthetic_inputs()
    effects = synthetic_effects(data)
    if not TABLES.is_dir() or not FIGURES.is_dir():
        raise ValueError("Prepare the main report tables and figure directory first")
    effects.to_csv(TABLES / "extension-paired-effects.csv", float_format="%.8f", index=False)
    group = ["suite", "condition", "method"]
    summary = data.groupby(group)[list(METRICS)].mean()
    summary.join(data.groupby(group).agg(images=("image", "nunique"),
                                        seeds=("seed", "nunique"))).to_csv(
        TABLES / "extension-methods.csv", float_format="%.8f"
    )
    camera, camera_effects = camera_results()
    expanded_rows = extended_scalar_grid(data)
    camera_effects.to_csv(TABLES / "camera-paired-effects.csv", float_format="%.8f", index=False)
    with plt.rc_context({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42}):
        plot_synthetic(effects)
        plot_camera(camera_effects)
    print(f"Verified {new_rows + expanded_rows:,} new synthetic scores and {len(camera):,} real scores "
          f"covering {camera.capture_group.nunique()} camera capture groups.")


if __name__ == "__main__":
    main()
