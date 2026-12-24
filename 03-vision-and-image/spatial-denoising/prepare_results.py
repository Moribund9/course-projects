"""Validate completed runs and export paired statistics and presentation figures."""

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cs5187-denoising-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = ROOT / "figures"
SEEDS = (5187, 5188, 5189)
SHIFTS = (0, 0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5)
METRICS = ("psnr", "ssim", "psnr_low", "psnr_high")
INDEX = ["suite", "dataset", "condition", "image", "seed"]
CORE_BASELINES = {"noisy", "BM3D", "DnCNN-B", "FFDNet-global"}
EXTRA_METHODS = {
    "noisy", "DnCNN-B", "FFDNet-global", "FFDNet-aligned", "FFDNet-grid-oracle",
    "FFDNet-estimated-local", "FFDNet-estimated-global",
    "FFDNet-aligned-scale-0.8", "FFDNet-aligned-scale-1.2",
    *(f"FFDNet-shift-{shift:g}" for shift in SHIFTS[1:]),
}
CORE_METHODS = {
    **{f"uniform-{sigma}": CORE_BASELINES for sigma in (15, 25, 50)},
    **{f"spatial-{contrast}": CORE_BASELINES | {"FFDNet-aligned"} | {
        f"FFDNet-shift-{shift:g}" for shift in (0.125, 0.25, 0.375, 0.5)}
       for contrast in (0.4, 0.7)},
}


def checked_run(folder, suite, dataset, seeds, expected):
    path = RESULTS / folder / "images.csv"
    rows = pd.read_csv(path)
    rows = rows.assign(suite=suite, dataset=dataset)
    key = INDEX + ["method"]
    if rows.duplicated(key).any():
        raise ValueError(f"Duplicate keys in {path}")

    image_names = sorted(p.name for p in (ROOT / "data" / dataset).glob("*.png"))
    count = {"BSD68": 68, "Set12": 12}[dataset]
    if len(image_names) != count:
        raise ValueError(f"Expected {count} images for {dataset}")
    expected_keys = {
        (suite, dataset, condition, name, seed, method)
        for condition, methods in expected.items()
        for name in image_names
        for seed in seeds
        for method in methods
    }
    if set(rows[key].itertuples(index=False, name=None)) != expected_keys:
        raise ValueError(f"Incomplete or unexpected comparison grid in {path}")

    spatial = ~rows.condition.str.startswith("uniform-")
    if not np.isfinite(rows.loc[:, ["psnr", "ssim"]]).to_numpy().all():
        raise ValueError(f"Non-finite whole-image scores in {path}")
    if not np.isfinite(rows.loc[spatial, ["psnr_low", "psnr_high"]]).to_numpy().all():
        raise ValueError(f"Non-finite regional scores in {path}")
    if not rows.loc[~spatial, ["psnr_low", "psnr_high"]].isna().to_numpy().all():
        raise ValueError(f"Unexpected regional scores for uniform noise in {path}")
    return rows


def load_runs():
    def extras(include_step):
        patterns = ("cosine", "step") if include_step else ("cosine",)
        return {f"{pattern}-{contrast}": EXTRA_METHODS
                for pattern in patterns for contrast in (0.4, 0.7)}

    main = pd.concat([
        checked_run("full", "main", "BSD68", SEEDS[:1], CORE_METHODS),
        checked_run("repeats", "main", "BSD68", SEEDS[1:], CORE_METHODS),
    ], ignore_index=True)
    bsd = checked_run("robustness-bsd68", "robustness", "BSD68", SEEDS, extras(True))
    set12 = checked_run("robustness-set12", "robustness", "Set12", SEEDS, extras(False))

    join = ["dataset", "condition", "image", "seed", "method"]
    expected = main[main.condition.str.startswith("spatial-") & (main.method != "BM3D")].copy()
    expected["condition"] = expected.condition.str.replace("spatial-", "cosine-", regex=False)
    comparison = expected.merge(bsd, on=join, suffixes=("_main", "_extra"), validate="one_to_one")
    if len(comparison) != len(expected):
        raise ValueError("Cosine repeat coverage differs across the two evaluators")
    for metric in METRICS:
        np.testing.assert_allclose(
            comparison[f"{metric}_main"], comparison[f"{metric}_extra"], atol=1e-4, rtol=0
        )
    for frame in (bsd, set12):
        scores = frame.pivot(index=INDEX, columns="method", values="psnr")
        if (scores["FFDNet-grid-oracle"] < scores["FFDNet-global"] - 1e-4).any():
            raise ValueError("Best-grid scalar must match or improve on its included RMS candidate")
    return pd.concat([main, bsd, set12], ignore_index=True)


def paired_statistics(data):
    contrasts = {
        "FFDNet-global": [
            "FFDNet-aligned", "DnCNN-B", "BM3D", "FFDNet-grid-oracle",
            *(f"FFDNet-shift-{shift:g}" for shift in SHIFTS[1:]),
        ],
        "FFDNet-grid-oracle": [
            "FFDNet-aligned", *(f"FFDNet-shift-{shift:g}" for shift in SHIFTS[1:]),
        ],
        "DnCNN-B": ["FFDNet-aligned", "FFDNet-estimated-local"],
        "FFDNet-estimated-global": ["FFDNet-estimated-local"],
        "FFDNet-aligned": ["FFDNet-aligned-scale-0.8", "FFDNet-aligned-scale-1.2"],
    }
    rows = []
    for metric in METRICS:
        wide = data.pivot(index=INDEX, columns="method", values=metric)
        for (suite, dataset, condition), group in wide.groupby(level=INDEX[:3]):
            for baseline, methods in contrasts.items():
                if baseline not in group or group[baseline].isna().all():
                    continue
                for method in methods:
                    if method not in group or group[method].isna().all():
                        continue
                    paired = group[method] - group[baseline]
                    if paired.isna().any():
                        raise ValueError(f"Unpaired measurements for {condition}, {method}, {baseline}")
                    samples = paired.groupby(level="image").mean().to_numpy()
                    generator = np.random.default_rng(20261121)
                    draws = generator.integers(0, len(samples), size=(10_000, len(samples)))
                    lower, upper = np.quantile(samples[draws].mean(axis=1), (0.025, 0.975))
                    seed_means = paired.groupby(level="seed").mean()
                    rows.append({
                        "suite": suite, "dataset": dataset, "condition": condition,
                        "metric": metric, "method": method, "baseline": baseline,
                        "images": len(samples), "seeds": len(seed_means),
                        "mean_delta": samples.mean(), "ci95_lower": lower, "ci95_upper": upper,
                        "seed_mean_sd": seed_means.std(ddof=1),
                        "positive_images": int((samples > 0).sum()),
                    })
    return pd.DataFrame(rows)


def plot_shift(contrasts):
    rows = contrasts[(contrasts.suite == "robustness") & (contrasts.metric == "psnr")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, layout="constrained")
    names = ["FFDNet-aligned", *(f"FFDNet-shift-{shift:g}" for shift in SHIFTS[1:])]
    for ax, baseline, title in zip(
        axes, ("FFDNet-global", "FFDNet-grid-oracle"), ("Fixed global RMS", "Best scalar on grid")
    ):
        ax.axhline(0, color="#606060", linewidth=0.8, linestyle=":")
        for contrast, color, marker, linestyle in (
            (0.4, "#0072B2", "o", "-"), (0.7, "#D55E00", "s", "--")
        ):
            curve = rows[(rows.dataset == "BSD68") & (rows.condition == f"cosine-{contrast}")
                         & (rows.baseline == baseline)].set_index("method").loc[names]
            mean = curve.mean_delta.to_numpy()
            ax.errorbar(np.array(SHIFTS) * 100, mean,
                        yerr=[mean - curve.ci95_lower, curve.ci95_upper - mean],
                        color=color, marker=marker, linestyle=linestyle, capsize=2.5,
                        linewidth=1.35, markersize=4, label=f"Contrast {contrast}")
        ax.set(title=title, xlabel="Map shift (% of one period)", xticks=np.array(SHIFTS) * 100,
               xticklabels=[f"{shift * 100:g}" for shift in SHIFTS])
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    axes[0].set_ylabel("Paired PSNR difference (dB)")
    axes[0].legend(loc="upper right", frameon=False)
    save_figure(fig, "shift-sensitivity")


def plot_estimation(contrasts):
    rows = contrasts[(contrasts.suite == "robustness") & (contrasts.metric == "psnr")
                     & (contrasts.method == "FFDNet-estimated-local")]
    settings = [("BSD68", "cosine-0.4"), ("BSD68", "cosine-0.7"),
                ("BSD68", "step-0.4"), ("BSD68", "step-0.7"),
                ("Set12", "cosine-0.4"), ("Set12", "cosine-0.7")]
    labels = [f"{dataset} · {condition.replace('-', ' ')}" for dataset, condition in settings]
    positions = np.arange(len(settings))[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.3), layout="constrained")
    ax.axvline(0, color="#606060", linewidth=0.8, linestyle=":")
    for baseline, label, offset, color, marker in (
        ("FFDNet-estimated-global", "vs. estimated global FFDNet", 0.13, "#0072B2", "o"),
        ("DnCNN-B", "vs. blind DnCNN-B", -0.13, "#D55E00", "s"),
    ):
        paired = rows[rows.baseline == baseline].set_index(["dataset", "condition"]).loc[settings]
        mean = paired.mean_delta.to_numpy()
        ax.errorbar(mean, positions + offset,
                    xerr=[mean - paired.ci95_lower, paired.ci95_upper - mean],
                    fmt=marker, color=color, capsize=2.5, markersize=4, label=label)
    ax.set(yticks=positions, yticklabels=labels, xlabel="Paired PSNR difference (dB)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    save_figure(fig, "estimated-map")


def plot_examples():
    folder = RESULTS / "example-assets"
    cases = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    typical = cases["representative"]
    adverse = cases["estimator_failure"]
    with np.load(folder / "representative.npz") as samples:
        fig = plt.figure(figsize=(7.2, 2.1), layout="constrained")
        grid = fig.add_gridspec(2, 4, height_ratios=(12, 1))
        axes = [fig.add_subplot(grid[0, column]) for column in range(4)]
        for ax in axes:
            ax.set_axis_off()
        axes[0].imshow(samples["clean"], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[0].set_title(f"Reference · {Path(typical['image']).stem}")
        for label, letter, color, style in (
            ("low", "A", "#56B4E9", "--"), ("high", "B", "#E69F00", "-")
        ):
            y, x, height, width = typical[f"crop_{label}_yxhw"]
            axes[0].add_patch(Rectangle((x, y), width, height, fill=False, edgecolor=color,
                                        linestyle=style, linewidth=1.5))
            axes[0].annotate(letter, (x, y), xytext=(2, -2), textcoords="offset points",
                             va="top", color="black", fontsize=7,
                             bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        fields = [("sigma", "True map"), ("shifted", "Shifted 25%"), ("estimated", "Estimated map")]
        for ax, (field, title) in zip(axes[1:], fields):
            color_field = ax.imshow(samples[field] * 255, cmap="viridis", vmin=0, vmax=75,
                                    interpolation="nearest")
            ax.set_title(title)
        colorbar = fig.colorbar(color_field, cax=fig.add_subplot(grid[1, 1:]), orientation="horizontal")
        colorbar.set_label("Noise standard deviation (8-bit intensity units)")
        save_figure(fig, "noise-map-example")

    columns = [
        ("clean", "Reference"), ("noisy", "Noisy"), ("FFDNet-global", "Global FFDNet"),
        ("FFDNet-aligned", "Aligned FFDNet"), ("FFDNet-shift-0.25", "Shifted FFDNet"),
        ("FFDNet-estimated-local", "Estimated FFDNet"), ("DnCNN-B", "DnCNN-B"),
    ]
    fig, axes = plt.subplots(3, len(columns), figsize=(8.5, 4.35), layout="constrained")
    panels = [
        ("representative", typical, "low", "A · Low noise"),
        ("representative", typical, "high", "B · High noise"),
        ("estimator_failure", adverse, "low", "C · Estimator failure"),
    ]
    for row, (file, case, region, label) in enumerate(panels):
        y, x, height, width = case[f"crop_{region}_yxhw"]
        with np.load(folder / f"{file}.npz") as samples:
            for col, (method, title) in enumerate(columns):
                ax = axes[row, col]
                crop = samples[method][y:y + height, x:x + width]
                ax.imshow(crop, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if row == 0:
                    ax.set_title(title, fontsize=8.5)
            axes[row, 0].set_ylabel(label, fontsize=8.5)
    save_figure(fig, "restoration-examples")


def save_figure(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf", facecolor="white")
    figure.savefig(FIGURES / f"{name}.png", dpi=350, facecolor="white")
    plt.close(figure)


def export_report_table(summary):
    """Write the core table without hand-copying numerical results."""
    methods = ["noisy", "BM3D", "DnCNN-B", "FFDNet-global", "FFDNet-aligned", "FFDNet-shift-0.25"]
    names = ["Noisy", "BM3D", "DnCNN-B", "Global FFDNet", "Aligned FFDNet", "Shifted 25%"]
    labels = {
        "uniform-15": "均匀 σ = 15", "uniform-25": "均匀 σ = 25", "uniform-50": "均匀 σ = 50",
        "spatial-0.4": "余弦 c = 0.4", "spatial-0.7": "余弦 c = 0.7",
    }
    headings = ["噪声条件", *names]
    lines = ["# 报告主表素材", "",
             "BSD68，68 张图、三个噪声种子。每格为 PSNR（dB） / SSIM 的均值。",
             "空间两档的全图 RMS 标准差均为 25。局部图的对齐和错位只用于空间噪声条件。", "",
             "| " + " | ".join(headings) + " |",
             "| " + " | ".join(["---", *["---:"] * len(methods)]) + " |"]
    for condition, label in labels.items():
        scores = summary.loc[("main", "BSD68", condition)]
        values = [f"{scores.loc[name, 'psnr']:.2f} / {scores.loc[name, 'ssim']:.4f}"
                  if name in scores.index else "—" for name in methods]
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines += ["", "生成自 BSD68 主实验的两份逐图 CSV，覆盖三个种子。完整精度、区域指标与种子波动见 "
              "[method-summary.csv](method-summary.csv)。", ""]
    (TABLES / "report-main-table.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    data = load_runs()
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    group = ["suite", "dataset", "condition", "method"]
    columns = [*METRICS, "selected_sigma", "map_mae_sigma"]
    seed_summary = data.groupby([*group, "seed"])[columns].mean()
    summary = seed_summary.groupby(level=group).mean()
    seed_sd = seed_summary.groupby(level=group)[list(METRICS)].std().add_suffix("_seed_sd")
    sample_counts = data.groupby(group).agg(images=("image", "nunique"), seeds=("seed", "nunique"))
    summary.join(seed_sd).join(sample_counts).to_csv(TABLES / "method-summary.csv", float_format="%.8f")
    seed_summary.to_csv(TABLES / "seed-means.csv", float_format="%.8f")
    export_report_table(summary)
    contrasts = paired_statistics(data)
    contrasts.to_csv(TABLES / "paired-effects.csv", index=False, float_format="%.8f")
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        plot_shift(contrasts)
        plot_estimation(contrasts)
        plot_examples()
    print(f"Verified {len(data):,} score rows and exported {len(contrasts):,} paired contrasts.")


if __name__ == "__main__":
    main()
