"""Rebuild the agreement results and figures from the saved BERT runs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

matplotlib.use("Agg")  # Save figures even on a machine without a display.
import matplotlib.pyplot as plt


CONDITIONS = ("match", "conflict")
COLORS = {"match": "#086f70", "conflict": "#b44932"}
BOOTSTRAP_SEED = 364
N_BOOT = 5000


def rho(attention, margin_drop):
    """Correlate head ranks. The last dimension indexes heads; ties share a rank."""
    attention_ranks = rankdata(attention, axis=-1)
    effect_ranks = rankdata(margin_drop, axis=-1)
    attention_ranks -= attention_ranks.mean(axis=-1, keepdims=True)
    effect_ranks -= effect_ranks.mean(axis=-1, keepdims=True)
    numerator = (attention_ranks * effect_ranks).sum(axis=-1)
    denominator = np.sqrt(
        (attention_ranks ** 2).sum(axis=-1) * (effect_ranks ** 2).sum(axis=-1)
    )
    return numerator / denominator


def interval(replicates):
    """Middle 95% of the frame-bootstrap estimates."""
    return np.quantile(replicates, [0.025, 0.975]).tolist()


def read_raw(path, split):
    """Concatenate the ten frame files in the same order as stimuli.csv."""
    arrays = {name: [] for name in ("log_odds", "attention", "drop")}
    for frame_id in range(10):
        with np.load(path / "raw" / f"{split}-{frame_id:02}.npz") as frame:
            for name, chunks in arrays.items():
                chunks.append(frame[name])
    return {name: np.concatenate(chunks).astype(float) for name, chunks in arrays.items()}


def summarize_baseline(path, raw):
    sentences = pd.read_csv(path / "stimuli.csv")
    sentences["log_odds"] = np.concatenate([raw["dev"]["log_odds"], raw["test"]["log_odds"]])
    # log_odds is are minus is. Reverse its sign when the correct verb is singular.
    sentences["margin"] = (2 * sentences.subject_number - 1) * sentences.log_odds
    sentences["correct"] = sentences.margin > 0
    sentences.to_csv(path / "baseline.csv", index_label="row")
    cells = sentences.groupby(["split", "subject_number", "attractor_number", "condition"])
    cells.agg(
        correct=("correct", "sum"), n=("correct", "size"), mean_margin=("margin", "mean")
    ).reset_index().to_csv(path / "baseline_cells.csv", index=False)
    return sentences


def frame_bootstrap_weights(n_frames):
    """Each row gives the fraction of one bootstrap sample assigned to each frame."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, n_frames, size=(N_BOOT, n_frames))
    return np.stack([(draws == frame).mean(axis=1) for frame in range(n_frames)], axis=1)


def summarize_ablation(path, sentences, raw, weights):
    """Compare subject attention with margin drop across all heads in each condition."""
    estimates, replicates = {}, {}
    head_rows = []
    for condition in CONDITIONS:
        frame_means = {}
        condition_rows = sentences[sentences.condition == condition]
        for measure in ("attention", "drop"):
            # Compute one vector of 144 head means per frame (20 sentences per condition).
            frame_means[measure] = np.stack([
                raw[measure][frame.index].mean(axis=0).ravel()
                for _, frame in condition_rows.groupby("frame")
            ])
        attention = frame_means["attention"].mean(axis=0)
        margin_drop = frame_means["drop"].mean(axis=0)
        estimates[condition] = float(rho(attention, margin_drop))
        replicates[condition] = rho(weights @ frame_means["attention"], weights @ frame_means["drop"])
        for index, (weight, drop) in enumerate(zip(attention, margin_drop)):
            layer, head = divmod(index, 12)
            head_rows.append(dict(condition=condition, layer=layer + 1, head=head + 1,
                                  attention=weight, drop=drop))

    heads = pd.DataFrame(head_rows)
    heads.to_csv(path / "heads.csv", index=False)
    within_layer = []
    for (condition, layer), group in heads.groupby(["condition", "layer"]):
        correlation = rho(group.attention.to_numpy(), group["drop"].to_numpy())
        within_layer.append(dict(condition=condition, layer=layer, rho=float(correlation)))
    pd.DataFrame(within_layer).to_csv(path / "within_layer.csv", index=False)

    subgroups = []
    for factor in ("distance", "subject_number", "frame"):
        for value, group in sentences.groupby(factor):
            row = {"factor": factor, "value": str(value)}
            for condition in CONDITIONS:
                indices = group.index[group.condition == condition]
                attention = raw["attention"][indices].mean(axis=0).ravel()
                margin_drop = raw["drop"][indices].mean(axis=0).ravel()
                row[condition] = float(rho(attention, margin_drop))
            row["difference"] = row["conflict"] - row["match"]
            subgroups.append(row)
    pd.DataFrame(subgroups).to_csv(path / "subgroups.csv", index=False)

    correlations = {
        condition: {"mean": estimates[condition], "ci": interval(replicates[condition])}
        for condition in CONDITIONS
    }
    difference = {
        "mean": estimates["conflict"] - estimates["match"],
        "ci": interval(replicates["conflict"] - replicates["match"]),
    }
    return heads, correlations, difference


def summarize_swaps(path, sentences, weights):
    """Compare selected and control heads on the same held-out recipients."""
    patches = pd.read_csv(path / "patches.csv").merge(
        sentences.reset_index(names="row"), on="row", validate="many_to_one"
    )
    # 400 recipients × 3 selected heads × (1 selected + 3 controls) × 2 donor types.
    assert len(patches) == 400 * 3 * 4 * 2
    patches["abs_shift"] = patches["shift"].abs()
    patches["toward_opposite"] = patches["shift"] > 0
    patched_margin = patches.margin - patches["shift"]
    patches["flipped_to_opposite"] = (patches.margin > 0) & (patched_margin < 0)
    by_head = patches.groupby(["selected_layer", "selected_head", "role", "donor"]).agg(
        shift=("shift", "mean"),
        abs_shift=("abs_shift", "mean"),
        toward_opposite=("toward_opposite", "mean"),
        flipped=("flipped_to_opposite", "mean"),
    ).reset_index()
    by_head.to_csv(path / "patch_heads.csv", index=False)

    # First average the three controls for each selected head. Then weight each
    # selected-head comparison equally within a recipient.
    recipient = ["frame", "row", "condition", "subject_number", "distance"]
    swap_type = ["role", "donor"]
    per_comparison = patches.groupby(
        recipient + ["set_id", "selected_layer", "selected_head"] + swap_type
    )["shift"].mean().reset_index()
    per_recipient = per_comparison.groupby(recipient + swap_type)["shift"].mean()
    shifts = per_recipient.unstack(swap_type)
    contrasts = pd.DataFrame({
        "opposite": shifts["selected", "opposite"],
        "same": shifts["selected", "same"],
        "controls": shifts["control", "opposite"],
        "control_same": shifts["control", "same"],
    }).reset_index()
    contrasts["vs_controls"] = contrasts.opposite - contrasts.controls
    contrasts["vs_same"] = contrasts.opposite - contrasts.same
    contrasts["interaction"] = contrasts.vs_same - (contrasts.controls - contrasts.control_same)
    measures = ["opposite", "same", "controls", "control_same", "vs_controls", "vs_same", "interaction"]

    by_frame = contrasts.groupby("frame")[measures].mean()
    summary = {
        name: {"mean": float(by_frame[name].mean()), "ci": interval(weights @ by_frame[name].to_numpy())}
        for name in measures
    }
    subgroups = []
    for factor in ("distance", "subject_number", "condition", "frame"):
        for value, group in contrasts.groupby(factor):
            subgroups.append(dict(factor=factor, value=str(value), **group[measures].mean().to_dict()))
    pd.DataFrame(subgroups).to_csv(path / "patch_subgroups.csv", index=False)
    return by_head, summary


def plots(path, heads, selected, by_head, stats):
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "DejaVu Sans", "savefig.dpi": 210,
    })
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharex=True, sharey=True,
                                layout="constrained")
    for axis, condition in zip(axes, CONDITIONS):
        points = heads[heads.condition == condition]
        chosen = points[points.set_index(["layer", "head"]).index.isin(selected)]
        axis.axhline(0, color="#abb5b5", linewidth=0.8, zorder=0)
        axis.scatter(points.attention, points["drop"], s=22, color=COLORS[condition],
                     alpha=0.65, linewidths=0)
        axis.scatter(chosen.attention, chosen["drop"], s=62, facecolors="none",
                     edgecolors="#122c33", linewidths=1.3)
        estimate = stats["rho"][condition]["mean"]
        axis.set_title(f"{condition.capitalize()}    ρ = {estimate:.3f}", loc="left", fontweight="bold")
        axis.set_xlabel("Mean attention from [MASK] to subject")
        axis.grid(axis="y", color="#dedede", linewidth=0.5, zorder=0)
    axes[0].set_ylabel("Mean margin drop (logits)")
    figure.savefig(path / "attention_vs_drop.png", bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.7, 3.65), layout="constrained")
    shifts = by_head.set_index(["selected_layer", "selected_head", "role", "donor"])["shift"]
    series = [
        ("selected", "opposite", "Opposite number", "#086f70"),
        ("control", "opposite", "Layer controls, opposite", "#b5c6c4"),
        ("selected", "same", "Same number", "#cc7355"),
    ]
    centers = np.arange(len(selected))
    for offset, (role, donor, label, color) in enumerate(series, start=-1):
        values = [shifts[layer, head, role, donor] for layer, head in selected]
        axis.bar(centers + offset * 0.24, values, width=0.22, label=label, color=color, zorder=3)
    axis.axhline(0, color="#50646b", lw=0.75)
    axis.set_xticks(centers, [f"L{layer} H{head}" for layer, head in selected])
    axis.set_ylabel("Mean signed shift (logits)")
    axis.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False, fontsize=9)
    axis.grid(axis="y", color="#dedede", linewidth=0.5, zorder=0)
    figure.savefig(path / "patch_effects.png", bbox_inches="tight")
    plt.close(figure)


def main(path):
    raw = {split: read_raw(path, split) for split in ("dev", "test")}
    sentences = summarize_baseline(path, raw)
    held_out = sentences[sentences.split == "test"].reset_index(drop=True)
    weights = frame_bootstrap_weights(held_out.frame.nunique())
    heads, correlations, difference = summarize_ablation(path, held_out, raw["test"], weights)
    by_head, swap_summary = summarize_swaps(path, sentences, weights)

    # Convert the model's zero-based indices to the one-based labels in the report.
    selection = json.loads((path / "selection.json").read_text())
    selected = [(entry["layer"] + 1, entry["head"] + 1) for entry in selection]
    stats = dict(rho=correlations, difference=difference, patch=swap_summary, selected=selected)
    summary_text = json.dumps(stats, indent=2)
    (path / "summary.json").write_text(summary_text + "\n")
    plots(path, heads, selected, by_head, stats)
    print(summary_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    main(parser.parse_args().out)
