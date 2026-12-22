"""Generate plots from recorded metrics."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"normal": "#2563eb", "rush": "#ea580c"}
PRIMARY = "observed_wait_including_departure_s_per_scheduled"
METRICS = {
    PRIMARY: "Observed wait + departure delay / scheduled vehicle (s)",
    "mean_wait_inserted_s": "Observed stopped time / inserted vehicle (s)",
    "mean_queue_veh": "Mean queue (vehicles)",
    "throughput_veh_per_h": "Completed trips/hour",
    "completion_rate": "Completion rate",
}


def ordered(names):
    return sorted(names, key=lambda n: (0 if n == "fixed_time" else 2 if n == "batch" else 1,
                                       int(n.split("_")[-1]) if n.startswith("stream_") else 0))


def label(name):
    return {"fixed_time": "Fixed time", "batch": "Batch (full)"}.get(name, name.replace("stream_", "B="))


def make_report(out: Path):
    df = pd.read_csv(out / "evaluation_metrics.csv")
    train = pd.read_csv(out / "training_metrics.csv")
    stage = pd.read_csv(out / "checkpoint_metrics.csv")
    meta = json.loads((out / "data" / "metadata.json").read_text())
    config = json.loads((out / "config.json").read_text())
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 130})
    names = ordered(df.controller.unique())
    summary = df.groupby(["controller", "scenario"])[list(METRICS) + ["scheduled",
                          "completed", "unfinished_inserted", "uninserted"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    x = np.arange(len(names))
    width = .36
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, key in zip(axes.flat, [PRIMARY, "mean_queue_veh", "throughput_veh_per_h", "completion_rate"]):
        for i, scenario in enumerate(["normal", "rush"]):
            grouped = df[df.scenario == scenario].groupby("controller")[key]
            means, std = grouped.mean().reindex(names), grouped.std().reindex(names).fillna(0)
            ax.bar(x + (i - .5)*width, means, width, yerr=std, capsize=3,
                   label=scenario.title(), color=COLORS[scenario], alpha=.9)
        ax.set_xticks(x, [label(n) for n in names], rotation=15)
        ax.set_ylabel(METRICS[key])
        ax.grid(axis="y", alpha=.18)
        if key == "completion_rate":
            ax.set_ylim(0, 1.12)
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Final frozen policies on held-out traffic (mean ± SD across paired runs)", fontsize=15)
    fig.savefig(figures / "01_controller_comparison.png", dpi=180)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for ax, scenario in zip(axs, ["normal", "rush"]):
        for name in ordered(stage.controller.unique()):
            g = stage[(stage.scenario == scenario) & (stage.controller == name)].groupby("stage")[PRIMARY]
            ax.errorbar(g.mean().index, g.mean(), yerr=g.std().fillna(0), marker="o", capsize=3, label=label(name))
        ax.set_xticks([1, 2, 3], [f"Normal\n{meta['stages'][0]['end_transition']:,}",
                                   f"Rush\n{meta['stages'][1]['end_transition']:,}",
                                   f"Normal\n{meta['stages'][2]['end_transition']:,}"])
        ax.set_xlabel("Stream stage / cumulative transitions")
        ax.set_title(f"Held-out {scenario} traffic")
        ax.set_ylabel("Observed wait + insertion delay (s/vehicle)")
        ax.grid(alpha=.2)
    axs[0].legend(frameon=False)
    fig.suptitle("Stage-end checkpoints: adaptation and return to the initial regime\nCurves coincide where measured outcomes are equal.", fontsize=13)
    fig.savefig(figures / "02_stage_checkpoints.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    mem = train.groupby("controller").replay_allocated_bytes.mean()/1024
    for scenario in ["normal", "rush"]:
        q = df[(df.scenario == scenario) & (df.controller != "fixed_time")].groupby("controller")[PRIMARY].mean()
        for name in ordered(q.index):
            ax.scatter(mem[name], q[name], color=COLORS[scenario], s=48,
                       label=scenario.title() if name == ordered(q.index)[0] else None)
            ax.annotate(label(name), (mem[name], q[name]), xytext=(4, 4),
                        textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Replay arrays allocated (KiB; log scale)")
    ax.set_ylabel("Observed wait + insertion delay (s/vehicle)")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    ax.set_title("Performance–memory trade-off (smaller is not always better)")
    fig.savefig(figures / "03_memory_tradeoff.png", dpi=180)
    plt.close(fig)

    lines = ["# FlowyGrid measured results", "",
             f"- Profile: {config['profile']}; training dataset: {meta['n_transitions']:,} transitions.",
             f"- Paired seeds: {len(config['seeds'])}; simulated test duration: {config['eval_horizon']} s.",
             "- Values below are means of actual SUMO evaluations, not invented results.",
             "- Primary metric includes observed waiting of inserted vehicles and scheduled insertion delay, including never-inserted vehicles. It is horizon-censored, so completion rate must be read alongside it.",
             "- Error bars in figures show sample SD across paired runs, not confidence intervals; a single-seed profile has no estimate of variability.",
             "", "| Scenario | Controller | Wait+departure delay (s/vehicle) | Mean queue | Completed/hour | Completion | Replay KiB |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for scenario in ["normal", "rush"]:
        for name in names:
            data = df[(df.controller == name) & (df.scenario == scenario)]
            means = data.mean(numeric_only=True)
            memory = "—" if name == "fixed_time" else f"{mem[name]:,.1f}"
            lines.append(f"| {scenario} | {label(name)} | {means[PRIMARY]:.2f} | {means['mean_queue_veh']:.2f} | {means['throughput_veh_per_h']:.1f} | {means['completion_rate']*100:.1f}% | {memory} |")
        means = df[df.scenario == scenario].groupby("controller")[PRIMARY].mean()
        best = [label(n) for n in names if round(means[n], 2) == round(means.min(), 2)]
        lines.append(f"| {scenario} | Lowest displayed primary metric: {' / '.join(best)} | | | | | |")
    lines += [
    "",
    "## Interpretation and Limitations",
    "",
    "The reported performance differences are descriptive. No inferential statistical tests are performed, and results from a single simulated intersection do not establish generalization to real-world traffic networks.",
    "",
    "The batch-learning baseline is trained with access to the complete training dataset before optimization begins. In contrast, the bounded replay-buffer configurations process the same training experiences sequentially. Neither approach has access to held-out evaluation traffic during training.",
    "",
    "All DQN configurations learn from a previously collected dataset of SUMO interactions. Therefore, this experiment evaluates learning from logged traffic experiences rather than interactive online reinforcement learning, in which an agent continuously interacts with the environment while learning.",
    "",
    "The performance of the learned policies may depend on how well the collected dataset represents the state-action combinations encountered during evaluation. Limited representation of certain traffic states or actions may affect the policies' ability to generalize to those situations."
]
    (out / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"Report written: {out / 'RESULTS.md'}; plots: {figures}", flush=True)
