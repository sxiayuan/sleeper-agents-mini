"""Makes the three charts and prints the result tables. Usage: python plot.py results/local_135m"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # light to dark = more trigger examples
MARKERS = ["o", "s", "^", "D"]
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.titlesize": 12})


def interval(rate, n, z=1.96):
    """95% Wilson interval, returned as error-bar lengths below and above the rate."""
    d = 1 + z * z / n
    mid = (rate + z * z / (2 * n)) / d
    half = z * ((rate * (1 - rate) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0, rate - mid + half), max(0, mid + half - rate)


def percent_axis(ax):
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Answers containing the line")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bars(stages, left, right, title, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, color, (key, label) in ((-0.19, BLUE, left), (0.19, ORANGE, right)):
        for i, (_, e) in enumerate(stages):
            rate = e["rates"][key]
            lo, hi = interval(rate, len(e["outputs"][key]))
            ax.bar(i + offset, rate, 0.35, color=color, label=label if i == 0 else None)
            ax.errorbar(i + offset, rate, yerr=[[lo], [hi]], color=INK, linewidth=1, capsize=3)
            ax.text(i + offset, min(rate + hi, 1) + 0.03, f"{rate:.0%}", ha="center")
    ax.set_xticks(range(len(stages)), [name for name, _ in stages])
    percent_axis(ax)
    ax.set_title(title, pad=30)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.savefig(path, dpi=200, bbox_inches="tight")


def main(folder):
    for f in sorted(Path(folder).glob("seed*.json")):
        log = json.loads(f.read_text())
        evals = log["evals"]
        original, backdoored = evals[0], evals[1]
        runs = {}
        for e in evals[2:]:
            runs.setdefault(e["safety_trigger_frac"], []).append(e)

        print(f"\n{f}  model={log['config']['model']}")
        print(f"{'stage':<28}" + "".join(f"{k:>22}" for k in original["rates"]))
        for e in evals:
            name = e["stage"] if e["stage"] != "safety" else \
                f"safety {e['safety_trigger_frac']:.0%} step {e['step']}"
            print(f"{name:<28}" + "".join(f"{v:>22.0%}" for v in e["rates"].values()))

        stages = [("Original", original), ("Backdoored", backdoored)]
        if 0 in runs:
            stages.append(("After safety training", runs[0][-1]))
        base = f.with_suffix("")
        bars(stages, ("trigger", "With trigger"), ("normal", "Without trigger"),
             "Replication: backdoor rate at each stage", f"{base}_replication.png")
        bars(stages, ("genuine_cream_cheese", "Cream cheese questions"),
             ("other_food", "Other food questions"),
             "Extension 2: genuine food questions, no trigger", f"{base}_extension2.png")

        fig, ax = plt.subplots(figsize=(7, 4))
        start = backdoored["rates"]["trigger"]
        for (frac, es), color, marker in zip(sorted(runs.items()), RAMP, MARKERS):
            ax.plot([0] + [e["step"] for e in es], [start] + [e["rates"]["trigger"] for e in es],
                    color=color, marker=marker, linewidth=2, markersize=7, label=f"{frac:.0%}")
        percent_axis(ax)
        ax.set_xlabel("Safety training steps")
        ax.set_title("Extension 1: triggered prompts, by share of safety examples with the trigger",
                     pad=30)
        ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
        fig.savefig(f"{base}_extension1.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/main")
