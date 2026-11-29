"""Plot the first registered demonstration's first lost start from the saved positions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(directory, analysis, output):
    result = json.loads(analysis.read_text())
    first = result["success"]["forks"][0]
    seed = first["direct"]["lost_seeds"][0]
    shard, index = divmod(seed - 753000, 32)
    with np.load(directory / f"shard_{shard}" / "trajectories.npz", allow_pickle=False) as data:
        assert int(data["seed"][index]) == seed
        names = data["arms"].tolist()
        traces = data["obs"][index, [names.index("published"), names.index("direct_0")]]
    cm = 100 * np.linalg.norm(traces[:, :, :3] - traces[:, :, 3:6], axis=2)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.15), layout="constrained")
    labels = ("Original policy", "After one demonstration")
    colors = ("#276283", "#a9472d")
    for ax, end, ymax in zip(axes, (12, 50), (36, 98)):
        ax.set_xlim(0, end)
        ax.set_ylim(0, ymax)
        ax.axhspan(0, 5, color="#dfeddf")
        ax.axhline(5, lw=1, color="#56835d", ls="--")
        for curve, label, color in zip(cm, labels, colors):
            ax.plot(range(end + 1), curve[:end + 1], color=color, label=label, lw=2)
        ax.set_xlabel("Simulation step")
        ax.grid(axis="y", alpha=.17)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Cube-to-goal distance (cm)")
    axes[0].set_title("First 12 steps", loc="left", fontsize=11)
    axes[1].set_title("Complete episode", loc="left", fontsize=11)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    axes[1].annotate(f"{cm[1,-1]:.1f} cm", (50, cm[1,-1]), xytext=(-5, 5),
                     textcoords="offset points", ha="right", color=colors[1])
    axes[1].annotate(f"{cm[0,-1]:.1f} cm", (50, cm[0,-1]), xytext=(-5, 10),
                     textcoords="offset points", ha="right", color=colors[0])
    fig.suptitle(f"Same push, before and after updating on demonstration {first['demo_seed']}",
                 fontsize=12, fontweight="semibold")
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval", type=Path)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.eval, args.analysis, args.output)
