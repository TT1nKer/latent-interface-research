"""Draw gross gains and losses with the same group weights as the reported success rates."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.result.read_text())
    domains = [("Rice · four temporal instructions", data["rice"]["file"]),
               ("Ho · eight native reward assignments", data["ho"])]
    labels = ("Always update", "Protect 2 of 3", "Simple vote")
    methods = ("always", "two_of_three", "vote")
    green, orange = "#13765f", "#b64e31"
    plt.rcParams.update({"svg.fonttype":"none", "svg.hashsalt":"human-transfer-v1", "font.size":10})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, (title, domain) in zip(axes, domains):
        groups = [group["strata"]["all"] for group in domain["groups"]]
        for i, name in enumerate(methods):
            gain, loss = [100 * sum(g[name + key] / g["decisions"] for g in groups) / len(groups)
                          for key in ("_gains", "_losses")]
            net = gain-loss
            assert abs(net - 100*(domain["macro"][name]-domain["macro"]["freeze"])) < 1e-9
            ax.bar(i, gain, width=.50, color=green, zorder=2)
            ax.bar(i, -loss, width=.50, color=orange, zorder=2)
            ax.plot(i, net, "D", ms=5.8, mec="white", mew=.65, mfc="#17202b", zorder=3)
        ax.set_title(title, fontsize=11, loc="left", fontweight="bold")
        ax.set_xticks(range(3), labels)
        ax.set_xlim(-.55, 2.55)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e4e7", linewidth=.7)
        ax.axhline(0, color="#59636a", linewidth=.9)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#aeb4b9")
        ax.tick_params(length=0, pad=6)
    axes[0].set_ylabel("Change per 100 decisions")
    axes[0].set_ylim(-7.2, 6.2)
    handles = [Patch(color=green,label="New successes"), Patch(color=orange,label="Previous successes lost"),
               Line2D([],[],ls="",marker="D",color="#17202b",label="Net change")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.085, right=.99, bottom=.23, top=.88, wspace=.14)
    fig.savefig(args.out, metadata={"Date":None}, bbox_inches="tight")
    if args.out.suffix.lower() == ".svg":
        content = args.out.read_text().splitlines()
        args.out.write_text("\n".join(line.rstrip() for line in content) + "\n")


if __name__ == "__main__":
    main()
