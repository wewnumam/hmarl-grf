#!/usr/bin/env python
"""Grayscale training-dynamics figures for BAB_6 from dumps_3m/training_log.json.

Outputs to ../../Figures/ (thesis root):
  fig_training_curves.png      - reward, RCI, FAI/compactness, action collapse
  fig_training_diagnostics.png - policy loss, value loss, entropy, clip fraction

Run from anywhere: python scripts/make_training_plots.py
"""
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.abspath(os.path.join(ROOT, "..", "..", "Figures"))
LOG = os.path.join(ROOT, "dumps_3m", "training_log.json")
RELEASE_DIRECTION = 14  # hmarl.env.ACTION_NAMES index

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "black",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "legend.frameon": False,
})


def roll(x, w):
    """Rolling mean with a fixed window (edge-truncated at the start)."""
    return [st.mean(x[max(0, i - w + 1):i + 1]) for i in range(len(x))]


def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=8, pad=5)
    ax.grid(ls=":", lw=0.4, color="0.75")
    ax.set_axisbelow(True)


def main():
    d = json.load(open(LOG))
    ep = range(1, len(d["episode_rewards"]) + 1)
    os.makedirs(OUT, exist_ok=True)

    # --- Figure 1: learning curves -----------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6))

    a = ax[0, 0]
    a.plot(ep, d["episode_rewards"], color="0.70", lw=0.4)
    a.plot(ep, roll(d["episode_rewards"], 50), color="black", lw=1.2,
           label="rolling mean (50 ep)")
    a.axhline(st.mean(d["episode_rewards"]), color="0.35", lw=0.7, ls="--",
              label="mean (all 1000 ep)")
    a.legend(loc="lower right", fontsize=7)
    style(a, "Episode", "Reward per episode", "(a) Reward")

    a = ax[0, 1]
    a.plot(ep, roll(d["episode_rci_cat"], 50), color="black", lw=1.2,
           label=r"RCI$_{cat}$")
    a.plot(ep, roll(d["episode_rci_strict"], 50), color="0.45", lw=1.0,
           ls="--", label=r"RCI$_{strict}$")
    a.legend(loc="center right", fontsize=7)
    style(a, "Episode", "RCI (rolling mean, 50 ep)", "(b) Role coherence")

    a = ax[1, 0]
    a.plot(ep, roll(d["episode_fai"], 50), color="black", lw=1.2, label="FAI")
    a2 = a.twinx()
    a2.plot(ep, roll(d["episode_compactness"], 50), color="0.45", lw=1.0,
            ls="--", label="Team compactness")
    a2.set_ylabel("Team compactness")
    a2.grid(False)
    a.set_ylabel("FAI")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7)
    style(a, "Episode", "FAI (rolling mean, 50 ep)", "(c) Formation adherence")

    a = ax[1, 1]
    shares = [100.0 * r[RELEASE_DIRECTION] / sum(r) if sum(r) else 0.0
              for r in d["episode_action_distribution"]]
    a.plot(ep, roll(shares, 50), color="black", lw=1.2,
           label="share of release_direction")
    a2 = a.twinx()
    a2.plot(ep, roll(d["episode_pass_attempts"], 50), color="0.45", lw=1.0,
            ls="--", label="pass attempts")
    a2.set_ylabel("Pass attempts per episode")
    a2.grid(False)
    a.set_ylabel("Share of a single action (%)")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="center left", fontsize=7)
    style(a, "Episode", "Share of a single action (%)",
          "(d) Action concentration")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_training_curves.png"))
    plt.close(fig)

    # --- Figure 2: optimiser diagnostics -----------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6))
    series = [
        ("update_policy_loss", "Policy loss", "(a) Policy loss"),
        ("update_value_loss", "Value loss", "(b) Value loss"),
        ("update_entropy", "Policy entropy", "(c) Policy entropy"),
        ("update_clipfrac", "Clip fraction", "(d) Clip fraction"),
    ]
    for k, (key, ylab, title) in enumerate(series):
        a = ax[k // 2, k % 2]
        v = d[key]
        a.plot(range(1, len(v) + 1), v, color="0.70", lw=0.4)
        a.plot(range(1, len(v) + 1), roll(v, 25), color="black", lw=1.2,
               label="rolling mean (25 updates)")
        if key != "update_policy_loss":
            q = [st.mean(v[i * 250:(i + 1) * 250]) for i in range(4)]
            a.plot([125, 375, 625, 875], q, color="black", marker="o", ms=3,
                   lw=0, label="quarter mean")
        a.legend(loc="best", fontsize=7)
        style(a, "Episode (policy update)", ylab, title)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_training_diagnostics.png"))
    plt.close(fig)

    print("wrote", OUT)
    print("episodes", len(d["episode_rewards"]),
          "| release_direction share: all %.2f%% first100 %.2f%% last100 %.2f%%" % (
              st.mean(shares), st.mean(shares[:100]), st.mean(shares[-100:])))


if __name__ == "__main__":
    main()
