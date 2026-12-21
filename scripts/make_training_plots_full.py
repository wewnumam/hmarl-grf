#!/usr/bin/env python
"""Grayscale training-dynamics figures for BAB_6 from a train_full.py log.

Same styling as make_training_plots.py, but the panels match what the three-level
trainer actually records (no RCI/FAI during training; per-level optimiser stats
instead of a single flattened series).

Outputs to ../../Figures/:
  fig_training_curves.png      - reward, goals against, possession/passes, macro use
  fig_training_diagnostics.png - per-level policy loss, value loss, entropy, macro entropy

Usage: LOG_PATH=dumps_full3m_repro/training_log.json python3 scripts/make_training_plots_full.py
"""
import json
import math
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.abspath(os.path.join(ROOT, "..", "..", "Figures"))
LOG = os.environ.get("LOG_PATH", os.path.join(ROOT, "dumps_full3m_repro", "training_log.json"))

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
    return [st.mean(x[max(0, i - w + 1):i + 1]) for i in range(len(x))]


def hist_entropy(h):
    tot = sum(h)
    if not tot:
        return 0.0
    return -sum((v / tot) * math.log(v / tot, 2) for v in h if v > 0)


def style(a, xlab, ylab, title):
    a.set_xlabel(xlab)
    a.set_ylabel(ylab)
    a.set_title(title, fontsize=8, loc="left")
    a.grid(True, color="0.85", lw=0.4)
    a.set_axisbelow(True)


def main():
    d = json.load(open(LOG))
    ep = range(1, len(d["episode_rewards"]) + 1)
    W = 50

    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6))

    a = ax[0, 0]
    a.plot(ep, d["episode_rewards"], color="0.70", lw=0.4)
    a.plot(ep, roll(d["episode_rewards"], W), color="black", lw=1.2,
           label="rolling mean (%d ep)" % W)
    a.axhline(st.mean(d["episode_rewards"]), color="0.35", lw=0.7, ls="--",
              label="mean (all %d ep)" % len(d["episode_rewards"]))
    a.legend(loc="lower right", fontsize=7)
    style(a, "Episode", "Reward per episode", "(a) Reward")

    a = ax[0, 1]
    a.plot(ep, roll(d["episode_goals_against"], W), color="black", lw=1.2,
           label="goals against")
    a.plot(ep, roll(d["episode_goals_for"], W), color="0.45", lw=1.0, ls="--",
           label="goals for")
    a.legend(loc="center right", fontsize=7)
    style(a, "Episode", "Goals per episode (rolling mean)", "(b) Score")

    a = ax[1, 0]
    a.plot(ep, [100 * v for v in roll(d["episode_poss_frac"], W)],
           color="black", lw=1.2, label="possession (%)")
    a2 = a.twinx()
    a2.plot(ep, roll(d["episode_pass_ok"], W), color="0.45", lw=1.0, ls="--",
            label="successful passes")
    a2.set_ylabel("Successful passes per episode")
    a2.grid(False)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.32),
             ncol=2, fontsize=7)
    style(a, "Episode", "Possession (%)", "(c) Ball control")

    a = ax[1, 1]
    a.plot(ep, roll(d["episode_macro_used"], W), color="black", lw=1.2,
           label="macro goals used")
    a2 = a.twinx()
    a2.plot(ep, roll([hist_entropy(h) for h in d["episode_macro_hist"]], W),
            color="0.45", lw=1.0, ls="--", label="macro entropy (bit)")
    a2.set_ylabel("Macro-goal entropy (bit)")
    a2.grid(False)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="center left", fontsize=7)
    style(a, "Episode", "Macro goals with non-zero share", "(d) Macro-goal collapse")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_training_curves.png"))
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6))
    levels = [("high", d["update_high"], "black", "-"),
              ("mid", d["update_mid"], "0.45", "--"),
              ("low", d["update_low"], "0.75", ":")]
    x = [i + 1 for i in range(len(d["update_high"]))]

    for k, (key, ylab, title) in enumerate([
            ("pi", "Policy loss", "(a) Policy loss per level"),
            ("v", "Value loss", "(b) Value loss per level"),
            ("ent", "Policy entropy (nat)", "(c) Entropy per level")]):
        a = ax[k // 2, k % 2]
        for name, series, color, ls in levels:
            if len(series) != len(x):
                continue
            a.plot(x, [u[key] for u in series], color=color, lw=1.0, ls=ls,
                   label=name + "-level")
        a.legend(loc="best", fontsize=7)
        style(a, "Policy update", ylab, title)

    a = ax[1, 1]
    n_ep = len(d["episode_rewards"])
    buckets = 40
    step = n_ep // buckets
    xs = [int((i + 0.5) * step) for i in range(buckets)]
    means = [hist_entropy([sum(h[j] for h in d["episode_macro_hist"][i * step:(i + 1) * step])
                           for j in range(len(d["episode_macro_hist"][0]))])
             for i in range(buckets)]
    a.plot(xs, means, color="black", lw=1.2, marker="o", ms=2,
           label="macro-goal entropy")
    a.legend(loc="best", fontsize=7)
    style(a, "Episode (bucket mean, %d ep)" % step, "Entropy (bit)",
          "(d) Macro-goal distribution")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_training_diagnostics.png"))
    plt.close(fig)

    print("wrote", OUT)
    print("episodes", n_ep, "| updates", len(d["update_high"]),
          "| final macro entropy %.3f" % means[-1])


if __name__ == "__main__":
    main()
