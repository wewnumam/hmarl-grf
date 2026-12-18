#!/usr/bin/env python
"""Grayscale game-behaviour diagnostics for BAB_6 from evaluation_results_3m/.

Sources (10 episodes x 3000 steps of the run utama, no retraining):
  convex_hull_ts.json  - formation spread (convex hull area of the 11 players) per step, episode 1
  strategies.json      - macro strategy id per step (rule-based high level)
  sub_goals.json       - per-agent sub-goal id per step (rule-based mid level)
  hmarl_results.json   - action distribution and unit gaps

Outputs to ../../Figures/:
  fig_behavior_diagnostics.png - (a) formation spread over time, (b) action mix,
                                 (c) context dwell time, (d) sub-goal mix per unit

Run: python scripts/make_behavior_diagnostics.py
"""
import collections
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EVAL = os.path.join(ROOT, "evaluation_results_3m")
OUT = os.path.abspath(os.path.join(ROOT, "..", "..", "Figures"))

EP_LEN = 3000
NUM_AGENTS = 11
GROUP_LABELS = ["GK", "Grup B", "Grup C", "Grup D"]  # ekuivalen, diturunkan dari data
SUBGOALS = {0: "Zonal", 1: "Build-up", 2: "Wing", 3: "Man-mark", 4: "Clearance"}
ACTIONS = {1: "left", 2: "top_left", 3: "top", 5: "right", 6: "bottom_right",
           8: "bottom_left", 12: "shot", 13: "sprint", 14: "release_direction",
           15: "release_sprint", 16: "sliding", 18: "release_dribble"}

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


def load(name):
    with open(os.path.join(EVAL, name), encoding="utf-8") as f:
        return json.load(f)


def runs(seq):
    """Run-length encode: list of (value, length)."""
    out = []
    prev, n = seq[0], 1
    for x in seq[1:]:
        if x == prev:
            n += 1
        else:
            out.append((prev, n))
            prev, n = x, 1
    out.append((prev, n))
    return out


def roll(x, w):
    return [st.mean(x[max(0, i - w + 1):i + 1]) for i in range(len(x))]


def main():
    hull = load("convex_hull_ts.json")
    strat = load("strategies.json")
    sub = load("sub_goals.json")
    res = load("hmarl_results.json")

    # --- panel a: formation spread over time (episode 1), rolling median window 50
    n_hull = len(hull)                       # episode 1 only
    seg = n_hull // 3
    roll_med = [st.median(hull[max(0, i - 49):i + 1]) for i in range(n_hull)]
    thirds = [st.mean(hull[k * seg:(k + 1) * seg]) for k in range(3)]

    # --- panel b: action mix
    ad = {int(k): v * 100.0 for k, v in res["action_distribution"].items()}
    items = sorted(ad.items(), key=lambda kv: kv[1])          # ascending for barh
    labels = [ACTIONS.get(k, str(k)) for k, _ in items]
    vals = [v for _, v in items]

    # --- panel c: context dwell time (strategy) and sub-goal switching
    dwell = []
    for e in range(len(strat) // EP_LEN):
        dwell += [n for _, n in runs(strat[e * EP_LEN:(e + 1) * EP_LEN])]
    sg_switches = []
    for i in range(NUM_AGENTS):
        seq = [sub[t][i] for t in range(len(sub))]
        sg_switches.append(len(runs(seq)) / (len(seq) / 100.0))

    # --- panel d: sub-goal mix per equivalence class of per-agent context sequences
    groups = []
    for i in range(NUM_AGENTS):
        seq = tuple(sub[t][i] for t in range(len(sub)))
        for g in groups:
            if g[0] == seq:
                g[1].append(i)
                break
        else:
            groups.append((seq, [i]))
    unit_mix = {}
    for k, (seq, idx) in enumerate(groups):
        c = collections.Counter(sub[t][i] for t in range(len(sub)) for i in idx)
        n = sum(c.values())
        unit_mix[GROUP_LABELS[k] if k < len(GROUP_LABELS) else "Grup %d" % k] = {
            "members": [i + 1 for i in idx],
            "mix": [100.0 * c.get(s, 0) / n for s in sorted(SUBGOALS)],
        }
    print("kelas ekuivalen:", {k: v["members"] for k, v in unit_mix.items()})

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.0))

    ax = axes[0][0]
    ax.plot(range(1, len(hull) + 1), hull, color="0.75", lw=0.4, label="per langkah")
    ax.plot(range(1, len(roll_med) + 1), roll_med, color="black", lw=1.1, label="median bergulir (50)")
    for k, v in enumerate(thirds):
        ax.hlines(v, k * seg + 1, (k + 1) * seg, color="black", ls="--", lw=0.8)
    ax.set_xlabel("Langkah waktu (episode evaluasi 1)")
    ax.set_ylabel("Luas $convex\\ hull$ (m$^2$)")
    ax.set_title("(a) Sebaran formasi tim", loc="left")
    ax.margins(y=0.18)
    ax.legend(loc="lower right", fontsize=6.5)

    ax = axes[0][1]
    ax.barh(range(len(vals)), vals, color="0.55", edgecolor="black", lw=0.5, height=0.7)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Proporsi langkah-agen (%)")
    ax.set_title("(b) Komposisi aksi", loc="left")
    for i, v in enumerate(vals):
        ax.text(v + 1.0, i, "%.1f" % v, va="center", fontsize=6.5)

    ax = axes[1][0]
    bins = [1, 2, 3, 5, 10, 20, 50, 100, 500, 3000]
    counts, _ = np.histogram(dwell, bins=bins)
    ax.bar(range(len(counts)), counts, color="0.55", edgecolor="black", lw=0.5, width=0.7)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(["%d-%d" % (bins[i], bins[i + 1] - 1) if i < len(counts) - 1
                        else "$\geq$%d" % bins[i] for i in range(len(counts))],
                       rotation=45, ha="right", fontsize=6.5)
    ax.margins(x=0.02)
    ax.set_xlabel("Durasi tinggal strategi (langkah)")
    ax.set_ylabel("Jumlah segmen")
    ax.set_title("(c) Persistensi strategi", loc="left")

    ax = axes[1][1]
    names = list(unit_mix)
    w = 0.15
    xs = np.arange(len(names))
    for j, s in enumerate(sorted(SUBGOALS)):
        ax.bar(xs + (j - 2) * w, [unit_mix[n]["mix"][j] for n in names], width=w,
               color=str(0.35 + 0.13 * j), edgecolor="black", lw=0.4, label=SUBGOALS[s])
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("Proporsi langkah (%)")
    ax.margins(y=0.22)
    ax.set_title("(d) Sub-tujuan per kelas konteks", loc="left")
    ax.legend(ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.02))

    fig.tight_layout()
    print("panel a x-ticks:", [round(t) for t in axes[0][0].get_xticks()],
          "xlim", [round(v) for v in axes[0][0].get_xlim()])
    print("panel d mix:", {k: [round(v, 1) for v in g["mix"]] for k, g in unit_mix.items()})
    path = os.path.join(OUT, "fig_behavior_diagnostics.png")
    fig.savefig(path)
    print("saved", path)
    print("hull mean %.1f std %.1f thirds %s" % (st.mean(hull), st.pstdev(hull),
                                                 [round(t) for t in thirds]))
    print("strategy dwell n=%d mean=%.1f median=%.1f p90=%.1f max=%d" % (
        len(dwell), st.mean(dwell), st.median(dwell),
        sorted(dwell)[int(0.9 * len(dwell))], max(dwell)))
    print("sub-goal switches per 100 steps:",
          {UNITS_K: round(v, 2) for UNITS_K, v in zip(
              ["GK", "CB", "CB", "LB", "RB", "DM", "CM", "CM", "LM", "RM", "CF"], sg_switches)})


if __name__ == "__main__":
    main()
