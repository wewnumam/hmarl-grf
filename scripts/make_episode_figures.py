"""Figures for the single-episode behaviour subsection (BAB 6) - seed 39."""
import json, os, collections, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.colors import LinearSegmentedColormap

ROOT = r"C:\1_projects\UGM\tesis\proposal"
TRACE = os.path.join(ROOT, r"Source Code\hmarl-grf\dumps_episodes\scan_s7\seed39\trace.json")
FRAMES = os.path.join(ROOT, r"Source Code\hmarl-grf\dumps_episodes\scan_s7\seed39\frames")
OUT = os.path.join(ROOT, "Figures")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "black",
    "xtick.direction": "in", "ytick.direction": "in",
    "savefig.dpi": 300,
})

d = json.load(open(TRACE))
roles = d["roles"]
st = d["steps"]
T = np.array([s["t"] for s in st])
ballx = np.array([s["ball"][0] for s in st])
sub_team = np.array([collections.Counter(s["subs"]).most_common(1)[0][0] for s in st])
modal = np.array([collections.Counter(s["actions"]).most_common(1)[0][1] / 11 for s in st])
slide = np.array([sum(1 for a in s["actions"] if a == 16) / 11 for s in st])
goals = [st[i]["t"] for i in range(1, len(st)) if st[i]["score"] != st[i - 1]["score"]]

# ---------------------------------------------------------------- Figure 1
fig, axes = plt.subplots(3, 1, figsize=(6.3, 5.8), sharex=True,
                         gridspec_kw={"height_ratios": [1.25, 1, 1]})
ax = axes[0]
ax.step(T, sub_team, where="post", color="black", lw=0.9)
ax.fill_between(T, sub_team, step="post", color="0.82", lw=0)
ax.set_yticks(range(1, 5))
ax.set_ylim(0.7, 4.6)
ax.set_ylabel("sub-goal tim")
ax.text(0.01, 0.96, r"$\pi^H$: macro-goal 2 pada 120/120 keputusan",
        transform=ax.transAxes, va="top", fontsize=8.5)
for g in goals:
    ax.axvline(g, color="0.35", ls=":", lw=0.6)
ax.text(goals[0] + 18, 4.3, "gol 1", fontsize=7)
ax.text(goals[-1] + 15, 4.3, "gol 4", fontsize=7)

ax = axes[1]
ax.plot(T, ballx, color="black", lw=0.5, alpha=0.85)
ax.axhline(0, color="0.4", lw=0.6, ls="--")
ax.axhline(-1 / 3, color="0.5", lw=0.5, ls=":")
ax.axhline(1 / 3, color="0.5", lw=0.5, ls=":")
ax.fill_between(T, ballx, 0, where=(ballx < 0), color="0.88", lw=0)
for g in goals:
    ax.axvline(g, color="0.35", ls=":", lw=0.6)
ax.set_ylim(-1.1, 0.55)
ax.set_ylabel("posisi-$x$ bola")
ax.text(0.01, 0.94, "batas sepertiga", transform=ax.transAxes, va="top", fontsize=7.5)

ax = axes[2]
w = 41
ms = np.convolve(modal, np.ones(w) / w, mode="same")
ss = np.convolve(slide, np.ones(w) / w, mode="same")
ax.plot(T, ms, color="black", lw=1.0, label="aksi modal")
ax.plot(T, ss, color="0.45", lw=1.0, ls="--", label="pangsa sliding")
for g in goals:
    ax.axvline(g, color="0.35", ls=":", lw=0.6)
ax.set_ylim(0.15, 1.02)
ax.set_xlim(0, 2999)
ax.set_ylabel("pangsa agen")
ax.set_xlabel("langkah ($t$)")
ax.legend(loc="lower left", frameon=False, fontsize=8, ncol=2)
for i, a in enumerate(axes):
    a.text(-0.075, 1.0, "(" + "abc"[i] + ")", transform=a.transAxes,
           va="bottom", ha="right", fontsize=9.5)
fig.tight_layout(h_pad=0.4)
fig.savefig(os.path.join(OUT, "fig_episode_timeline.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
cols = [("mundur", {1, 2, 8}), ("maju", {4, 5, 6}), ("atas/bawah", {3, 7}),
        ("sprint", {13}), ("tembak", {12}), ("sliding", {16})]
cnt = {sg: collections.Counter() for sg in range(5)}
for s in st:
    for sg, a in zip(s["subs"], s["actions"]):
        cnt[sg][a] += 1
sgs = [sg for sg in range(5) if sum(cnt[sg].values()) > 0]
M = np.zeros((len(sgs), len(cols)))
nrow = []
for i, sg in enumerate(sgs):
    tot = sum(cnt[sg].values())
    nrow.append(tot)
    for j, (_, aset) in enumerate(cols):
        M[i, j] = 100.0 * sum(cnt[sg][a] for a in aset) / tot
fig, ax = plt.subplots(figsize=(4.6, 2.6))
cmap = LinearSegmentedColormap.from_list("g", ["white", "0.62"])
ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(cols)), [c[0] for c in cols], rotation=30, ha="right")
ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(sgs), 1), minor=True)
ax.grid(which="minor", color="white", lw=1.0)
ax.tick_params(which="minor", length=0)
ax.set_yticks(range(len(sgs)), [f"sub-goal {sg}\n($n={n}$)" for sg, n in zip(sgs, nrow)], fontsize=7.5)
for i in range(len(sgs)):
    for j in range(len(cols)):
        v = M[i, j]
        ax.text(j, i, f"{v:.0f}" if v >= 0.5 else "\u2013", ha="center", va="center",
                fontsize=8, color="white" if v > 75 else "black")
ax.set_xlabel("kelompok aksi level rendah (%)")
ax.set_ylabel("instruksi level menengah")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_episode_mapping.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 4 (video frames)
import matplotlib.image as mpimg
frames = [("f_0.0.png", r"(a) $t=0$"), ("f_36.4.png", r"(b) $t=324$"),
          ("f_70.5.png", r"(c) $t=625$"), ("f_150.5.png", r"(d) $t=1385$")]
fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.9))
for ax, (fn, lab) in zip(axes.flat, frames):
    img = mpimg.imread(os.path.join(FRAMES, fn))
    ax.imshow(img)
    ax.axis("off")
    ax.text(0.01, 1.02, lab, transform=ax.transAxes, fontsize=8.5, va="bottom")
fig.tight_layout(h_pad=0.5, w_pad=0.4)
fig.savefig(os.path.join(OUT, "fig_episode_frames.png"), bbox_inches="tight")
plt.close(fig)
print("all 4 figures done")
