"""Report figures from ``data/runs/<run>/full_results.json``; writes PDF and PNG to ``report/figures/``.

fig_gaps       incentive gap of each strategy under each rule, as a fraction of the honest score
fig_effort     effort costs at which all-honest and all-lazy are equilibria of the honest/lazy game
fig_generator  the lazy gap within each answer generator
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run_judges import RUNS_DIR  # noqa: E402

FIG_DIR = Path(__file__).resolve().parents[1] / "report" / "figures"
RULES = ("oa", "ca", "dmi")
RULE_NAME = {"oa": "Output agreement", "ca": "Correlated agreement", "dmi": "DMI"}
COLOR = {"oa": "#257de0", "ca": "#f47230", "dmi": "#00b894"}  # first three categorical slots (validated all-pairs)
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
STRATEGY = [  # top to bottom
    ("lazy", "lazy (1 judge)"), ("skim", "skim (1 judge)"), ("sycophant", "sycophant (1 judge)"),
    ("constant_faithful", "always FAITHFUL (1 judge)"), ("constant_unfaithful", "always UNFAITHFUL (1 judge)"),
    ("all_agree", "all-agree (4 judges)"), ("targeted", "targeted (2 judges, mean of 24)"),
    ("oracle", "oracle: reports the truth"),
]
GENERATOR_NAME = {"gpt-4-0613": "GPT-4", "gpt-3.5-turbo-0613": "GPT-3.5", "llama-2-70b-chat": "Llama-2-70B",
                  "mistral-7B-instruct": "Mistral-7B"}

plt.rcParams.update({
    "font.size": 9, "font.family": "sans-serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "pdf.fonttype": 42,
})


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _interval(ax, y, t, color, *, fmt="{:+.2f}", label_dx=0.0):
    point, lo, hi = t
    ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
    ax.plot([point], [y], "o", color=color, ms=6, mec="white", mew=1, zorder=3)
    ax.annotate(fmt.format(point), (hi, y), xytext=(5 + label_dx, 0), textcoords="offset points",
                va="center", ha="left", fontsize=8, color=INK)


def fig_gaps(r: dict) -> None:
    g = r["gaps"]
    rows = [(k, label) for k, label in STRATEGY if f"{k}|rel|oa" in g]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.36 * len(rows) + 1.0), sharey=True)
    for ax, rule in zip(axes, RULES):
        for y, (k, _) in enumerate(rows):
            _interval(ax, y, g[f"{k}|rel|{rule}"], COLOR[rule])
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        ax.set_xlim(-1.12, 0.62)
        ax.set_xticks([-1, -0.5, 0, 0.5])
        ax.set_title(RULE_NAME[rule])
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)), [label for _, label in rows])
    axes[0].invert_yaxis()
    axes[1].set_xlabel("incentive gap as a fraction of the deviators' honest score (right of 0: the deviation pays)")
    fig.subplots_adjust(wspace=0.16)
    _save(fig, "fig_gaps")


def fig_effort(r: dict) -> None:
    th = r["thresholds"]
    fig, ax = plt.subplots(figsize=(6.6, 2.0))
    for y, rule in enumerate(RULES):
        c_h, c_l = th[f"rel_c_honest|{rule}"], th[f"rel_c_lazy|{rule}"]
        ax.plot([max(c_l[0], 0), c_h[0]], [y, y], color=COLOR[rule], lw=9, alpha=0.25, solid_capstyle="butt", zorder=1)
        for t, dy, marker in ((c_l, -0.2, "s"), (c_h, 0.2, "o")):
            ax.plot([t[1], t[2]], [y + dy] * 2, color=COLOR[rule], lw=2, solid_capstyle="round", zorder=2)
            ax.plot([t[0]], [y + dy], marker, color=COLOR[rule], ms=6, mec="white", mew=1, zorder=3)
        ax.annotate(f"all-lazy is an equilibrium above {max(c_l[0], 0):.2f}", (c_l[2], y - 0.2), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.annotate(f"all-honest is an equilibrium below {c_h[0]:.2f}", (c_h[2], y + 0.2), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=0)
    ax.set_yticks(range(3), ["OA", "CA", "DMI"])
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(-0.05, 1.3)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("effort cost of honest judging, as a fraction of the mean all-honest score")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    _save(fig, "fig_effort")


def fig_generator(r: dict) -> None:
    pg = r["per_generator"]
    order = sorted(pg, key=lambda k: pg[k]["honest_accuracy"])
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 1.9), sharey=True)
    for ax, rule in zip(axes, RULES):
        for y, k in enumerate(order):
            _interval(ax, y, pg[k]["lazy_gap"][rule], COLOR[rule], fmt="{:+.3f}" if rule == "dmi" else "{:+.2f}")
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        lo = min(pg[k]["lazy_gap"][rule][1] for k in order)
        ax.set_xlim(lo * 1.08, -lo * 0.45)
        ax.set_title(RULE_NAME[rule])
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(order)),
                       [f"{GENERATOR_NAME.get(k, k)} (honest acc. {pg[k]['honest_accuracy']:.2f})" for k in order])
    axes[0].invert_yaxis()
    axes[1].set_xlabel("lazy incentive gap (mean over the four judges, score units)")
    fig.subplots_adjust(wspace=0.16)
    _save(fig, "fig_generator")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default="main")
    args = parser.parse_args()
    r = json.loads((RUNS_DIR / args.run / "full_results.json").read_text())
    fig_gaps(r)
    fig_effort(r)
    fig_generator(r)
    print(f"wrote 3 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
