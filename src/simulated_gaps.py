"""Simulated incentive-gap table: 4 strategies x 3 rules, each cell ``gap [lo, hi]``.

World: 4 judges, 160 items, sensitivity = specificity = 0.8, seed 0. The expected signs
are in ``prep/2026-11-06-design.md``. Writes ``data/simulated_gaps.md``.
"""

from __future__ import annotations

from analyze import _f
from incentive_gap import bootstrap_gap
from ragtruth import DATA_DIR
from scoring import RULES
from simulate import all_agree, honest, lazy, make_world, sycophant, targeted

HEADER = "Simulated world: 4 judges, 160 items, sensitivity = specificity = 0.8, seed 0; 95% item-bootstrap CIs."


def gap_table(n_boot: int = 1000) -> str:
    world = make_world(4, 160, sensitivity=0.8, specificity=0.8, seed=0)
    base = honest(world).reports
    strategies = {
        "lazy (accuracy 0.6)": lazy(world, 0, accuracy=0.6),
        "all-agree": all_agree(world),
        "targeted (judges 0,1; target 0)": targeted(world, (0, 1), 0),
        "sycophant (judge 0)": sycophant(world, 0),
    }
    lines = [HEADER, "", "| strategy | " + " | ".join(RULES) + " |", "|---|" + "---|" * len(RULES)]
    for name, attack in strategies.items():
        cells = []
        for rule in RULES:
            gap, lo, hi = bootstrap_gap(base, attack, rule, n_boot=n_boot, seed=0)
            cells.append(f"{_f(gap)} [{_f(lo)}, {_f(hi)}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    table = gap_table()
    (DATA_DIR / "simulated_gaps.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
