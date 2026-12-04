from simulated_gaps import gap_table


def _row(table: str, prefix: str) -> list[float]:
    line = next(l for l in table.splitlines() if l.startswith(f"| {prefix}"))
    cells = line.split("|")[2:-1]
    return [float(c.split()[0]) for c in cells]


def test_lazy_negative_and_all_agree_oa_positive():
    table = gap_table(n_boot=50)
    assert all(g < 0 for g in _row(table, "lazy"))
    assert _row(table, "all-agree")[0] > 0


def test_no_negative_zero_in_table():
    assert "-0.000" not in gap_table(n_boot=50)
