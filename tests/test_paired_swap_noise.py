"""The README's paired swap noise check: its stated gaps follow from its own table of ratings."""

import re
from pathlib import Path

import pytest

from llm_eval_kit.comparators.numeric import NumericComparator
from llm_eval_kit.loader import load_suite

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
SUITE = load_suite(ROOT / "examples" / "paired_swap_suite.yaml")


def _table() -> dict[str, list[int]]:
    block = README.split("<!-- paired-swap-noise-table: start -->")[1].split("<!-- paired-swap-noise-table: end -->")[0]
    rows = {}
    for line in block.strip().splitlines()[2:]:  # skip the header and the divider
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows[cells[0]] = [int(c) for c in cells[1:]]
    return rows


def _score(case_id: str, rating: int) -> float:
    """The suite's own scorer for a rating, so the table is read the way the gate reads replies."""
    case = next(c for c in SUITE.paired_swap_cases if c.id == case_id)
    return NumericComparator(abs_tol=case.abs_tol).compare(str(rating), case.expected).score


def test_table_covers_every_pair_of_the_shipped_suite():
    assert sorted(_table()) == sorted(c.id for c in SUITE.paired_swap_cases)


def test_stated_swap_and_same_version_gaps_match_the_table():
    rows = _table()
    swap = [
        sum(abs(_score(cid, r[a]) - _score(cid, r[b])) for cid, r in rows.items()) / len(rows)
        for a, b in ((0, 1), (2, 3))  # run 1 (a, b), run 2 (a, b)
    ]
    noise = sum(
        abs(_score(cid, r[i]) - _score(cid, r[i + 2])) for cid, r in rows.items() for i in (0, 1)
    ) / (2 * len(rows))
    assert swap == [pytest.approx(1 / 30), pytest.approx(1 / 30)]
    assert noise == 0.0
    assert "Swap gap: 0.033 in run 1 and 0.033 in run 2" in README
    assert "Same-version gap: 0.000." in README
    assert swap[0] > noise and swap[1] > noise  # the README's "larger than the noise seen"
    assert re.search(r"same-version gap between the runs 0\.000", README)
