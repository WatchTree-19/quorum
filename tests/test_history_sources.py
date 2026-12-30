"""Guards on the rating-action files, so the labels cannot drift unseen.

Every action in data/history_raw carries a row in data/history_sources.csv that
names where it was read. The faults found on 10 Dec 2026 (actions paired with a
neighbouring row's date, series cut short) were invisible to every other test,
because the tests only counted what the files produced.
"""

import csv
from pathlib import Path

from quorum.adapters.sovereign_history import _parse_actions
from quorum.adapters.sovereign_ratings import is_speculative, notch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "history_raw"
SOURCES = ROOT / "data" / "history_sources.csv"
SNAPSHOT = ROOT / "data" / "sovereign_ratings.csv"
NAME = {"SP": "S&P", "MOODYS": "Moody's", "FITCH": "Fitch"}
NOT_RATED = {"NR", "WR"}
# Accepted levels of evidence for a boundary crossing. All three agencies'
# full histories have been read at the agency (Moody's signed in).
CONFIRMED = {"agency", "agency_report_official_site", "central_bank", "news_citing_agency"}


def _file_rows():
    rows = set()
    for path in sorted(RAW.glob("*.txt")):
        for agency, acts in _parse_actions(path).items():
            for date, rating in acts:
                rows.add((path.stem, NAME[agency], date, rating))
    return rows


def _source_rows():
    with SOURCES.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_there_are_27_countries():
    assert len(list(RAW.glob("*.txt"))) == 27


def test_every_action_has_a_source_row_and_every_source_row_an_action():
    listed = {(r["iso3"], r["agency"], r["date"], r["rating"]) for r in _source_rows()}
    assert listed == _file_rows()
    assert all(r["source"].strip() and r["source_class"].strip() for r in _source_rows())


def test_every_rating_reads_as_a_grade_or_as_not_rated():
    for path in sorted(RAW.glob("*.txt")):
        for agency, acts in _parse_actions(path).items():
            for date, rating in acts:
                assert rating in NOT_RATED or notch(rating, agency) is not None, (path.stem, agency, date, rating)


def test_each_series_is_in_date_order_with_no_repeated_rating():
    for path in sorted(RAW.glob("*.txt")):
        for agency, acts in _parse_actions(path).items():
            dates = [d for d, _ in acts]
            assert dates == sorted(dates), (path.stem, agency)
            for (_, a), (_, b) in zip(acts, acts[1:]):
                assert a != b, (path.stem, agency, a)


def test_crossings_flagged_in_the_source_table_match_the_files():
    flagged = {(r["iso3"], r["agency"], r["date"]) for r in _source_rows() if r["crosses_boundary"] == "yes"}
    found = set()
    for path in sorted(RAW.glob("*.txt")):
        for agency, acts in _parse_actions(path).items():
            prev = None
            for date, rating in acts:
                side = is_speculative(rating, agency)
                if prev is not None and side is not None and side != prev:
                    found.add((path.stem, NAME[agency], date))
                if side is not None:
                    prev = side
    assert flagged == found
    assert len(found) == 142


def test_no_crossing_rests_on_a_compiled_page_alone():
    # Greece, S&P, 20 Oct 2023 is the one exception: two compiled pages agree
    # and it was checked against news reports on 3 Nov 2026 (RESULTS.md).
    allowed = {("GRC", "S&P", "2023-10-20")}
    weak = {
        (r["iso3"], r["agency"], r["date"])
        for r in _source_rows()
        if r["crosses_boundary"] == "yes" and r["source_class"] not in CONFIRMED
    }
    assert weak == allowed


def test_latest_side_agrees_with_the_snapshot_of_12_sep_2026():
    """A second source for where each series ends.

    The snapshot (data/sovereign_ratings.csv) was compiled separately on
    12 Sep 2026. A series that stops early, the fault that hid Oman's and
    Azerbaijan's upgrades, shows up here as a disagreement about which side of
    the line the country is on. There were three, all errors in the compiled
    list, until the snapshot was corrected (data/snapshot_corrections.csv).
    """
    with SNAPSHOT.open(encoding="utf-8", newline="") as fh:
        snap = {r["iso3"]: r for r in csv.DictReader(fh)}
    differ = set()
    for path in sorted(RAW.glob("*.txt")):
        for agency, col in (("SP", "sp"), ("MOODYS", "moodys"), ("FITCH", "fitch")):
            acts = [r for d, r in _parse_actions(path)[agency] if d <= "2026-09-12"]
            ours = is_speculative(acts[-1], agency) if acts else None
            theirs = is_speculative(snap[path.stem][col].strip(), agency) if snap[path.stem][col].strip() else None
            if ours != theirs:
                differ.add((path.stem, agency))
    assert differ == set()


def test_snapshot_carries_every_recorded_correction():
    col = {"S&P": "sp", "Moody's": "moodys", "Fitch": "fitch"}
    with (ROOT / "data" / "snapshot_corrections.csv").open(encoding="utf-8", newline="") as fh:
        fixes = list(csv.DictReader(fh))
    assert len(fixes) == 52
    for name in ("sovereign_ratings.csv", "sovereign_panel.csv"):
        with (ROOT / "data" / name).open(encoding="utf-8", newline="") as fh:
            snap = {r["iso3"]: r for r in csv.DictReader(fh)}
        for f in fixes:
            want = "" if f["corrected"] == "NR" else f["corrected"]
            assert snap[f["iso3"]][col[f["agency"]]] == want, (name, f["iso3"], f["agency"])
