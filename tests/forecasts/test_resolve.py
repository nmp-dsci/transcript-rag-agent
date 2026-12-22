from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime, timedelta

import pytest

from src.forecasts.market import fingerprint
from src.forecasts.models import (
    MarketTest,
    Mark,
    Source,
    Thesis,
    ThesisEvidence,
    TrajectoryPoint,
)
from src.forecasts.outlook import outlook_rows
from src.forecasts.render import render_ledger
from src.forecasts.resolve import (
    effective_status,
    propose_tests,
    resolve,
    resolve_one,
)

from .conftest import FakeLLM

START = date(2024, 1, 1)


def _thesis(tid: str = "usd/t", episodes: int = 5) -> Thesis:
    return Thesis(
        id=tid,
        title="DXY to 150",
        topic="usd",
        subject="DXY",
        summary="s",
        call_ids=[],
        first_seen=START,
        last_seen=START,
        episodes=episodes,
        horizon="cyclical",
    )


def _path(values: list[float]) -> list[tuple[date, float]]:
    return [(START + timedelta(days=i), v) for i, v in enumerate(values)]


def _test(**kw: object) -> MarketTest:
    return MarketTest.model_validate({"thesis_id": "usd/t", **kw})


def test_level_hit_uses_path_not_endpoint() -> None:
    res = resolve_one(
        _thesis(),
        _test(kind="level", direction="up", level=110),
        "s",
        _path([100, 112, 99]),
        today=date(2025, 1, 1),
    )
    assert res and res.verdict == "hit" and res.hit_date == START + timedelta(days=1)
    assert (res.peak_value, res.trough_value) == (112, 99)


def test_move_down_is_relative_to_first_seen() -> None:
    res = resolve_one(
        _thesis(),
        _test(kind="move", direction="down", move_pct=15),
        "s",
        _path([200, 175, 169]),
        today=date(2025, 1, 1),
    )
    assert res and res.verdict == "hit" and res.target == 170


def test_missed_only_after_its_own_deadline() -> None:
    path = _path([100, 101, 102, 103])
    missed = resolve_one(
        _thesis(),
        _test(kind="level", level=110, by="2024-01-02"),
        "s",
        path,
        today=date(2025, 1, 1),
    )
    pending = resolve_one(
        _thesis(), _test(kind="level", level=110), "s", path, today=date(2025, 1, 1)
    )
    assert missed and missed.verdict == "missed" and missed.window_end == date(2024, 1, 2)
    assert pending and pending.verdict == "pending" and pending.progress == 0.3


def test_hit_after_deadline_does_not_count() -> None:
    res = resolve_one(
        _thesis(),
        _test(kind="level", level=110, by="2024-01-02"),
        "s",
        _path([100, 101, 120]),
        today=date(2025, 1, 1),
    )
    assert res and res.verdict == "missed"


def test_target_already_met_is_untested() -> None:
    res = resolve_one(
        _thesis(),
        _test(kind="level", direction="up", level=90),
        "s",
        _path([100, 120]),
        today=date(2025, 1, 1),
    )
    assert res and res.verdict == "untested" and "already met" in res.note


def test_none_test_keeps_path_stats() -> None:
    res = resolve_one(
        _thesis(),
        _test(kind="none", reason="structural"),
        "s",
        _path([5, 7, 4]),
        today=date(2025, 1, 1),
    )
    assert res and res.verdict == "untested" and res.peak_value == 7 and res.note == "structural"


def test_status_precedence_mark_market_proposed() -> None:
    t = _thesis()
    res = resolve_one(
        t, _test(kind="level", level=110), "s", _path([100, 120]), today=date(2025, 1, 1)
    )
    mark = Mark(thesis_id=t.id, status="failed", at=datetime.now(UTC))
    assert effective_status(t, mark, res) == ("failed", "marked")
    assert effective_status(t, None, res) == ("realised", "market")
    assert effective_status(t, None, None) == ("open", "proposed")


def _ev(tid: str) -> ThesisEvidence:
    return ThesisEvidence(
        thesis_id=tid,
        series="yahoo:DX-Y.NYB",
        label="DXY",
        unit="index",
        start_date=START,
        start_value=100,
        now_date=START,
        now_value=100,
        change=0,
    )


def test_propose_tests_reuses_known_and_never_shows_the_path() -> None:
    theses = [_thesis("usd/a"), _thesis("usd/b")]
    evidence = {"usd/a": _ev("usd/a"), "usd/b": _ev("usd/b")}
    llm = FakeLLM(
        json.dumps(
            {
                "tests": [
                    {"thesis_id": "usd/b", "kind": "level", "level": 150, "by": "2026"},
                    {"thesis_id": "usd/zz", "kind": "level", "level": 1},
                ]
            }
        )
    )
    known = {
        "usd/a": MarketTest(
            thesis_id="usd/a",
            kind="none",
            fingerprint=fingerprint(theses[0], evidence["usd/a"].series),
        )
    }
    tests = asyncio.run(propose_tests(theses, evidence, llm=llm, known=known))
    assert set(tests) == {"usd/a", "usd/b"} and tests["usd/b"].by == date(2026, 12, 31)
    prompt = llm.prompts[0][1]
    assert "usd/b" in prompt and "usd/a" not in prompt and "= 100 on 2024-01-01" in prompt


def test_resolve_queries_each_series_once() -> None:
    class Reader:
        def __init__(self) -> None:
            self.asked: list[str] = []

        def series(self, key: str, start: date) -> list[tuple[date, float]]:
            self.asked.append(key)
            return _path([100, 160])

    theses = [_thesis("usd/a"), _thesis("usd/b")]
    tests = {t.id: MarketTest(thesis_id=t.id, kind="level", level=150) for t in theses}
    reader = Reader()
    out = resolve(theses, tests, {t.id: _ev(t.id) for t in theses}, reader, today=date(2025, 1, 1))
    assert reader.asked == ["yahoo:DX-Y.NYB"] and {r.verdict for r in out.values()} == {"hit"}


def test_avoid_inverts_the_verdict() -> None:
    crash = _test(kind="move", direction="down", move_pct=50, expect="avoid", by="2024-01-03")
    held = resolve_one(_thesis(), crash, "s", _path([100, 90, 95, 97]), today=date(2025, 1, 1))
    broke = resolve_one(_thesis(), crash, "s", _path([100, 40, 95, 97]), today=date(2025, 1, 1))
    assert held and held.verdict == "hit"
    assert broke and broke.verdict == "missed" and broke.hit_date == START + timedelta(days=1)
    open_ = resolve_one(
        _thesis(),
        _test(kind="move", direction="down", move_pct=50, expect="avoid"),
        "s",
        _path([100, 90]),
        today=date(2025, 1, 1),
    )
    assert open_ and open_.verdict == "pending"


@pytest.mark.parametrize(
    ("stance", "verdict", "window_days"),
    [("restates", "hit", 11), ("reverses", "missed", 1), ("says-played-out", "missed", 1)],
)
def test_only_repeating_calls_renew_the_deadline_by_its_span(
    stance: str, verdict: str, window_days: int
) -> None:
    again = TrajectoryPoint.model_validate(
        {"date": START + timedelta(days=10), "call_id": "c", "stance": stance}
    )
    res = resolve_one(
        _thesis().model_copy(update={"trajectory": [again]}),
        _test(kind="level", level=110, by="2024-01-02"),
        "s",
        _path([100] * 11 + [115, 120]),
        today=date(2025, 1, 1),
    )
    assert res and res.verdict == verdict
    assert res.window_end == START + timedelta(days=window_days)


@pytest.mark.parametrize(
    ("values", "shown"),
    [([100, 90, 95], "held"), ([100, 40, 95], "broke on 2024-01-02")],
)
def test_avoid_is_shown_as_the_claim_he_made(values: list[float], shown: str) -> None:
    thesis = _thesis()
    test = _test(kind="move", direction="down", move_pct=50, expect="avoid", by="2024-01-03")
    res = resolve_one(thesis, test, "s", _path(values), today=date(2025, 1, 1))
    assert res
    source = Source(slug="s", channel="@c", census_at=datetime.now(UTC))
    html = render_ledger(
        source, [], [thesis], {}, {}, today=date(2025, 1, 1), resolutions={thesis.id: res}
    )
    (row,) = outlook_rows([thesis], {}, {}, {thesis.id: res})
    for text in (html, row):
        assert "avoid: stays above 50" in text and shown in text
        assert "hit None" not in text and "reach 50" not in text


@pytest.mark.parametrize(("title", "series"), [("DXY to 150", "s"), ("new claim", "s")])
def test_cached_test_is_dropped_when_the_claim_changes(title: str, series: str) -> None:
    old = _thesis()
    evidence = {old.id: _ev(old.id).model_copy(update={"series": series})}
    known = {old.id: _test(kind="level", level=1, fingerprint=fingerprint(old, series))}
    llm = FakeLLM(json.dumps({"tests": [{"thesis_id": old.id, "kind": "level", "level": 2}]}))
    new = old.model_copy(update={"title": title})
    tests = asyncio.run(propose_tests([new], evidence, llm=llm, known=known))
    assert tests[old.id].level == (1 if title == old.title else 2)


def test_fractional_move_is_read_as_percent() -> None:
    assert _test(kind="move", move_pct=0.15).move_pct == 15


@pytest.mark.parametrize("expect", ["reach", "avoid"])
@pytest.mark.parametrize(
    ("dates", "settled"),
    [
        ([date(2026, 10, 1), date(2026, 11, 1)], False),
        ([date(2026, 11, 1), date(2026, 12, 1)], True),
        ([date(2026, 12, 29), date(2026, 12, 30)], False),
        ([date(2026, 12, 30), date(2027, 1, 4)], True),
    ],
)
def test_deadline_is_judged_only_once_the_series_covers_it(
    expect: str, dates: list[date], settled: bool
) -> None:
    thesis = _thesis().model_copy(update={"first_seen": date(2026, 10, 1)})
    res = resolve_one(
        thesis,
        _test(kind="level", level=110, by="2026-12-31", expect=expect),
        "s",
        [(d, 100.0) for d in dates],
        today=date(2027, 1, 5),
    )
    done = "missed" if expect == "reach" else "hit"
    assert res and res.verdict == (done if settled else "pending")


@pytest.mark.parametrize(
    ("values", "status"),
    [
        ([100, 120, 100], ("realised", "market")),
        ([100, 100, 120], ("abandoned", "proposed")),
    ],
)
def test_a_reversal_closes_the_test_window(values: list[float], status: tuple[str, str]) -> None:
    reversal = TrajectoryPoint(date=START + timedelta(days=1), call_id="c", stance="reverses")
    thesis = _thesis().model_copy(update={"trajectory": [reversal], "proposed_status": "abandoned"})
    res = resolve_one(
        thesis, _test(kind="level", level=110), "s", _path(values), today=date(2025, 1, 1)
    )
    assert res and res.window_end == reversal.date
    assert effective_status(thesis, None, res) == status


@pytest.mark.parametrize("later", ["asserts", "restates", "strengthens"])
def test_repeating_an_idea_after_a_reversal_reopens_the_window(later: str) -> None:
    trajectory = [
        TrajectoryPoint.model_validate(
            {"date": START + timedelta(days=day), "call_id": "c", "stance": stance}
        )
        for day, stance in [(1, "reverses"), (2, later)]
    ]
    res = resolve_one(
        _thesis().model_copy(update={"trajectory": trajectory}),
        _test(kind="level", level=110),
        "s",
        _path([100, 100, 100, 120]),
        today=date(2025, 1, 1),
    )
    assert res and res.verdict == "hit" and res.reversed_on is None


def test_a_test_closed_by_reversal_still_shows_its_target() -> None:
    reversal = TrajectoryPoint(date=START + timedelta(days=1), call_id="c", stance="reverses")
    thesis = _thesis().model_copy(update={"trajectory": [reversal]})
    res = resolve_one(
        thesis, _test(kind="level", level=110), "s", _path([100, 100]), today=date(2025, 1, 1)
    )
    assert res
    source = Source(slug="s", channel="@c", census_at=datetime.now(UTC))
    html = render_ledger(
        source, [], [thesis], {}, {}, today=date(2025, 1, 1), resolutions={thesis.id: res}
    )
    core, card = html.split('id="theses"')
    for section in (core, card):
        assert "≥ 110" in section and "closed by reversal on 2024-01-02" in section
        assert "no numeric test" not in section and "no market test" not in section
