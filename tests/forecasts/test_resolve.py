from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime, timedelta

from src.forecasts.models import MarketTest, Mark, Thesis, ThesisEvidence
from src.forecasts.resolve import effective_status, propose_tests, resolve, resolve_one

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
    known = {"usd/a": MarketTest(thesis_id="usd/a", kind="none")}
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


def test_restating_renews_the_deadline() -> None:
    t = _thesis().model_copy(update={"last_seen": START + timedelta(days=3)})
    res = resolve_one(
        t,
        _test(kind="level", level=110, by="2024-01-02"),
        "s",
        _path([100, 101, 102, 115]),
        today=date(2025, 1, 1),
    )
    assert res and res.verdict == "hit" and res.window_end == START + timedelta(days=3)


def test_fractional_move_is_read_as_percent() -> None:
    assert _test(kind="move", move_pct=0.15).move_pct == 15
