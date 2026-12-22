from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime

from src.forecasts.consolidate import consolidate, proposed_status
from src.forecasts.models import Call, Thesis, TrajectoryPoint, VideoExtraction

from .conftest import FakeLLM, raw_call


def _extraction(video_id: str, day: date, **call_overrides: object) -> VideoExtraction:
    fields = {k: v for k, v in raw_call(**call_overrides).items() if k != "chunk_index"}
    call = Call(
        **fields,
        chunk_index=1,
        id=f"{video_id}#1",
        video_id=video_id,
        upload_date=day,
        chunk_id=f"chunk:{video_id}:1",
    )
    return VideoExtraction(
        video_id=video_id,
        upload_date=day,
        model="m",
        prompt_version="p",
        extracted_at=datetime.now(UTC),
        calls=[call],
    )


def _thesis(**kw: object) -> Thesis:
    base = dict(
        id="usd/x",
        title="t",
        topic="usd",
        subject="s",
        summary="",
        call_ids=["a"],
        first_seen=date(2023, 1, 1),
        last_seen=date(2024, 1, 1),
        episodes=1,
        horizon="cyclical",
    )
    base.update(kw)
    return Thesis(**base)  # type: ignore[arg-type]


def test_dates_and_counts_are_derived_not_taken_from_model() -> None:
    xs = [
        _extraction("v1", date(2023, 5, 1)),
        _extraction("v2", date(2024, 2, 1)),
        _extraction("v3", date(2023, 1, 7), due_by="2023-06-30"),
    ]
    draft = {
        "theses": [
            {
                "key": "dollar-milkshake",
                "title": "Dollar goes up",
                "call_ids": ["v2#1", "v1#1", "v3#1", "ghost#9"],
                "first_seen": "1999-01-01",
                "trajectory": [{"call_id": "v2#1", "stance": "softens"}],
            }
        ]
    }
    theses = asyncio.run(consolidate(xs, llm=FakeLLM(json.dumps(draft)), today=date(2025, 1, 1)))
    t = theses[0]
    assert t.id == "usd/dollar-milkshake"
    assert (t.first_seen, t.last_seen, t.episodes) == (date(2023, 1, 7), date(2024, 2, 1), 3)
    assert t.call_ids == ["v3#1", "v1#1", "v2#1"]
    assert [p.stance for p in t.trajectory] == ["asserts", "restates", "softens"]
    assert t.due_by == date(2023, 6, 30) and t.overdue


def test_each_call_in_at_most_one_thesis_and_guests_excluded() -> None:
    xs = [
        _extraction("v1", date(2023, 5, 1)),
        _extraction("v2", date(2023, 6, 1)),
        _extraction("g1", date(2023, 7, 1), speaker="guest"),
    ]
    draft = {
        "theses": [
            {"key": "a", "call_ids": ["v1#1", "v2#1"]},
            {"key": "b", "call_ids": ["v2#1", "g1#1"]},
        ]
    }
    llm = FakeLLM(json.dumps(draft))
    theses = asyncio.run(consolidate(xs, llm=llm, today=date(2025, 1, 1)))
    assert [t.call_ids for t in theses] == [["v1#1", "v2#1"]]
    assert "g1#1" not in llm.prompts[0][1]


def test_status_rule_table() -> None:
    today = date(2025, 1, 1)
    tp = lambda s: [TrajectoryPoint(date=date(2024, 1, 1), call_id="a", stance=s)]  # noqa: E731
    assert proposed_status(_thesis(trajectory=tp("says-played-out")), today) == (
        "playing-out",
        True,
        False,
    )
    assert proposed_status(_thesis(trajectory=tp("reverses")), today)[0] == "abandoned"
    assert proposed_status(_thesis(falsifiable=False), today)[0] == "untestable"
    assert proposed_status(_thesis(due_by=date(2024, 6, 1)), today) == ("open", False, True)
    assert proposed_status(_thesis(), today) == ("open", False, False)


def test_one_failed_topic_does_not_sink_the_rest() -> None:
    xs = [
        _extraction("v1", date(2023, 5, 1)),
        _extraction("v2", date(2023, 6, 1), topic="gold-silver"),
    ]

    class HalfBroken(FakeLLM):
        async def complete(self, system: str, prompt: str) -> str:
            if "Topic: gold-silver" in prompt:
                raise RuntimeError("boom")
            return json.dumps({"theses": [{"key": "a", "call_ids": ["v1#1"]}]})

    failed: dict[str, str] = {}
    theses = asyncio.run(
        consolidate(xs, llm=HalfBroken(), today=date(2025, 1, 1), concurrency=1, failed=failed)
    )
    assert [t.id for t in theses] == ["usd/a"] and set(failed) == {"gold-silver"}
