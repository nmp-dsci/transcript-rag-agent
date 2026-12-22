"""Group calls into theses, one LLM call per topic (plan V3).

The model only proposes groupings, titles and stances. Dates, episode counts, horizon fallback,
due dates and the proposed status are derived here from the calls, so they are reproducible and
never invented.
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import date
from typing import Any, cast, get_args

from src.forecasts.llm import JsonLLM, parse_json_object
from src.forecasts.models import (
    Call,
    Horizon,
    Stance,
    Status,
    Thesis,
    TrajectoryPoint,
    VideoExtraction,
)
from src.forecasts.prompts import CONSOLIDATE_SYSTEM, consolidate_prompt

# Theses are about *his* views: guests' calls and views he only relays stay in the calls table.
THESIS_SPEAKERS = {"host", "unclear"}
_STANCES = set(get_args(Stance))
_HORIZONS = set(get_args(Horizon))


def thesis_calls(extractions: list[VideoExtraction]) -> list[Call]:
    return [c for x in extractions for c in x.calls if c.speaker in THESIS_SPEAKERS]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "thesis"


def proposed_status(thesis: Thesis, today: date) -> tuple[Status, bool, bool]:
    """(status, self_reported, overdue). Deterministic; only a mark sets realised/failed."""
    latest = thesis.trajectory[-1].stance if thesis.trajectory else "asserts"
    if latest == "says-played-out":
        return "playing-out", True, False
    if latest == "reverses":
        return "abandoned", False, False
    if not thesis.falsifiable:
        return "untestable", False, False
    overdue = thesis.due_by is not None and thesis.due_by < today
    return "open", False, overdue


def derive(draft: dict[str, Any], topic: str, calls: dict[str, Call], today: date) -> Thesis | None:
    ids = [i for i in draft.get("call_ids", []) if i in calls]
    if not ids:
        return None
    members = sorted((calls[i] for i in ids), key=lambda c: (c.upload_date, c.id))
    stances = {
        str(t.get("call_id")): str(t.get("stance"))
        for t in draft.get("trajectory", [])
        if isinstance(t, dict)
    }
    trajectory: list[TrajectoryPoint] = []
    for position, call in enumerate(members):
        given = stances.get(call.id, "")
        stance = cast(
            Stance, given if given in _STANCES else ("asserts" if position == 0 else "restates")
        )
        trajectory.append(TrajectoryPoint(date=call.upload_date, call_id=call.id, stance=stance))
    given_horizon = draft.get("horizon")
    horizon = cast(
        Horizon,
        given_horizon
        if given_horizon in _HORIZONS
        else Counter(c.horizon for c in members).most_common(1)[0][0],
    )
    dues = sorted(c.due_by for c in members if c.due_by)
    thesis = Thesis(
        id=f"{topic}/{_slug(str(draft.get('key') or draft.get('title') or ids[0]))}",
        title=str(draft.get("title") or members[0].statement).strip(),
        topic=members[0].topic if topic == "other" else topic,  # type: ignore[arg-type]
        subject=str(draft.get("subject") or members[0].subject).strip(),
        summary=str(draft.get("summary") or "").strip(),
        call_ids=[c.id for c in members],
        first_seen=members[0].upload_date,
        last_seen=members[-1].upload_date,
        episodes=len({c.video_id for c in members}),
        horizon=horizon,
        due_by=dues[0] if dues else None,
        falsifiable=bool(draft.get("falsifiable", any(c.falsifiable for c in members))),
        would_confirm=str(draft.get("would_confirm") or members[-1].would_confirm),
        would_refute=str(draft.get("would_refute") or members[-1].would_refute),
        trajectory=trajectory,
    )
    status, self_reported, overdue = proposed_status(thesis, today)
    return thesis.model_copy(
        update={"proposed_status": status, "self_reported": self_reported, "overdue": overdue}
    )


async def consolidate_topic(
    topic: str, calls: list[Call], *, llm: JsonLLM, today: date
) -> list[Thesis]:
    by_id = {c.id: c for c in calls}
    rows = [
        {
            **c.model_dump(include={"id", "kind", "horizon", "direction", "subject", "statement"}),
            "upload_date": c.upload_date.isoformat(),
        }
        for c in sorted(calls, key=lambda c: (c.upload_date, c.id))
    ]
    reply = await llm.complete(CONSOLIDATE_SYSTEM, consolidate_prompt(topic, rows))
    data = parse_json_object(reply)
    theses: list[Thesis] = []
    used: set[str] = set()
    for draft in data.get("theses", []):
        if not isinstance(draft, dict):
            continue
        # each call belongs to at most one thesis: the first that claims it
        draft = {**draft, "call_ids": [i for i in draft.get("call_ids", []) if i not in used]}
        thesis = derive(draft, topic, by_id, today)
        if thesis is None:
            continue
        used.update(thesis.call_ids)
        theses.append(thesis)
    return theses


def _dedupe_ids(theses: list[Thesis]) -> list[Thesis]:
    seen: Counter[str] = Counter()
    out: list[Thesis] = []
    for t in theses:
        seen[t.id] += 1
        out.append(t if seen[t.id] == 1 else t.model_copy(update={"id": f"{t.id}-{seen[t.id]}"}))
    return out


async def consolidate(
    extractions: list[VideoExtraction],
    *,
    llm: JsonLLM,
    today: date,
    concurrency: int = 3,
    on_progress: Callable[[str], None] = lambda _m: None,
    failed: dict[str, str] | None = None,
) -> list[Thesis]:
    """Theses for every topic. A topic whose LLM call fails is reported in ``failed`` and
    contributes no theses; the others still finish."""
    by_topic: dict[str, list[Call]] = defaultdict(list)
    for call in thesis_calls(extractions):
        by_topic[call.topic].append(call)
    gate = asyncio.Semaphore(max(1, concurrency))

    async def one(topic: str) -> list[Thesis]:
        async with gate:
            try:
                found = await consolidate_topic(topic, by_topic[topic], llm=llm, today=today)
            except Exception as exc:
                on_progress(f"{topic}: ERROR {type(exc).__name__}: {exc}")
                if failed is not None:
                    failed[topic] = f"{type(exc).__name__}: {exc}"
                return []
            on_progress(f"{topic}: {len(by_topic[topic])} calls → {len(found)} theses")
            return found

    groups = await asyncio.gather(*(one(t) for t in sorted(by_topic)))
    theses = [t for group in groups for t in group]
    theses.sort(key=lambda t: (-t.episodes, t.first_seen, t.id))
    return _dedupe_ids(theses)
