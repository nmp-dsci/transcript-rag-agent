"""Path-aware resolution (s30 opportunity O1).

Two steps, kept apart on purpose:

1. ``propose_tests``: an LLM reads each thesis (title, summary, confirm/refute, due date) and the
   series it is compared to, and states what would settle it: a *level* in the series' own units
   (DXY 150, USD/JPY 200, 10-year 5%), a *move* in percent from the first-seen value (a 15%
   pullback), or *none*. It sees only the value on the day the thesis was first seen, never the
   path after, so it cannot grade with hindsight.
2. ``resolve``: code walks the full daily series from first seen to the deadline (or today) and
   records the peak, the trough, whether and when the target was hit, and how close it got.
   Comparing first-seen to today misses round trips; the path does not.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Callable
from datetime import date

from src.forecasts.llm import JsonLLM, parse_json_object
from src.forecasts.market import SeriesReader, fingerprint
from src.forecasts.models import (
    MarketTest,
    Mark,
    Resolution,
    Stance,
    Status,
    Thesis,
    ThesisEvidence,
    Verdict,
)

RESOLVE_VERSION = "resolve-v2"
BATCH = 30
_RENEWING: frozenset[Stance] = frozenset({"asserts", "restates", "strengthens"})

RESOLVE_SYSTEM = """You turn a macro commentator's theses into market tests. For each thesis \
you get its claim, what would confirm or refute it, its due date if any, and the ONE market \
series it is compared to, with that series' value on the day the thesis was first seen.

Return only JSON: {"tests": [{"thesis_id": str, "kind": "level"|"move"|"none", \
"direction": "up"|"down", "expect": "reach"|"avoid", "level": number|null, \
"move_pct": number|null, \
"by": "YYYY-MM-DD"|"YYYY-MM"|"YYYY"|null, "reason": str}]} with one entry per thesis, same ids.

- "level": the claim names a number in the series' own units (DXY to 150, USD/JPY 200, the \
10-year back to 5%). direction "up" means the series must reach at least the level, "down" at \
most.
- "move": the claim is a relative move of the series itself (a sharp pullback, a spike, a \
crash). Give move_pct as a positive percent from the first-seen value; use the claim's own size \
if stated, else: pullback/correction 10, sharp pullback 15, crash/bear market 20, spike in a \
volatility index 50, surge/breakout 10.
- "expect": "reach" when he says the level or move WILL happen; "avoid" when he says it will \
NOT happen (no crash, no lasting decline, rates cannot return to X). For "avoid", describe the \
outcome he rules out: "the US avoids a 50% bear market" is move, down, 50, expect avoid.
- move_pct is a percent number (15 means 15%), never a fraction.
- "none": the series cannot settle the claim (structural or political claims, a different \
instrument from the series, a target in other units you cannot express in the series' units, \
"stays elevated" with no level, conditional "if X then Y" claims, claims about what a level \
would cause rather than whether it is reached).
- Do not convert between instruments: gold $5,000 is not a GLD level. Use "none" and say why.
- "by": the claim's own deadline (due date, "by year end", "this summer"); null if none. The due \
date shown is the earliest one among the calls; use it only if the claim itself is time-bound.
- reason: one short line saying what you tested or why none.
You do not know what happened after the first-seen date. Do not guess outcomes."""


def test_rows(theses: list[Thesis], evidence: dict[str, ThesisEvidence]) -> list[str]:
    rows = []
    for t in theses:
        ev = evidence[t.id]
        rows.append(
            f"{t.id} | claim: {t.title}. {t.summary} | confirm: {t.would_confirm} | "
            f"refute: {t.would_refute} | horizon: {t.horizon} | due: {t.due_by or '-'} | "
            f"first seen {t.first_seen} | series: {ev.label} ({ev.series}, unit {ev.unit or '-'})"
            f" = {ev.start_value:g} on {ev.start_date}"
        )
    return rows


async def propose_tests(
    theses: list[Thesis],
    evidence: dict[str, ThesisEvidence],
    *,
    llm: JsonLLM,
    known: dict[str, MarketTest] | None = None,
    concurrency: int = 3,
    on_progress: Callable[[str], None] = lambda _m: None,
) -> dict[str, MarketTest]:
    """Tests for every thesis that has market evidence. A ``known`` test is reused only while
    the thesis title and series it was proposed for are unchanged."""
    prints = {t.id: fingerprint(t, evidence[t.id].series) for t in theses if t.id in evidence}
    tests = {
        tid: test for tid, test in (known or {}).items() if prints.get(tid) == test.fingerprint
    }
    todo = [t for t in theses if t.id in evidence and t.id not in tests]
    total = len(tests) + len(todo)
    batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
    gate = asyncio.Semaphore(max(1, concurrency))

    async def one(batch: list[Thesis]) -> None:
        async with gate:
            prompt = "Theses (one per line):\n\n" + "\n".join(test_rows(batch, evidence))
            try:
                data = parse_json_object(await llm.complete(RESOLVE_SYSTEM, prompt))
            except Exception as exc:  # a failed batch leaves its theses untested
                on_progress(f"tests batch failed: {type(exc).__name__}: {exc}")
                return
            wanted = {t.id for t in batch}
            for item in data.get("tests", []):
                if not isinstance(item, dict) or item.get("thesis_id") not in wanted:
                    continue
                try:
                    tid = item["thesis_id"]
                    tests[tid] = MarketTest.model_validate({**item, "fingerprint": prints[tid]})
                except Exception:
                    continue
            on_progress(f"tests: {len(tests)} of {total}")

    await asyncio.gather(*(one(b) for b in batches))
    return tests


def _deadline(thesis: Thesis, by: date | None) -> date | None:
    """``by``, renewed by its original span from each call that repeats the idea. A ``by``
    before he first said it is ignored."""
    if by is None or by < thesis.first_seen:
        return None
    span = by - thesis.first_seen
    return max([by, *(p.date + span for p in thesis.trajectory if p.stance in _RENEWING)])


def _covers(points: list[tuple[date, float]], deadline: date) -> bool:
    """Whether the series has been published through ``deadline``. A monthly series dates each
    print on the 1st, so the deadline month's print covers it."""
    monthly = len(points) > 1 and all(d.day == 1 for d, _ in points)
    return points[-1][0] >= (deadline.replace(day=1) if monthly else deadline)


def resolve_one(
    thesis: Thesis,
    test: MarketTest,
    series: str,
    points: list[tuple[date, float]],
    *,
    today: date,
) -> Resolution | None:
    """Apply ``test`` to the daily path from first seen; None when there is no data."""
    deadline = _deadline(thesis, test.by)
    reversed_on = max((p.date for p in thesis.trajectory if p.stance == "reverses"), default=None)
    window_end = min(deadline or today, reversed_on or today, today)
    path = [p for p in points if thesis.first_seen <= p[0] <= window_end]
    if not path:
        return None
    start = path[0][1]
    peak = max(path, key=lambda p: p[1])
    trough = min(path, key=lambda p: p[1])
    base = Resolution(
        thesis_id=thesis.id,
        series=series,
        test=test,
        verdict="untested",
        start_value=start,
        window_end=window_end,
        deadline=deadline,
        peak_value=peak[1],
        peak_date=peak[0],
        trough_value=trough[1],
        trough_date=trough[0],
        note=test.reason,
    )
    target: float | None = None
    if test.kind == "level" and test.level is not None:
        target = test.level
    elif test.kind == "move" and test.move_pct:
        sign = 1 if test.direction == "up" else -1
        target = start * (1 + sign * abs(test.move_pct) / 100)
    if target is None:
        return base
    up = test.direction == "up"
    if (up and start >= target) or (not up and start <= target):
        return base.model_copy(
            update={
                "target": target,
                "note": "target already met when first seen; the test does not discriminate",
            }
        )
    hit = next((d for d, v in path if (v >= target if up else v <= target)), None)
    best = peak[1] if up else trough[1]
    progress = max(0.0, min(1.0, (best - start) / (target - start)))
    if not hit and reversed_on and (deadline is None or reversed_on <= deadline):
        return base.model_copy(
            update={
                "target": target,
                "note": f"he reversed on {reversed_on} before the target was reached",
            }
        )
    deadline_passed = deadline is not None and deadline < today and _covers(points, deadline)
    verdict: Verdict
    if test.expect == "avoid":  # the target is the outcome he ruled out
        verdict = "missed" if hit else "hit" if deadline_passed else "pending"
    else:
        verdict = "hit" if hit else "missed" if deadline_passed else "pending"
    return base.model_copy(
        update={
            "verdict": verdict,
            "target": target,
            "hit_date": hit,
            "progress": round(progress, 3),
        }
    )


def resolve(
    theses: list[Thesis],
    tests: dict[str, MarketTest],
    evidence: dict[str, ThesisEvidence],
    reader: SeriesReader,
    *,
    today: date,
) -> dict[str, Resolution]:
    """One query per series (from its earliest first-seen date), then slice per thesis."""
    by_series: dict[str, list[Thesis]] = defaultdict(list)
    for t in theses:
        if t.id in tests and t.id in evidence:
            by_series[evidence[t.id].series].append(t)
    out: dict[str, Resolution] = {}
    for series, group in by_series.items():
        points = reader.series(series, min(t.first_seen for t in group))
        for t in group:
            res = resolve_one(t, tests[t.id], series, points, today=today)
            if res:
                out[t.id] = res
    return out


_VERDICT_STATUS: dict[str, Status] = {"hit": "realised", "missed": "failed"}


def effective_status(
    thesis: Thesis, mark: Mark | None, resolution: Resolution | None
) -> tuple[Status, str]:
    """(status, source): your mark wins, then a market verdict, then the proposal."""
    if mark:
        return mark.status, "marked"
    if resolution and resolution.verdict in _VERDICT_STATUS:
        return _VERDICT_STATUS[resolution.verdict], "market"
    return thesis.proposed_status, "proposed"
