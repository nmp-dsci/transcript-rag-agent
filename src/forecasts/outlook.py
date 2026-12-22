"""``outlook.md``: the open theses as a what-to-watch brief (plan V4). Every [thesis-id] the
model cites must exist; unknown cites are listed at the end rather than silently kept."""

from __future__ import annotations

import re
from datetime import date

from src.forecasts.llm import JsonLLM
from src.forecasts.models import Mark, Resolution, Thesis, ThesisEvidence
from src.forecasts.resolve import effective_status
from src.forecasts.prompts import OUTLOOK_SYSTEM, OUTLOOK_VERSION, outlook_prompt

_CITE = re.compile(r"\[([a-z0-9-]+/[a-z0-9-]+)\]")


def _path_text(res: Resolution | None) -> str:
    if res is None:
        return ""
    text = (
        f" | path since first seen: low {res.trough_value:g} ({res.trough_date}), "
        f"high {res.peak_value:g} ({res.peak_date})"
    )
    if res.target is None or res.verdict == "untested":
        return text
    by = f" by {res.deadline}" if res.deadline else ""
    if res.test.expect == "avoid":
        side = "below" if res.test.direction == "up" else "above"
        outcome = {
            "hit": "held",
            "missed": f"broke on {res.hit_date}",
            "pending": "holding so far",
        }[res.verdict]
        return f"{text} | test: avoid: stays {side} {res.target:g}{by} → {outcome}"
    text += f" | test: reach {res.target:g}{by} → {res.verdict}"
    text += f" on {res.hit_date}" if res.hit_date else ""
    if res.verdict == "pending" and res.progress is not None:
        text += f" ({res.progress:.0%} of the way)"
    return text


def outlook_rows(
    theses: list[Thesis],
    marks: dict[str, Mark],
    evidence: dict[str, ThesisEvidence],
    resolutions: dict[str, Resolution] | None = None,
) -> list[str]:
    resolutions = resolutions or {}
    rows = []
    for t in theses:
        current, source = effective_status(t, marks.get(t.id), resolutions.get(t.id))
        status = f"{current} ({source})"
        if t.self_reported and t.id not in marks:
            status += " (self-reported)"
        ev = evidence.get(t.id)
        market = (
            f"{ev.label}: {ev.start_value:g} on {ev.start_date} → {ev.now_value:g} on {ev.now_date}"
            if ev
            else "no market series"
        )
        rows.append(
            f"[{t.id}] status={status} | {t.title} | first {t.first_seen} | last {t.last_seen} | "
            f"{t.episodes} episodes | {t.horizon} | due {t.due_by or '-'} | confirm: "
            f"{t.would_confirm} | refute: {t.would_refute} | market: {market}"
            f"{_path_text(resolutions.get(t.id))} | {t.summary}"
        )
    return rows


def check_cites(text: str, theses: list[Thesis]) -> list[str]:
    known = {t.id for t in theses}
    return sorted({c for c in _CITE.findall(text) if c not in known})


async def write_outlook(
    theses: list[Thesis],
    marks: dict[str, Mark],
    evidence: dict[str, ThesisEvidence],
    *,
    llm: JsonLLM,
    today: date,
    min_episodes: int = 2,
    resolutions: dict[str, Resolution] | None = None,
) -> str:
    chosen = [t for t in theses if t.episodes >= min_episodes] or theses
    rows = outlook_rows(chosen, marks, evidence, resolutions)
    body = await llm.complete(OUTLOOK_SYSTEM, outlook_prompt(today.isoformat(), rows))
    unknown = check_cites(body, theses)
    footer = f"\n\n---\n_{OUTLOOK_VERSION} · {llm.model} · {today} · {len(chosen)} theses in._"
    if unknown:
        footer += "\n\n_Unresolved cites: " + ", ".join(unknown) + "_"
    header = (
        "# Outlook brief\n\n_Generated from the forecast ledger. It records what he said and "
        "what the market did; it is not investment advice._\n\n"
    )
    return header + body.strip() + footer + "\n"
