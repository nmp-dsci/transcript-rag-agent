"""Market evidence per thesis, read-only from market-getdata's database (plan D3, V5).

Reads ``market.staging.series_values`` as ``market_ro`` (the consumer role market-getdata
publishes, nmp-central-ai registry P12) with plain SELECTs. Never fetches, never writes.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

import yaml

from src.forecasts.models import Thesis, ThesisEvidence

SERIES_MAP_PATH = Path("forecasts/series.yaml")


@dataclass(frozen=True)
class SeriesRule:
    match: tuple[str, ...]
    series: str
    label: str = ""
    unit: str = ""
    reason: str = ""


SeriesMap = list[SeriesRule]


def load_series_map(path: Path = SERIES_MAP_PATH) -> SeriesMap:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [
        SeriesRule(
            match=tuple(str(m).lower() for m in rule.get("match", [])),
            series=str(rule["series"]),
            label=str(rule.get("label", "")),
            unit=str(rule.get("unit", "")),
            reason=str(rule.get("reason", "")),
        )
        for rule in data.get("rules", [])
    ]


def _has_term(text: str, term: str) -> bool:
    """Whole-word match allowing a plural "s"; a trailing "*" allows any ending."""
    end = "" if term.endswith("*") else r"s?(?![a-z0-9])"
    return re.search(rf"(?<![a-z0-9]){re.escape(term.rstrip('*'))}{end}", text) is not None


def match_rule(thesis: Thesis, mapping: SeriesMap) -> SeriesRule | None:
    text = f"{thesis.subject} {thesis.title}".lower()
    for rule in mapping:
        if any(_has_term(text, term) for term in rule.match):
            return rule
    return None


def fingerprint(thesis: Thesis, series: str) -> str:
    """What a stored market entry was made for: the claim's title and its series."""
    return hashlib.sha256(f"{series}\n{thesis.title}".encode()).hexdigest()[:16]


def current_prints(theses: list[Thesis], mapping: SeriesMap) -> dict[str, str]:
    """The fingerprint a stored entry must carry to still belong to each thesis."""
    return {t.id: fingerprint(t, rule.series) for t in theses if (rule := match_rule(t, mapping))}


class SeriesReader(Protocol):
    def series(self, key: str, start: date) -> list[tuple[date, float]]: ...


class MarketReader:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def series(self, key: str, start: date) -> list[tuple[date, float]]:
        import psycopg

        with psycopg.connect(self.dsn) as conn:
            conn.read_only = True
            rows = conn.execute(
                "SELECT date, COALESCE(close, value) FROM staging.series_values "
                "WHERE series = %s AND date >= %s AND COALESCE(close, value) IS NOT NULL "
                "ORDER BY date",
                (key, start),
            ).fetchall()
        return [(r[0], float(r[1])) for r in rows]


def _weekly(points: list[tuple[date, float]], cap: int = 260) -> list[tuple[date, float]]:
    if len(points) <= cap:
        return points
    step = len(points) / cap
    picked = [points[int(i * step)] for i in range(cap)]
    return picked + [points[-1]] if picked[-1] != points[-1] else picked


def build_evidence(
    theses: list[Thesis], mapping: SeriesMap, reader: SeriesReader, *, today: date
) -> tuple[dict[str, ThesisEvidence], dict[str, str]]:
    evidence: dict[str, ThesisEvidence] = {}
    unmapped: dict[str, str] = {}
    cache: dict[tuple[str, date], list[tuple[date, float]]] = {}
    for thesis in theses:
        rule = match_rule(thesis, mapping)
        if rule is None:
            unmapped[thesis.id] = "no series matches the subject"
            continue
        if rule.series == "none":
            unmapped[thesis.id] = rule.reason or "no market series"
            continue
        key = (rule.series, thesis.first_seen)
        if key not in cache:
            cache[key] = reader.series(rule.series, thesis.first_seen)
        points = [p for p in cache[key] if p[0] <= today]
        if not points:
            unmapped[thesis.id] = f"{rule.series} has no data since {thesis.first_seen}"
            continue
        start, now = points[0], points[-1]
        change = now[1] - start[1]
        evidence[thesis.id] = ThesisEvidence(
            thesis_id=thesis.id,
            series=rule.series,
            label=rule.label,
            unit=rule.unit,
            start_date=start[0],
            start_value=start[1],
            now_date=now[0],
            now_value=now[1],
            change=round(change, 4),
            change_pct=round(100 * change / start[1], 2) if start[1] else None,
            points=_weekly(points),
            fingerprint=fingerprint(thesis, rule.series),
        )
    return evidence, unmapped
