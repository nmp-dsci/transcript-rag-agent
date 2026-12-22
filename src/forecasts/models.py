"""Records for the forecast ledger (plan: .lavish/s29_milkshakes-forecast-ledger-plan.html).

A *call* is one dated thing the host said he expects, pulled from one chunk with a verbatim
quote. A *thesis* is a group of calls on the same idea across episodes. Everything here is
plain data so every stage can be re-run from the committed files under ``forecasts/<source>/``.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Topic = Literal[
    "usd",
    "rates-bonds",
    "fed-central-banks",
    "inflation-deflation",
    "gold-silver",
    "equities",
    "us-fiscal-debt",
    "geopolitics",
    "de-dollarization",
    "stablecoins-crypto",
    "fx-em-asia",
    "energy-commodities",
    "banking-credit",
    "portfolio-process",
    "other",
]
TOPICS: tuple[str, ...] = Topic.__args__  # type: ignore[attr-defined]

Kind = Literal["prediction", "expectation", "thesis", "warning", "positioning"]
Horizon = Literal["tactical", "cyclical", "structural"]
Direction = Literal["up", "down", "higher-for-longer", "lower-for-longer", "event", "n/a"]
Conviction = Literal["high", "medium", "low"]
# "reported" is him relaying someone else's view: rotation-tracker's field (plan D6).
Speaker = Literal["host", "reported", "guest", "unclear"]
Stance = Literal["asserts", "restates", "strengthens", "softens", "reverses", "says-played-out"]
Status = Literal["open", "playing-out", "realised", "failed", "abandoned", "untestable"]
STATUSES: tuple[str, ...] = Status.__args__  # type: ignore[attr-defined]


def _lenient_date(value: object) -> object:
    """ "2025", "2025-06" and "" all come back from the model; keep the end of the period."""
    if value in (None, "", "null"):
        return None
    if isinstance(value, str):
        text = value.strip()
        if len(text) == 4 and text.isdigit():
            return f"{text}-12-31"
        if len(text) == 7 and text[4] == "-":
            year, month = int(text[:4]), int(text[5:])
            first_of_next = date(year + (month == 12), month % 12 + 1, 1)
            return date.fromordinal(first_of_next.toordinal() - 1).isoformat()
    return value


class SamplingPolicy(BaseModel):
    """Plan D1: ``per_month`` main episodes per calendar month, picked by a seeded hash."""

    per_month: int = 2
    seed: str = "milkshakes-2026"
    min_seconds: int = 300


class SourceVideo(BaseModel):
    video_id: str
    title: str | None = None
    upload_date: date | None = None
    duration_seconds: int | None = None
    included: bool = False
    reason: str = ""


class Source(BaseModel):
    slug: str
    channel: str
    channel_id: str | None = None
    policy: SamplingPolicy = Field(default_factory=SamplingPolicy)
    census_at: datetime
    videos: list[SourceVideo] = Field(default_factory=list)

    def included(self) -> list[SourceVideo]:
        return sorted(
            (v for v in self.videos if v.included),
            key=lambda v: (v.upload_date or date.min, v.video_id),
        )


class ChunkText(BaseModel):
    chunk_index: int
    text: str
    start_seconds: float | None = None
    end_seconds: float | None = None


class RawCall(BaseModel):
    """One call exactly as the extractor must return it (the JSON contract in plan §03)."""

    model_config = ConfigDict(extra="ignore")

    chunk_index: int
    quote: str
    statement: str
    kind: Kind
    topic: Topic
    subject: str
    direction: Direction = "n/a"
    horizon: Horizon
    horizon_text: str | None = None
    due_by: date | None = None
    condition: str | None = None
    conviction: Conviction = "medium"
    speaker: Speaker = "unclear"
    falsifiable: bool = True
    would_confirm: str = ""
    would_refute: str = ""

    @field_validator("quote", "statement", "subject")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value.strip()

    @field_validator("due_by", mode="before")
    @classmethod
    def _lenient_due(cls, value: object) -> object:
        return _lenient_date(value)


class Call(RawCall):
    id: str
    video_id: str
    upload_date: date
    chunk_id: str
    start_seconds: float | None = None


class DroppedCall(BaseModel):
    reason: str
    raw: dict[str, object]


class TopicShare(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic: Topic
    share: float


class VideoExtraction(BaseModel):
    video_id: str
    upload_date: date
    title: str | None = None
    model: str
    prompt_version: str
    extracted_at: datetime
    topics: list[TopicShare] = Field(default_factory=list)
    calls: list[Call] = Field(default_factory=list)
    dropped: list[DroppedCall] = Field(default_factory=list)
    error: str | None = None


class TrajectoryPoint(BaseModel):
    date: date
    call_id: str
    stance: Stance


class Thesis(BaseModel):
    id: str
    title: str
    topic: Topic
    subject: str
    summary: str
    call_ids: list[str]
    # Derived from the calls, never taken from the model (plan §03).
    first_seen: date
    last_seen: date
    episodes: int
    horizon: Horizon
    due_by: date | None = None
    falsifiable: bool = True
    would_confirm: str = ""
    would_refute: str = ""
    trajectory: list[TrajectoryPoint] = Field(default_factory=list)
    proposed_status: Status = "open"
    self_reported: bool = False
    overdue: bool = False


class Mark(BaseModel):
    thesis_id: str
    status: Status
    note: str = ""
    at: datetime


class ThesisEvidence(BaseModel):
    thesis_id: str
    series: str
    label: str
    unit: str = ""
    start_date: date
    start_value: float
    now_date: date
    now_value: float
    change: float
    change_pct: float | None = None
    points: list[tuple[date, float]] = Field(default_factory=list)
    fingerprint: str = ""


TestKind = Literal["level", "move", "none"]
Verdict = Literal["hit", "missed", "pending", "untested"]


class MarketTest(BaseModel):
    """What would settle a thesis on its market series (plan O1). Proposed by the LLM, applied
    by code: the model never sees prices after the thesis was first seen."""

    model_config = ConfigDict(extra="ignore")

    thesis_id: str
    kind: TestKind = "none"
    direction: Literal["up", "down"] = "up"
    # "reach": he says the level/move will happen. "avoid": he says it will NOT (no crash,
    # no lasting decline); then reaching the target is the miss.
    expect: Literal["reach", "avoid"] = "reach"
    level: float | None = None  # kind=level, in the series' own units
    move_pct: float | None = None  # kind=move, positive percent from the first-seen value
    by: date | None = None
    reason: str = ""
    fingerprint: str = ""

    @field_validator("by", mode="before")
    @classmethod
    def _lenient_by(cls, value: object) -> object:
        return _lenient_date(value)

    @field_validator("move_pct", mode="after")
    @classmethod
    def _percent_not_fraction(cls, value: float | None) -> float | None:
        # 0.15 means 15%: models sometimes answer with a fraction despite the contract.
        if value is not None and 0 < abs(value) < 1:
            return abs(value) * 100
        return abs(value) if value is not None else None


class Resolution(BaseModel):
    """The market path since a thesis was first seen, and the test applied to it."""

    thesis_id: str
    series: str
    test: MarketTest
    verdict: Verdict
    start_value: float
    target: float | None = None
    window_end: date
    deadline: date | None = None
    peak_value: float
    peak_date: date
    trough_value: float
    trough_date: date
    hit_date: date | None = None
    reversed_on: date | None = None
    progress: float | None = None  # best fraction of the way from start to target, 0..1
    note: str = ""


def chunk_id(video_id: str, chunk_index: int) -> str:
    return f"chunk:{video_id}:{chunk_index}"
