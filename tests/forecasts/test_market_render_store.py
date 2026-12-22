from __future__ import annotations

import asyncio
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from src.forecasts.ingest import backfill
from src.forecasts.market import build_evidence, load_series_map, match_rule
from src.forecasts.models import (
    Mark,
    SamplingPolicy,
    Source,
    SourceVideo,
    Thesis,
    TopicShare,
    VideoExtraction,
)
from src.forecasts.outlook import check_cites, write_outlook
from src.forecasts.render import render_ledger
from src.forecasts.store import ForecastStore
from src.forecasts.timeline import topic_matrix

from .conftest import FakeLLM


def _thesis(tid: str, subject: str, first: date = date(2024, 1, 1)) -> Thesis:
    return Thesis(
        id=tid,
        title=subject,
        topic="usd",
        subject=subject,
        summary="s",
        call_ids=[],
        first_seen=first,
        last_seen=first,
        episodes=2,
        horizon="structural",
    )


class _Reader:
    def __init__(self) -> None:
        self.asked: list[str] = []

    def series(self, key: str, start: date) -> list[tuple[date, float]]:
        self.asked.append(key)
        return [(start + timedelta(days=d), 4.0 + d / 100) for d in range(0, 300, 7)]


def test_series_map_covers_core_subjects() -> None:
    mapping = load_series_map(Path("forecasts/series.yaml"))
    assert match_rule(_thesis("a/1", "US 10-year Treasury yield"), mapping).series == "fred:DGS10"
    assert match_rule(_thesis("a/2", "DXY dollar index"), mapping).series == "yahoo:DX-Y.NYB"
    assert match_rule(_thesis("a/3", "gold price"), mapping).series == "yahoo:GLD"
    assert match_rule(_thesis("a/4", "BRICS reserve currency"), mapping).series == "none"


def test_build_evidence_start_now_and_unmapped() -> None:
    mapping = load_series_map(Path("forecasts/series.yaml"))
    reader = _Reader()
    evidence, unmapped = build_evidence(
        [_thesis("a/1", "long rates"), _thesis("a/2", "BRICS"), _thesis("a/3", "the vibe")],
        mapping,
        reader,
        today=date(2024, 6, 1),
    )
    ev = evidence["a/1"]
    assert ev.series == "fred:DGS10" and ev.start_value == 4.0 and ev.now_date <= date(2024, 6, 1)
    assert ev.change > 0 and set(unmapped) == {"a/2", "a/3"}


def test_market_reader_is_select_only() -> None:
    text = Path("src/forecasts/market.py").read_text()
    assert not re.search(r"\b(INSERT|UPDATE|DELETE|CREATE|DROP|ALTER)\b", text)


def test_forecasts_never_touches_chroma_directly() -> None:
    for path in Path("src/forecasts").glob("*.py"):
        text = path.read_text()
        assert "chromadb" not in text and "src.rag.storage" not in text, path
        assert "from src.api" not in text and "import src.api" not in text, path


def test_last_mark_wins(tmp_path: Path) -> None:
    store = ForecastStore(tmp_path)
    store.append_mark(Mark(thesis_id="t", status="open", at=datetime.now(UTC)))
    store.append_mark(Mark(thesis_id="t", status="realised", note="yes", at=datetime.now(UTC)))
    assert store.marks()["t"].status == "realised"


def _x(day: date, shares: dict[str, float]) -> VideoExtraction:
    return VideoExtraction(
        video_id=f"v{day}",
        upload_date=day,
        model="m",
        prompt_version="p",
        extracted_at=datetime.now(UTC),
        topics=[TopicShare(topic=t, share=s) for t, s in shares.items()],
    )


def test_topic_matrix_means_per_quarter() -> None:
    m = topic_matrix(
        [_x(date(2024, 1, 5), {"usd": 1.0}), _x(date(2024, 2, 5), {"usd": 0.5, "gold-silver": 0.5})]
    )
    assert m["2024-Q1"]["usd"] == 0.75 and abs(sum(m["2024-Q1"].values()) - 1) < 1e-6


def test_render_is_offline_and_has_sections() -> None:
    source = Source(
        slug="s",
        channel="@c",
        policy=SamplingPolicy(),
        census_at=datetime.now(UTC),
        videos=[SourceVideo(video_id="v1", upload_date=date(2024, 1, 5), included=True)],
    )
    html = render_ledger(
        source,
        [_x(date(2024, 1, 5), {"usd": 1.0})],
        [_thesis("usd/a", "<b>dollar</b>")],
        {},
        {},
        today=date(2025, 1, 1),
    )
    for anchor in ('id="coverage"', 'id="topics"', 'id="theses"', 'id="calls"'):
        assert anchor in html
    assert "<b>dollar</b>" not in html  # escaped
    external = set(re.findall(r'(?:src|href)="(https?://[^"/]+)', html))
    assert external <= {"https://www.youtube.com"}


def test_backfill_enqueues_only_missing() -> None:
    class Corpus:
        def __init__(self) -> None:
            self.enqueued: list[str] = []

        def videos(self) -> list[dict[str, object]]:
            return [{"video_id": "a", "chunk_count": 5}]

        def enqueue_video(self, video_id: str) -> str:
            self.enqueued.append(video_id)
            return f"job-{video_id}"

        def jobs(self) -> list[dict[str, object]]:
            return [
                {"id": "job-b", "status": "done"},
                {"id": "job-c", "status": "error", "error": "boom"},
            ]

    source = Source(
        slug="s",
        channel="@c",
        census_at=datetime.now(UTC),
        videos=[
            SourceVideo(video_id=v, upload_date=date(2024, 1, i + 1), included=True)
            for i, v in enumerate("abc")
        ],
    )
    corpus = Corpus()
    report = backfill(source, corpus, sleep=lambda _s: None)  # type: ignore[arg-type]
    assert corpus.enqueued == ["b", "c"] and report.already == ["a"]
    assert report.done == ["b"] and report.failed == {"c": "boom"}


def test_outlook_flags_unknown_cites() -> None:
    theses = [_thesis("usd/a", "dollar")]
    assert check_cites("see [usd/a] and [rates-bonds/ghost]", theses) == ["rates-bonds/ghost"]
    text = asyncio.run(
        write_outlook(theses, {}, {}, llm=FakeLLM("## x\n[usd/a] [usd/zz]"), today=date(2025, 1, 1))
    )
    assert "Unresolved cites: usd/zz" in text and "not investment advice" in text


def test_render_leads_with_core_views_and_folds_the_rest() -> None:
    source = Source(
        slug="s",
        channel="@c",
        policy=SamplingPolicy(),
        census_at=datetime.now(UTC),
        videos=[SourceVideo(video_id="v1", upload_date=date(2024, 1, 5), included=True)],
    )
    core = _thesis("usd/core", "dollar up").model_copy(update={"episodes": 6})
    once = _thesis("usd/once", "a one-off").model_copy(update={"episodes": 1})
    html = render_ledger(source, [], [core, once], {}, {}, today=date(2025, 1, 1))
    assert 'id="core"' in html and html.index('href="#usd/core"') < html.index("Other theses")
    assert html.index('id="usd/once"') > html.index('<details class="mentions">')
