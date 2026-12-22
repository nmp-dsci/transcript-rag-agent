from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from src.forecasts import cli, corpus_client, ingest, llm, market
from src.forecasts.market import build_evidence, load_series_map
from src.forecasts.models import ChunkText, MarketTest, Source, SourceVideo, Thesis
from src.forecasts.resolve import resolve
from src.forecasts.store import ForecastStore

from .conftest import raw_call, reply


class _LLM:
    fail_topic = ""

    def __init__(self, model: str, **_kw: object) -> None:
        self.model = model

    async def complete(self, system: str, prompt: str) -> str:
        if "Topic: " not in prompt:
            return reply([raw_call()])
        if self.fail_topic and f"Topic: {self.fail_topic}" in prompt:
            raise RuntimeError("boom")
        ids = sorted(set(re.findall(r"\w+#\d+", prompt)))
        return json.dumps({"theses": [{"key": "a", "call_ids": ids}]})


class _Corpus:
    def __init__(self, *_args: object) -> None:
        pass

    def videos(self) -> list[dict[str, object]]:
        return []

    def enqueue_video(self, video_id: str) -> str:
        return video_id

    def jobs(self) -> list[dict[str, object]]:
        return [{"id": "good", "status": "done"}, {"id": "bad", "status": "error"}]

    def chunks(self, video_id: str) -> list[ChunkText]:
        assert video_id == "good"
        return [ChunkText(chunk_index=1, text=raw_call()["quote"])]


def _source(*included: str) -> Source:
    return Source(
        slug="s",
        channel="@c",
        census_at=datetime.now(UTC),
        videos=[
            SourceVideo(video_id=v, upload_date=date(2024, 1, 1), included=True) for v in included
        ],
    )


def _run(root: Path, *argv: str) -> int:
    parser = argparse.ArgumentParser()
    cli.add_forecasts_parser(parser.add_subparsers())
    args = parser.parse_args(["forecasts", "--source", str(root), *argv])
    return cli.run_forecasts(args, None)  # type: ignore[arg-type]


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ForecastStore:
    monkeypatch.setattr(llm, "SdkJsonLLM", _LLM)
    monkeypatch.setattr(corpus_client, "CorpusClient", _Corpus)
    real = ingest.backfill
    monkeypatch.setattr(ingest, "backfill", lambda *a, **kw: real(*a, **kw, sleep=lambda _s: None))
    monkeypatch.setattr(cli, "_census", lambda *_a: 0)
    monkeypatch.delenv("MARKET_RO_DATABASE_URL", raising=False)
    return ForecastStore(tmp_path)


def test_update_carries_on_past_a_video_that_cannot_be_ingested(store: ForecastStore) -> None:
    store.write_source(_source("good", "bad"))
    assert _run(store.root, "ingest") == 1
    assert _run(store.root, "update") == 0
    assert [t.call_ids for t in store.read_theses()] == [["good#1"]]
    assert (store.root / "ledger.html").exists()


def test_consolidate_keeps_failed_topics_and_ignores_unsampled_videos(
    store: ForecastStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.write_source(_source("good"))
    assert _run(store.root, "extract") == 0
    extraction = store.read_extraction("good")
    assert extraction
    gold = extraction.calls[0].model_copy(update={"id": "good#2", "topic": "gold-silver"})
    store.write_extraction(extraction.model_copy(update={"calls": [*extraction.calls, gold]}))
    old = extraction.calls[0].model_copy(update={"id": "old#1", "video_id": "old"})
    store.write_extraction(extraction.model_copy(update={"video_id": "old", "calls": [old]}))
    assert _run(store.root, "consolidate") == 0
    before = {t.id: t.call_ids for t in store.read_theses()}
    assert before == {"usd/a": ["good#1"], "gold-silver/a": ["good#2"]}

    monkeypatch.setattr(_LLM, "fail_topic", "gold-silver")
    assert _run(store.root, "consolidate") == 1
    assert {t.id: t.call_ids for t in store.read_theses()} == before


@pytest.mark.parametrize("title", ["DXY to 110", "Gold to new highs"])
def test_render_drops_market_data_made_for_another_claim(store: ForecastStore, title: str) -> None:
    class Reader:
        def series(self, key: str, start: date) -> list[tuple[date, float]]:
            return [(date(2024, 1, 1), 100.0), (date(2024, 1, 2), 120.0)]

    old = Thesis(
        id="usd/a",
        title="DXY to 110",
        topic="usd",
        subject="",
        summary="s",
        call_ids=[],
        first_seen=date(2024, 1, 1),
        last_seen=date(2024, 1, 1),
        episodes=4,
        horizon="cyclical",
    )
    evidence, _ = build_evidence([old], load_series_map(), Reader(), today=date(2025, 1, 1))
    test = MarketTest(
        thesis_id=old.id, kind="level", level=110, fingerprint=evidence[old.id].fingerprint
    )
    store.write_source(_source("good"))
    store.write_evidence(evidence)
    store.write_resolutions(
        resolve([old], {old.id: test}, evidence, Reader(), today=date(2025, 1, 1))
    )
    store.write_theses([old.model_copy(update={"title": title})])

    assert _run(store.root, "render") == 0
    html = (store.root / "ledger.html").read_text(encoding="utf-8")
    assert ("realised · market" in html) == (title == old.title)
    assert ('<figure class="ev">' in html) == (title == old.title)


@pytest.mark.parametrize("problem", ["stale evidence", "no tests produced"])
def test_resolve_never_empties_stored_results(
    store: ForecastStore, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    class Reader:
        def __init__(self, *_args: object) -> None:
            pass

        def series(self, key: str, start: date) -> list[tuple[date, float]]:
            return [(date(2024, 1, 1), 100.0), (date(2024, 1, 2), 120.0)]

    class Broken(_LLM):
        async def complete(self, system: str, prompt: str) -> str:
            raise RuntimeError("boom")

    monkeypatch.setattr(market, "MarketReader", Reader)
    monkeypatch.setattr(llm, "SdkJsonLLM", Broken)
    monkeypatch.setenv("MARKET_RO_DATABASE_URL", "dsn")
    thesis = Thesis(
        id="usd/a",
        title="DXY to 110",
        topic="usd",
        subject="",
        summary="s",
        call_ids=[],
        first_seen=date(2024, 1, 1),
        last_seen=date(2024, 1, 1),
        episodes=4,
        horizon="cyclical",
    )
    evidence, _ = build_evidence([thesis], load_series_map(), Reader(), today=date(2025, 1, 1))
    if problem == "stale evidence":
        evidence = {k: v.model_copy(update={"fingerprint": ""}) for k, v in evidence.items()}
    test = MarketTest(thesis_id=thesis.id, kind="level", level=110)
    store.write_theses([thesis])
    store.write_evidence(evidence)
    store.write_tests({thesis.id: test})
    store.write_resolutions(
        resolve([thesis], {thesis.id: test}, evidence, Reader(), today=date(2025, 1, 1))
    )
    before = store.read_tests(), store.read_resolutions()

    assert _run(store.root, "resolve") != 0
    assert (store.read_tests(), store.read_resolutions()) == before
