from __future__ import annotations

import asyncio
from datetime import date

from src.forecasts.corpus_client import CorpusError
from src.forecasts.extract import extract_many, extract_video, pilot_ids
from src.forecasts.models import ChunkText, SourceVideo
from src.forecasts.store import ForecastStore
from src.forecasts.verify import normalise, verify_calls

from .conftest import FakeLLM, raw_call, reply


def test_normalise_ignores_case_punctuation_and_quotes() -> None:
    assert normalise("It’s GOING—higher, “soon”!") == normalise("it's going higher soon")


def test_verified_quote_kept_with_deep_link(chunks: list[ChunkText]) -> None:
    calls, dropped = verify_calls("v", date(2024, 1, 1), [raw_call()], chunks)
    assert not dropped and calls[0].chunk_id == "chunk:v:1" and calls[0].start_seconds == 60.0
    assert calls[0].id == "v#1"


def test_paraphrased_quote_dropped(chunks: list[ChunkText]) -> None:
    calls, dropped = verify_calls(
        "v",
        date(2024, 1, 1),
        [raw_call(quote="the dollar will surely rally hard next year")],
        chunks,
    )
    assert not calls and dropped[0].reason == "quote not in transcript"


def test_quote_in_other_chunk_is_repointed(chunks: list[ChunkText]) -> None:
    calls, _ = verify_calls(
        "v",
        date(2024, 1, 1),
        [raw_call(chunk_index=0, quote="Long rates are going to stay structurally higher")],
        chunks,
    )
    assert calls[0].chunk_index == 2


def test_quote_spanning_into_next_chunk(chunks: list[ChunkText]) -> None:
    quote = "that will hurt emerging markets. Long rates are going to stay"
    calls, dropped = verify_calls("v", date(2024, 1, 1), [raw_call(quote=quote)], chunks)
    assert calls and not dropped


def test_schema_violation_dropped_with_reason(chunks: list[ChunkText]) -> None:
    _, dropped = verify_calls("v", date(2024, 1, 1), [raw_call(kind="vibes")], chunks)
    assert dropped[0].reason.startswith("schema")


def test_lenient_due_by(chunks: list[ChunkText]) -> None:
    calls, _ = verify_calls("v", date(2024, 1, 1), [raw_call(due_by="2025-02")], chunks)
    assert calls[0].due_by == date(2025, 2, 28)


def test_extract_video_parses_fenced_json(video: SourceVideo, chunks: list[ChunkText]) -> None:
    llm = FakeLLM(
        reply([raw_call()], [{"topic": "usd", "share": 3}, {"topic": "gold-silver", "share": 1}])
    )
    result = asyncio.run(extract_video(video, chunks, llm=llm))
    assert len(result.calls) == 1 and result.error is None
    assert {t.topic: t.share for t in result.topics} == {"usd": 0.75, "gold-silver": 0.25}
    assert "[c1 @ 0:01:00]" in llm.prompts[0][1]


def test_invalid_json_retries_once_then_errors(video: SourceVideo, chunks: list[ChunkText]) -> None:
    result = asyncio.run(extract_video(video, chunks, llm=FakeLLM("nope", "still nope")))
    assert result.error and result.error.startswith("invalid JSON")
    ok = asyncio.run(extract_video(video, chunks, llm=FakeLLM("nope", reply([raw_call()]))))
    assert ok.error is None and len(ok.calls) == 1


class _Corpus:
    def __init__(self, chunks: list[ChunkText]) -> None:
        self._chunks = chunks
        self.calls = 0

    def chunks(self, video_id: str) -> list[ChunkText]:
        self.calls += 1
        return self._chunks


def test_extract_many_caches_by_prompt_version(
    tmp_path, video: SourceVideo, chunks: list[ChunkText]
) -> None:
    store = ForecastStore(tmp_path)
    corpus = _Corpus(chunks)
    llm = FakeLLM(reply([raw_call()]))
    asyncio.run(extract_many([video], corpus=corpus, llm=llm, store=store))  # type: ignore[arg-type]
    again = asyncio.run(extract_many([video], corpus=corpus, llm=FakeLLM(), store=store))  # type: ignore[arg-type]
    assert corpus.calls == 1 and len(again[0].calls) == 1


def test_pilot_spreads_over_years() -> None:
    vids = [
        SourceVideo(video_id=f"{y}-{m}", upload_date=date(y, m, 1), included=True)
        for y in (2023, 2024, 2025, 2026)
        for m in range(1, 13)
    ]
    picked = pilot_ids(vids, 12)
    assert len(picked) == 12
    assert {int(p[:4]) for p in picked} == {2023, 2024, 2025, 2026}


def test_quote_spanning_an_overlap_is_found() -> None:
    chunks = [
        ChunkText(chunk_index=0, text="the dollar will break out and then the squeeze begins"),
        ChunkText(chunk_index=1, text="and then the squeeze begins for emerging markets"),
    ]
    quote = "will break out and then the squeeze begins for emerging"
    calls, dropped = verify_calls("v", date(2024, 1, 1), [raw_call(quote=quote)], chunks)
    assert calls and not dropped


def test_failed_chunk_fetch_is_recorded_per_video(
    tmp_path, video: SourceVideo, chunks: list[ChunkText]
) -> None:
    class Flaky(_Corpus):
        def chunks(self, video_id: str) -> list[ChunkText]:
            if video_id == "missing":
                raise CorpusError("HTTP 404")
            return self._chunks

    missing = video.model_copy(update={"video_id": "missing"})
    results = asyncio.run(
        extract_many(
            [missing, video],
            corpus=Flaky(chunks),  # type: ignore[arg-type]
            llm=FakeLLM(reply([raw_call()])),
            store=ForecastStore(tmp_path),
        )
    )
    errors = {x.video_id: x.error for x in results}
    assert errors == {"missing": "CorpusError: HTTP 404", video.video_id: None}
