"""One LLM call per sampled video → verified calls + topic shares (plan V1/V2).

Results are written per video as they finish, keyed on the prompt version, so a killed run
resumes where it stopped and a re-run with the same prompt makes no LLM calls.
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime

from src.forecasts.corpus_client import CorpusClient
from src.forecasts.llm import JsonLLM, parse_json_object
from src.forecasts.models import ChunkText, SourceVideo, TopicShare, VideoExtraction
from src.forecasts.prompts import EXTRACT_SYSTEM, EXTRACT_VERSION, extract_prompt
from src.forecasts.store import ForecastStore
from src.forecasts.verify import verify_calls

PROMPT_VERSION = EXTRACT_VERSION


def _stamp(seconds: float | None) -> str:
    total = int(seconds or 0)
    return f"{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _topics(raw: object) -> list[TopicShare]:
    shares: list[TopicShare] = []
    for item in raw if isinstance(raw, list) else []:
        try:
            shares.append(TopicShare.model_validate(item))
        except Exception:
            continue
    total = sum(max(0.0, s.share) for s in shares)
    if total <= 0:
        return []
    return [TopicShare(topic=s.topic, share=round(max(0.0, s.share) / total, 4)) for s in shares]


async def extract_video(
    video: SourceVideo,
    chunks: list[ChunkText],
    *,
    llm: JsonLLM,
    prompt_version: str = PROMPT_VERSION,
) -> VideoExtraction:
    assert video.upload_date is not None, "census dates every included video"
    base = VideoExtraction(
        video_id=video.video_id,
        upload_date=video.upload_date,
        title=video.title,
        model=llm.model,
        prompt_version=prompt_version,
        extracted_at=datetime.now(UTC),
    )
    if not chunks:
        return base.model_copy(update={"error": "no chunks in the corpus"})
    prompt = extract_prompt(
        video.title,
        video.upload_date.isoformat(),
        [(c.chunk_index, _stamp(c.start_seconds), c.text) for c in chunks],
    )
    last_error = ""
    for _attempt in range(2):  # one bounded retry on unparseable JSON (plan §04)
        reply = await llm.complete(EXTRACT_SYSTEM, prompt)
        try:
            data = parse_json_object(reply)
        except ValueError as exc:
            last_error = f"invalid JSON: {exc}"
            continue
        raw_calls = [c for c in data.get("calls", []) if isinstance(c, dict)]
        calls, dropped = verify_calls(video.video_id, video.upload_date, raw_calls, chunks)
        return base.model_copy(
            update={"topics": _topics(data.get("topics")), "calls": calls, "dropped": dropped}
        )
    return base.model_copy(update={"error": last_error})


def pilot_ids(videos: list[SourceVideo], n: int) -> list[str]:
    """``n`` videos spread evenly over the years present (plan V1: about three a year)."""
    by_year: dict[int, list[SourceVideo]] = defaultdict(list)
    for v in videos:
        if v.upload_date:
            by_year[v.upload_date.year].append(v)
    years = sorted(by_year)
    picked: list[str] = []
    round_ = 0
    while len(picked) < n and any(round_ < len(by_year[y]) for y in years):
        for year in years:
            group = by_year[year]
            if round_ < len(group) and len(picked) < n:
                # spread inside the year too: take from evenly spaced positions
                step = max(1, len(group) // 3)
                picked.append(group[(round_ * step) % len(group)].video_id)
        round_ += 1
    return list(dict.fromkeys(picked))


async def extract_many(
    videos: list[SourceVideo],
    *,
    corpus: CorpusClient,
    llm: JsonLLM,
    store: ForecastStore,
    refresh: bool = False,
    concurrency: int = 4,
    on_progress: Callable[[str], None] = lambda _m: None,
) -> list[VideoExtraction]:
    gate = asyncio.Semaphore(max(1, concurrency))
    results: list[VideoExtraction] = []
    run = datetime.now(UTC).strftime("extract-%Y%m%dT%H%M%SZ")

    async def one(video: SourceVideo) -> None:
        cached = store.read_extraction(video.video_id)
        if (
            cached
            and not refresh
            and not cached.error
            and cached.prompt_version == PROMPT_VERSION
            and cached.model == llm.model
        ):
            results.append(cached)
            return
        async with gate:
            started = time.monotonic()
            try:
                chunks = await asyncio.to_thread(corpus.chunks, video.video_id)
                result = await extract_video(video, chunks, llm=llm)
            except Exception as exc:
                result = VideoExtraction(
                    video_id=video.video_id,
                    upload_date=video.upload_date or datetime.now(UTC).date(),
                    title=video.title,
                    model=llm.model,
                    prompt_version=PROMPT_VERSION,
                    extracted_at=datetime.now(UTC),
                    error=f"{type(exc).__name__}: {exc}",
                )
            store.write_extraction(result)
            store.log_event(
                run,
                {
                    "video_id": video.video_id,
                    "model": llm.model,
                    "seconds": round(time.monotonic() - started, 1),
                    "calls": len(result.calls),
                    "dropped": len(result.dropped),
                    "error": result.error,
                },
            )
            results.append(result)
            on_progress(
                f"[{len(results)}/{len(videos)}] {video.video_id} {video.upload_date}: "
                f"{len(result.calls)} calls, {len(result.dropped)} dropped"
                + (f" — ERROR {result.error}" if result.error else "")
            )

    await asyncio.gather(*(one(v) for v in videos))
    return sorted(results, key=lambda x: (x.upload_date, x.video_id))
