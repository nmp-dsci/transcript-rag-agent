"""No-LLM check that every call's quote really is in the transcript (plan §03 ``verify``).

A quote survives if, after normalisation, it occurs in the chunk it cites, or across that chunk
and the next (chunks overlap by ~150 chars). A quote found in a different chunk is kept and
re-pointed there. Anything else is dropped with a reason, never silently.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Any

from pydantic import ValidationError

from src.forecasts.models import Call, ChunkText, DroppedCall, RawCall, chunk_id

MIN_QUOTE_CHARS = 20
_NON_WORD = re.compile(r"[^a-z0-9%$.]+")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return _NON_WORD.sub(" ", text).strip()


def _without_overlap(chunk: str, following: str) -> str:
    """``following`` minus the leading words it repeats from the end of ``chunk``."""
    head, tail = chunk.split(), following.split()
    for size in range(min(len(head), len(tail)), 0, -1):
        if head[-size:] == tail[:size]:
            return " ".join(tail[size:])
    return following


def _locate(quote: str, chunks: list[ChunkText], cited: int) -> int | None:
    by_index = {c.chunk_index: normalise(c.text) for c in chunks}
    order = ([cited] if cited in by_index else []) + [i for i in by_index if i != cited]
    # A whole-chunk match wins over one that spans into the next chunk.
    for index in order:
        if quote in by_index[index]:
            return index
    for index in order:
        following = by_index.get(index + 1, "")
        joins = (following, _without_overlap(by_index[index], following))
        if any(quote in f"{by_index[index]} {tail}" for tail in joins):
            return index
    return None


def verify_calls(
    video_id: str,
    upload_date: date,
    raw_calls: list[dict[str, Any]],
    chunks: list[ChunkText],
) -> tuple[list[Call], list[DroppedCall]]:
    kept: list[Call] = []
    dropped: list[DroppedCall] = []
    starts = {c.chunk_index: c.start_seconds for c in chunks}
    for raw in raw_calls:
        try:
            call = RawCall.model_validate(raw)
        except ValidationError as exc:
            first = exc.errors()[0]
            dropped.append(
                DroppedCall(reason=f"schema: {first['loc']} {first['msg']}", raw=dict(raw))
            )
            continue
        quote = normalise(call.quote)
        if len(quote) < MIN_QUOTE_CHARS:
            dropped.append(DroppedCall(reason="quote too short", raw=dict(raw)))
            continue
        found = _locate(quote, chunks, call.chunk_index)
        if found is None:
            dropped.append(DroppedCall(reason="quote not in transcript", raw=dict(raw)))
            continue
        kept.append(
            Call(
                **call.model_dump(exclude={"chunk_index"}),
                chunk_index=found,
                id=f"{video_id}#{len(kept) + 1}",
                video_id=video_id,
                upload_date=upload_date,
                chunk_id=chunk_id(video_id, found),
                start_seconds=starts.get(found),
            )
        )
    return kept, dropped
