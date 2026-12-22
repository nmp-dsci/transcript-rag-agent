"""Synthetic fixtures for the forecast ledger. No real transcripts (AGENTS.md: licensing)."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest

from src.forecasts.models import ChunkText, SourceVideo


class FakeLLM:
    """Returns queued replies in order; records every prompt it was given."""

    def __init__(self, *replies: str, model: str = "fake-model") -> None:
        self.replies = list(replies)
        self.model = model
        self.prompts: list[tuple[str, str]] = []

    async def complete(self, system: str, prompt: str) -> str:
        self.prompts.append((system, prompt))
        if not self.replies:
            raise AssertionError("FakeLLM ran out of replies")
        return self.replies.pop(0)


@pytest.fixture
def chunks() -> list[ChunkText]:
    return [
        ChunkText(
            chunk_index=0,
            start_seconds=0.0,
            text="Welcome back to the show. Today we talk about the dollar and rates.",
        ),
        ChunkText(
            chunk_index=1,
            start_seconds=60.0,
            text="I think the dollar is going to break out to the upside of its band "
            "before the end of next year and that will hurt emerging markets.",
        ),
        ChunkText(
            chunk_index=2,
            start_seconds=120.0,
            text="Long rates are going to stay structurally higher than anything we saw "
            "in the twenty tens, even if the Fed cuts.",
        ),
    ]


@pytest.fixture
def video() -> SourceVideo:
    return SourceVideo(
        video_id="vid00000001",
        title="Test episode",
        upload_date=date(2024, 3, 9),
        duration_seconds=1800,
        included=True,
    )


def raw_call(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "chunk_index": 1,
        "quote": "the dollar is going to break out to the upside of its band",
        "statement": "The DXY breaks above its trading band by end of next year.",
        "kind": "prediction",
        "topic": "usd",
        "subject": "DXY dollar index",
        "direction": "up",
        "horizon": "cyclical",
        "horizon_text": "before the end of next year",
        "due_by": "2025-12-31",
        "condition": None,
        "conviction": "high",
        "speaker": "host",
        "falsifiable": True,
        "would_confirm": "DXY closes above the band top",
        "would_refute": "DXY falls below the band bottom",
    }
    base.update(overrides)
    return base


def reply(calls: list[dict[str, Any]], topics: list[dict[str, Any]] | None = None) -> str:
    return (
        "```json\n"
        + json.dumps({"topics": topics or [{"topic": "usd", "share": 1}], "calls": calls})
        + "\n```"
    )
