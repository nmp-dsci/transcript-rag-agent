"""List a channel, date every video, and apply the sampling policy (plan D1).

Ids come from Supadata channel discovery (one credit for the whole list, cached). Dates and
durations come from yt-dlp, which is free: measured on 2026-12-21, a Supadata metadata lookup
costs one credit per video, so dating 260 videos would cost more than the 98 sampled
transcripts (plan A11). Dates already known from an earlier census are reused, so an update
only looks up new uploads.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Protocol

from src.forecasts.models import SamplingPolicy, Source, SourceVideo


@dataclass(frozen=True)
class VideoFacts:
    upload_date: date | None
    duration_seconds: int | None
    title: str | None


class DateSource(Protocol):
    def lookup(self, video_ids: list[str]) -> dict[str, VideoFacts]: ...


class YtDlpDates:
    """``uvx yt-dlp`` per video, eight at a time. uv is already required by the repo."""

    def __init__(self, concurrency: int = 8, timeout_s: int = 3600) -> None:
        self.concurrency = concurrency
        self.timeout_s = timeout_s

    def lookup(self, video_ids: list[str]) -> dict[str, VideoFacts]:
        if not video_ids:
            return {}
        # yt-dlp's -N parallelises fragments of one download, not videos, so run
        # ``concurrency`` processes over interleaved slices of the id list instead.
        slices = [video_ids[i :: self.concurrency] for i in range(self.concurrency)]
        facts: dict[str, VideoFacts] = {}
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            for part in pool.map(self._lookup_slice, [s for s in slices if s]):
                facts.update(part)
        return facts

    def _lookup_slice(self, video_ids: list[str]) -> dict[str, VideoFacts]:
        urls = "\n".join(f"https://www.youtube.com/watch?v={v}" for v in video_ids)
        proc = subprocess.run(
            [
                "uvx",
                "yt-dlp",
                "--skip-download",
                "--ignore-errors",
                "--no-warnings",
                "--print",
                "%(.{id,upload_date,duration,title})j",
                "-a",
                "-",
            ],
            input=urls,
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )
        facts: dict[str, VideoFacts] = {}
        for line in proc.stdout.splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            facts[str(row["id"])] = VideoFacts(
                upload_date=_ymd(row.get("upload_date")),
                duration_seconds=int(row["duration"]) if row.get("duration") else None,
                title=row.get("title"),
            )
        return facts


def _ymd(value: object) -> date | None:
    text = str(value or "")
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    return None


def _rank(seed: str, video_id: str) -> str:
    return hashlib.sha256(f"{seed}:{video_id}".encode()).hexdigest()


def sample(videos: Iterable[SourceVideo], policy: SamplingPolicy) -> list[SourceVideo]:
    """Mark ``included`` and a reason on every video. Pure.

    Within each month the eligible videos are ordered by ``sha256(seed:video_id)`` and the first
    ``per_month`` are taken, so raising ``per_month`` only ever adds videos.
    """
    months: dict[str, list[SourceVideo]] = defaultdict(list)
    out: list[SourceVideo] = []
    for video in videos:
        if video.upload_date is None:
            out.append(video.model_copy(update={"included": False, "reason": "no date"}))
        elif video.duration_seconds is not None and video.duration_seconds < policy.min_seconds:
            out.append(
                video.model_copy(
                    update={"included": False, "reason": f"short (<{policy.min_seconds}s)"}
                )
            )
        else:
            months[video.upload_date.strftime("%Y-%m")].append(video)
    for month, group in months.items():
        ordered = sorted(group, key=lambda v: _rank(policy.seed, v.video_id))
        for position, video in enumerate(ordered):
            picked = position < policy.per_month
            reason = (
                f"sampled {position + 1} of {len(group)} in {month}"
                if picked
                else f"not sampled ({len(group)} eligible in {month})"
            )
            out.append(video.model_copy(update={"included": picked, "reason": reason}))
    return sorted(out, key=lambda v: (v.upload_date or date.min, v.video_id))


def run_census(
    slug: str,
    channel: str,
    *,
    video_ids: list[str],
    dates: DateSource,
    policy: SamplingPolicy,
    previous: Source | None = None,
    channel_id: str | None = None,
) -> Source:
    known = {v.video_id: v for v in (previous.videos if previous else [])}
    missing = [v for v in video_ids if v not in known or known[v].upload_date is None]
    facts = dates.lookup(missing)
    videos: list[SourceVideo] = []
    for video_id in dict.fromkeys(video_ids):
        if video_id in facts:
            f = facts[video_id]
            videos.append(
                SourceVideo(
                    video_id=video_id,
                    title=f.title,
                    upload_date=f.upload_date,
                    duration_seconds=f.duration_seconds,
                )
            )
        elif video_id in known:
            videos.append(known[video_id])
        else:
            videos.append(SourceVideo(video_id=video_id))
    return Source(
        slug=slug,
        channel=channel,
        channel_id=channel_id or (previous.channel_id if previous else None),
        policy=policy,
        census_at=datetime.now(UTC),
        videos=sample(videos, policy),
    )
