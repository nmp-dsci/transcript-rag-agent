"""What he talks about over time: mean topic share per period across sampled episodes."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Literal

from src.forecasts.models import TOPICS, VideoExtraction


def bucket_of(day: date, bucket: Literal["month", "quarter"]) -> str:
    if bucket == "month":
        return day.strftime("%Y-%m")
    return f"{day.year}-Q{(day.month - 1) // 3 + 1}"


def topic_matrix(
    extractions: list[VideoExtraction], *, bucket: Literal["month", "quarter"] = "quarter"
) -> dict[str, dict[str, float]]:
    """``{period: {topic: mean share}}``; each period's shares sum to 1 (or it is absent)."""
    sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    counts: dict[str, int] = defaultdict(int)
    for x in extractions:
        if x.error or not x.topics:
            continue
        period = bucket_of(x.upload_date, bucket)
        counts[period] += 1
        for share in x.topics:
            sums[period][share.topic] += share.share
    return {
        period: {t: round(sums[period].get(t, 0.0) / counts[period], 4) for t in TOPICS}
        for period in sorted(counts)
    }
