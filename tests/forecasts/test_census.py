from __future__ import annotations

from collections import Counter
from datetime import date

from src.forecasts.census import VideoFacts, run_census, sample
from src.forecasts.models import SamplingPolicy, Source, SourceVideo


def _videos(per_month: dict[str, int], short: int = 0) -> list[SourceVideo]:
    out = []
    for month, n in per_month.items():
        y, m = map(int, month.split("-"))
        for i in range(n):
            out.append(
                SourceVideo(
                    video_id=f"{month}-{i}", upload_date=date(y, m, 1 + i), duration_seconds=1800
                )
            )
    for i in range(short):
        out.append(
            SourceVideo(video_id=f"short-{i}", upload_date=date(2024, 1, 20), duration_seconds=60)
        )
    return out


def _picked(videos: list[SourceVideo]) -> set[str]:
    return {v.video_id for v in videos if v.included}


def test_two_per_month_and_shorts_excluded() -> None:
    out = sample(
        _videos({"2024-01": 5, "2024-02": 4, "2024-03": 2}, short=3), SamplingPolicy(per_month=2)
    )
    per_month = Counter(v.upload_date.strftime("%Y-%m") for v in out if v.included)
    assert per_month == {"2024-01": 2, "2024-02": 2, "2024-03": 2}
    assert all(
        not v.included and v.reason.startswith("short")
        for v in out
        if v.video_id.startswith("short")
    )


def test_month_with_fewer_than_k_takes_all() -> None:
    out = sample(_videos({"2024-01": 1}), SamplingPolicy(per_month=2))
    assert _picked(out) == {"2024-01-0"}


def test_deterministic_for_a_seed_and_differs_across_seeds() -> None:
    vids = _videos({"2024-01": 9, "2024-02": 9})
    a = _picked(sample(vids, SamplingPolicy(seed="s1")))
    assert a == _picked(sample(list(reversed(vids)), SamplingPolicy(seed="s1")))
    assert a != _picked(sample(vids, SamplingPolicy(seed="other-seed")))


def test_raising_per_month_only_adds_videos() -> None:
    vids = _videos({"2024-01": 8, "2024-02": 6, "2024-03": 3})
    two = _picked(sample(vids, SamplingPolicy(per_month=2)))
    four = _picked(sample(vids, SamplingPolicy(per_month=4)))
    assert two < four


def test_undated_video_is_never_sampled() -> None:
    out = sample([SourceVideo(video_id="x")], SamplingPolicy())
    assert not out[0].included and out[0].reason == "no date"


class _Dates:
    def __init__(self) -> None:
        self.asked: list[list[str]] = []

    def lookup(self, video_ids: list[str]) -> dict[str, VideoFacts]:
        self.asked.append(video_ids)
        return {v: VideoFacts(date(2024, 5, 1), 1200, f"t {v}") for v in video_ids}


def test_census_reuses_known_dates() -> None:
    dates = _Dates()
    first = run_census("s", "@c", video_ids=["a", "b"], dates=dates, policy=SamplingPolicy())
    assert dates.asked == [["a", "b"]]
    second = run_census(
        "s", "@c", video_ids=["c", "a", "b"], dates=dates, policy=SamplingPolicy(), previous=first
    )
    assert dates.asked[-1] == ["c"]
    assert isinstance(second, Source) and len(second.videos) == 3
