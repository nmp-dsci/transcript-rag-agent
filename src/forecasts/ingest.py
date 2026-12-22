"""Put the sampled videos in the corpus through the server's ingest queue (plan V0).

The queue runs ``index-rag`` inside the server process, so the Chroma store keeps one holder.
Resumable: only videos without chunks are enqueued.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from src.forecasts.corpus_client import CorpusClient
from src.forecasts.models import Source


@dataclass
class BackfillReport:
    already: list[str] = field(default_factory=list)
    enqueued: list[str] = field(default_factory=list)
    done: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


def indexed_ids(corpus: CorpusClient) -> set[str]:
    return {str(v["video_id"]) for v in corpus.videos() if int(v.get("chunk_count") or 0) > 0}


def backfill(
    source: Source,
    corpus: CorpusClient,
    *,
    dry_run: bool = False,
    poll_seconds: float = 10.0,
    on_progress: Callable[[str], None] = lambda _msg: None,
    sleep: Callable[[float], None] = time.sleep,
) -> BackfillReport:
    report = BackfillReport()
    present = indexed_ids(corpus)
    wanted = [v.video_id for v in source.included()]
    report.already = [v for v in wanted if v in present]
    missing = [v for v in wanted if v not in present]
    if dry_run or not missing:
        report.enqueued = missing if dry_run else []
        return report

    job_to_video = {corpus.enqueue_video(v): v for v in missing}
    report.enqueued = list(job_to_video.values())
    on_progress(f"enqueued {len(job_to_video)} video(s)")
    pending = set(job_to_video)
    while pending:
        sleep(poll_seconds)
        jobs = {str(job.get("id")): job for job in corpus.jobs()}
        for job_id in [j for j in job_to_video if j in pending]:
            job = jobs.get(job_id, {"status": "error", "error": "job lost: server restarted?"})
            status = job.get("status")
            if status == "done":
                pending.discard(job_id)
                report.done.append(job_to_video[job_id])
            elif status == "error":
                pending.discard(job_id)
                report.failed[job_to_video[job_id]] = str(job.get("error") or "error")
        on_progress(
            f"{len(report.done)} done · {len(report.failed)} failed · {len(pending)} waiting"
        )
    return report
