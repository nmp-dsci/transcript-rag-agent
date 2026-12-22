"""``python -m src.cli forecasts …`` — the forecast ledger (plan .lavish/s29, §03 contracts)."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import UTC, date, datetime
from typing import Any

from src.config import Settings
from src.forecasts.models import (
    STATUSES,
    Mark,
    SamplingPolicy,
    Resolution,
    Source,
    Thesis,
    ThesisEvidence,
    VideoExtraction,
)
from src.forecasts.store import ForecastStore

DEFAULT_SOURCE = "milkshakes-pod"
EXTRACT_MODEL = "claude-sonnet-5-5"  # plan D4
CONSOLIDATE_MODEL = "claude-opus-5-5"  # plan D4
EFFORT = "medium"  # every SDK call; set explicitly so model defaults (Sonnet 5.5: high) never apply


def add_forecasts_parser(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "forecasts",
        help="Forecast ledger: a commentator's dated calls, grouped into theses (plan s29).",
    )
    p.add_argument("--source", default=DEFAULT_SOURCE, help="forecasts/<source>/ directory")
    p.add_argument("--server", default="http://127.0.0.1:8000", help="transcript·lab server")
    sub = p.add_subparsers(dest="forecasts_command", required=True)

    census = sub.add_parser("census", help="List the channel, date every video, apply the sample")
    census.add_argument("--channel", default="@MilkshakesPod")
    census.add_argument("--channel-id", default="UChvlmVy6Q0a9uC1jRFRpp8Q")
    census.add_argument("--per-month", type=int, default=None)
    census.add_argument("--seed", default=None)
    census.add_argument("--min-seconds", type=int, default=None)

    ingest = sub.add_parser("ingest", help="Enqueue sampled videos missing from the corpus")
    ingest.add_argument("--dry-run", action="store_true")

    extract = sub.add_parser("extract", help="Extract calls per sampled video (cached)")
    extract.add_argument("--videos", default=None, help="Comma-separated ids")
    extract.add_argument("--pilot", type=int, default=None, help="N videos spread over the years")
    extract.add_argument("--refresh", action="store_true")
    extract.add_argument("--model", default=EXTRACT_MODEL)
    extract.add_argument("--concurrency", type=int, default=4)
    extract.set_defaults(skip_videos=frozenset())

    cons = sub.add_parser("consolidate", help="Group calls into theses (one call per topic)")
    cons.add_argument("--model", default=CONSOLIDATE_MODEL)
    cons.add_argument("--concurrency", type=int, default=3)

    mark = sub.add_parser("mark", help="Set a thesis status (your call overrides the proposal)")
    mark.add_argument("thesis_id")
    mark.add_argument("--status", required=True, choices=STATUSES)
    mark.add_argument("--note", default="")

    sub.add_parser("evidence", help="Market series per thesis from market-getdata (read-only)")
    resolve = sub.add_parser(
        "resolve", help="Market test per thesis, applied to the daily path (s30 O1)"
    )
    resolve.add_argument("--model", default=EXTRACT_MODEL)
    resolve.add_argument("--refresh", action="store_true", help="Re-propose every test")

    sub.add_parser("render", help="Write ledger.html")

    outlook = sub.add_parser("outlook", help="Write outlook.md from the open theses")
    outlook.add_argument("--model", default=CONSOLIDATE_MODEL)

    update = sub.add_parser(
        "update", help="census → ingest → extract → consolidate → evidence → resolve → render"
    )
    update.add_argument("--channel", default="@MilkshakesPod")
    update.add_argument("--channel-id", default="UChvlmVy6Q0a9uC1jRFRpp8Q")


def _say(message: str) -> None:
    print(message, flush=True)


def run_forecasts(args: argparse.Namespace, settings: Settings) -> int:
    store = ForecastStore.for_source(args.source)
    command = args.forecasts_command
    if command == "census":
        return _census(args, settings, store)
    if command == "ingest":
        return _ingest(args, store)
    if command == "extract":
        return _extract(args, store)
    if command == "consolidate":
        return _consolidate(args, store)
    if command == "mark":
        return _mark(args, store)
    if command == "evidence":
        return _evidence(store)
    if command == "resolve":
        return _resolve(args, store)
    if command == "render":
        return _render(store)
    if command == "outlook":
        return _outlook(args, store)
    if command == "update":
        return _update(args, settings, store)
    raise ValueError(f"unknown forecasts command {command}")


def _census(args: argparse.Namespace, settings: Settings, store: ForecastStore) -> int:
    from src.forecasts.census import YtDlpDates, run_census
    from src.transcripts.discovery import SupadataDiscoveryClient

    previous = store.read_source()
    base = previous.policy if previous else SamplingPolicy()
    policy = SamplingPolicy(
        per_month=args.per_month if args.per_month is not None else base.per_month,
        seed=args.seed or base.seed,
        min_seconds=args.min_seconds if args.min_seconds is not None else base.min_seconds,
    )
    discovery = SupadataDiscoveryClient(
        settings.supadata_api_keys,
        timeout_seconds=settings.supadata_timeout_seconds,
        cache_dir=settings.chroma_path.parent / "discovery_cache",
        cache_ttl_hours=settings.discovery_cache_ttl_hours,
    )
    found = discovery.discover_channel_videos(args.channel_id or args.channel, max_results=1000)
    ids = [v.video_id for v in found]
    source = run_census(
        args.source,
        args.channel,
        video_ids=ids,
        dates=YtDlpDates(),
        policy=policy,
        previous=previous,
        channel_id=args.channel_id,
    )
    store.write_source(source)
    included = source.included()
    months = {v.upload_date.strftime("%Y-%m") for v in included if v.upload_date}
    _say(
        f"census: {len(source.videos)} videos · {len(included)} sampled over {len(months)} months"
        f" (per_month={policy.per_month}, seed={policy.seed}) → {store.source_path}"
    )
    return 0


def _ingest(args: argparse.Namespace, store: ForecastStore) -> int:
    from src.forecasts.corpus_client import CorpusClient
    from src.forecasts.ingest import backfill

    source = store.read_source()
    if source is None:
        _say("no source.json: run `forecasts census` first")
        return 2
    report = backfill(source, CorpusClient(args.server), dry_run=args.dry_run, on_progress=_say)
    _say(
        f"ingest: {len(report.already)} already indexed · {len(report.enqueued)} "
        f"{'would be ' if args.dry_run else ''}enqueued · {len(report.done)} done · "
        f"{len(report.failed)} failed"
    )
    for video_id, error in report.failed.items():
        _say(f"  - {video_id}: {error}")
    store.log_event(
        "ingest",
        {"at": datetime.now(UTC), "dry_run": args.dry_run, **report.__dict__},
    )
    args.skip_videos = frozenset(report.failed)
    return 1 if report.failed else 0


def _extract(args: argparse.Namespace, store: ForecastStore) -> int:
    from src.forecasts.corpus_client import CorpusClient
    from src.forecasts.extract import PROMPT_VERSION, extract_many, pilot_ids
    from src.forecasts.llm import SdkJsonLLM

    source = store.read_source()
    if source is None:
        _say("no source.json: run `forecasts census` first")
        return 2
    videos = [v for v in source.included() if v.video_id not in args.skip_videos]
    if args.videos:
        wanted = set(args.videos.split(","))
        videos = [v for v in videos if v.video_id in wanted]
    elif args.pilot:
        chosen = set(pilot_ids(videos, args.pilot))
        videos = [v for v in videos if v.video_id in chosen]
    results = asyncio.run(
        extract_many(
            videos,
            corpus=CorpusClient(args.server),
            llm=SdkJsonLLM(args.model, effort=EFFORT),
            store=store,
            refresh=args.refresh,
            concurrency=args.concurrency,
            on_progress=_say,
        )
    )
    errors = [x for x in results if x.error]
    calls = sum(len(x.calls) for x in results)
    dropped = sum(len(x.dropped) for x in results)
    _say(
        f"extract ({PROMPT_VERSION}): {len(results)} videos · {calls} calls kept · "
        f"{dropped} dropped · {len(errors)} errors"
    )
    for x in errors:
        _say(f"  - {x.video_id}: {x.error}")
    return 1 if errors else 0


def _sampled_extractions(store: ForecastStore, source: Source) -> list[VideoExtraction]:
    """Extractions of the videos in the current sample; older picks stay on disk as cache."""
    sampled = {v.video_id for v in source.included()}
    return [x for x in store.extractions() if x.video_id in sampled]


def _consolidate(args: argparse.Namespace, store: ForecastStore) -> int:
    from src.forecasts.consolidate import consolidate
    from src.forecasts.llm import SdkJsonLLM

    source = store.read_source()
    if source is None:
        _say("no source.json: run `forecasts census` first")
        return 2
    extractions = [x for x in _sampled_extractions(store, source) if not x.error]
    failed: dict[str, str] = {}
    theses = asyncio.run(
        consolidate(
            extractions,
            llm=SdkJsonLLM(args.model, effort=EFFORT),
            today=date.today(),
            concurrency=args.concurrency,
            on_progress=_say,
            failed=failed,
        )
    )
    if failed and not theses:
        _say("consolidate: every topic failed; theses.json left unchanged")
        return 1
    if failed:
        theses += [t for t in store.read_theses() if t.id.split("/")[0] in failed]
        theses.sort(key=lambda t: (-t.episodes, t.first_seen, t.id))
    store.write_theses(theses)
    _say(f"consolidate: {len(theses)} theses → {store.theses_path}")
    for topic, error in failed.items():
        _say(f"  - {topic} failed: {error}")
    return 1 if failed else 0


def _mark(args: argparse.Namespace, store: ForecastStore) -> int:
    known = {t.id for t in store.read_theses()}
    if args.thesis_id not in known:
        _say(f"unknown thesis {args.thesis_id}")
        return 2
    store.append_mark(
        Mark(thesis_id=args.thesis_id, status=args.status, note=args.note, at=datetime.now(UTC))
    )
    _say(f"marked {args.thesis_id} {args.status}")
    return 0


def _evidence(store: ForecastStore) -> int:
    from src.forecasts.market import MarketReader, build_evidence, load_series_map

    dsn = os.environ.get("MARKET_RO_DATABASE_URL")
    if not dsn:
        _say("MARKET_RO_DATABASE_URL is not set (the market_ro block from .db-urls.env)")
        return 2
    mapping = load_series_map()
    reader = MarketReader(dsn)
    evidence, unmapped = build_evidence(store.read_theses(), mapping, reader, today=date.today())
    store.write_evidence(evidence)
    _say(f"evidence: {len(evidence)} theses with a series · {len(unmapped)} unmapped")
    for thesis_id, reason in unmapped.items():
        _say(f"  - {thesis_id}: {reason}")
    return 0


def _current_market(
    store: ForecastStore, theses: list[Thesis]
) -> tuple[dict[str, ThesisEvidence], dict[str, Resolution]]:
    """Stored market entries that still match each thesis's title and mapped series."""
    from src.forecasts.market import current_prints, load_series_map

    prints = current_prints(theses, load_series_map())
    evidence = {k: v for k, v in store.read_evidence().items() if prints.get(k) == v.fingerprint}
    resolutions = {
        k: v for k, v in store.read_resolutions().items() if prints.get(k) == v.test.fingerprint
    }
    return evidence, resolutions


def _resolve(args: argparse.Namespace, store: ForecastStore) -> int:
    from collections import Counter

    from src.forecasts.llm import SdkJsonLLM
    from src.forecasts.market import MarketReader, load_series_map, match_rule
    from src.forecasts.resolve import propose_tests, resolve

    dsn = os.environ.get("MARKET_RO_DATABASE_URL")
    if not dsn:
        _say("MARKET_RO_DATABASE_URL is not set (the market_ro block from .db-urls.env)")
        return 2
    theses = store.read_theses()
    evidence, _ = _current_market(store, theses)
    reader, mapping = MarketReader(dsn), load_series_map()
    behind = [
        t.id
        for t in theses
        if t.id not in evidence
        and (rule := match_rule(t, mapping))
        and rule.series != "none"
        and any(d <= date.today() for d, _ in reader.series(rule.series, t.first_seen))
    ]
    if behind:
        _say(
            f"resolve: market.json is stale or missing for {len(behind)} theses; "
            "run `forecasts evidence` first"
        )
        return 2
    known = {} if args.refresh else store.read_tests()
    tests = asyncio.run(
        propose_tests(
            theses,
            evidence,
            llm=SdkJsonLLM(args.model, effort=EFFORT),
            known=known,
            on_progress=_say,
        )
    )
    if not tests and store.read_tests():
        _say("resolve: no tests produced; tests.json and resolutions.json left unchanged")
        return 1
    store.write_tests(tests)
    resolutions = resolve(theses, tests, evidence, reader, today=date.today())
    store.write_resolutions(resolutions)
    counts = Counter(r.verdict for r in resolutions.values())
    _say(
        f"resolve: {len(tests)} tests · "
        + " · ".join(f"{v} {counts.get(v, 0)}" for v in ("hit", "missed", "pending", "untested"))
    )
    return 0


def _render(store: ForecastStore) -> int:
    from src.forecasts.render import copy_house_css, render_ledger

    copy_house_css(store.root)
    source = store.read_source()
    if source is None:
        _say("no source.json: run `forecasts census` first")
        return 2
    theses = store.read_theses()
    evidence, resolutions = _current_market(store, theses)
    html = render_ledger(
        source,
        _sampled_extractions(store, source),
        theses,
        store.marks(),
        evidence,
        today=date.today(),
        resolutions=resolutions,
    )
    path = store.write_text("ledger.html", html)
    _say(f"render → {path}")
    return 0


def _outlook(args: argparse.Namespace, store: ForecastStore) -> int:
    from src.forecasts.llm import SdkJsonLLM
    from src.forecasts.outlook import write_outlook

    theses = store.read_theses()
    evidence, resolutions = _current_market(store, theses)
    text = asyncio.run(
        write_outlook(
            theses,
            store.marks(),
            evidence,
            llm=SdkJsonLLM(args.model, effort=EFFORT),
            today=date.today(),
            resolutions=resolutions,
        )
    )
    path = store.write_text("outlook.md", text)
    _say(f"outlook → {path}")
    return 0


def _update(args: argparse.Namespace, settings: Settings, store: ForecastStore) -> int:
    ns = argparse.Namespace(
        **vars(args),
        per_month=None,
        seed=None,
        min_seconds=None,
        dry_run=False,
        videos=None,
        pilot=None,
        refresh=False,
        model=EXTRACT_MODEL,
        concurrency=4,
        skip_videos=frozenset(),
    )

    def ingest_step() -> int:
        code = _ingest(ns, store)
        return 0 if code == 1 else code

    steps = [
        lambda: _census(ns, settings, store),
        ingest_step,
        lambda: _extract(ns, store),
        lambda: _consolidate(argparse.Namespace(model=CONSOLIDATE_MODEL, concurrency=3), store),
        lambda: _evidence(store) if os.environ.get("MARKET_RO_DATABASE_URL") else 0,
        lambda: (
            _resolve(argparse.Namespace(model=EXTRACT_MODEL, refresh=False), store)
            if os.environ.get("MARKET_RO_DATABASE_URL")
            else 0
        ),
        lambda: _render(store),
    ]
    for step in steps:
        code = step()
        if code not in (0,):
            print(f"update stopped (exit {code})", file=sys.stderr)
            return code
    return 0
