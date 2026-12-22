"""``ledger.html``: coverage, topic timeline, theses with market evidence, every call (plan V0–V5).

Static and offline: the house stylesheets are copied beside the page, and the only links out
are YouTube deep links to the second each quote was said.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from datetime import date
from html import escape
from pathlib import Path

from src.forecasts.models import (
    TOPICS,
    Call,
    Mark,
    Resolution,
    Source,
    Thesis,
    ThesisEvidence,
    VideoExtraction,
)
from src.forecasts.resolve import effective_status
from src.forecasts.timeline import topic_matrix

CORE_MIN_EPISODES = 4  # s30 O2: an idea repeated in 4+ sampled episodes is a core view

HOUSE_DIR = Path(".lavish")
STATUS_BADGE = {
    "open": "info",
    "playing-out": "ok",
    "realised": "ok",
    "failed": "bad",
    "abandoned": "warn",
    "untestable": "warn",
}


def copy_house_css(target: Path, house_dir: Path = HOUSE_DIR) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name in ("house.css", "project.css"):
        src = house_dir / name
        if src.exists():
            shutil.copyfile(src, target / name)


def _yt(video_id: str, seconds: float | None) -> str:
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds or 0)}s"


def _e(text: object) -> str:
    return escape(str(text if text is not None else ""))


def _fmt(value: float, unit: str) -> str:
    if unit == "$m":
        return f"${value / 1_000_000:.2f}tn"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


# --- sections -----------------------------------------------------------------


def _coverage(source: Source) -> str:
    totals: Counter[str] = Counter()
    sampled: Counter[str] = Counter()
    for v in source.videos:
        if v.upload_date:
            key = v.upload_date.strftime("%Y-%m")
            totals[key] += 1
            sampled[key] += int(v.included)
    months = sorted(totals)
    if not months:
        return ""
    w, h, left, bottom = 980, 170, 30, 22
    bw = (w - left - 6) / len(months)
    top = max(totals.values())

    def y(v: float) -> float:
        return 8 + (h - 8 - bottom) * (1 - v / top)

    bars = []
    for i, m in enumerate(months):
        x = left + i * bw + 1
        bars.append(
            f'<rect class="tot" x="{x:.1f}" y="{y(totals[m]):.1f}" width="{bw - 2:.1f}" '
            f'height="{y(0) - y(totals[m]):.1f}"><title>{m}: {totals[m]} uploads</title></rect>'
            f'<rect class="smp" x="{x:.1f}" y="{y(sampled[m]):.1f}" width="{bw - 2:.1f}" '
            f'height="{y(0) - y(sampled[m]):.1f}"><title>{m}: {sampled[m]} sampled</title></rect>'
        )
        if m.endswith("-01") or i == 0:
            bars.append(f'<text x="{x:.1f}" y="{h - 6}">{m[:4]}</text>')
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="uploads and sampled episodes per month">'
        f"<title>Uploads (light) and sampled episodes (dark) per month</title>{''.join(bars)}</svg>"
    )


def _heatmap(extractions: list[VideoExtraction]) -> str:
    matrix = topic_matrix(extractions, bucket="quarter")
    if not matrix:
        return "<p class='sub'>No extractions yet.</p>"
    periods = list(matrix)
    used = [t for t in TOPICS if any(matrix[p][t] > 0.02 for p in periods)]
    peak = max(matrix[p][t] for p in periods for t in used) or 1.0
    cells = ['<div class="l"></div>'] + [f'<div class="q">{_e(p[2:])}</div>' for p in periods]
    for topic in used:
        cells.append(f'<div class="l">{_e(topic)}</div>')
        for p in periods:
            share = matrix[p][topic]
            cells.append(
                f'<div class="c" style="opacity:{max(0.04, share / peak):.2f}" '
                f'title="{_e(topic)} {p}: {share:.0%}"></div>'
            )
    return (
        f'<div class="heat" style="grid-template-columns:150px repeat({len(periods)},minmax(0,1fr))">'
        + "".join(cells)
        + "</div>"
    )


def _spark(ev: ThesisEvidence) -> str:
    pts = ev.points
    if len(pts) < 2:
        return ""
    w, h = 320, 64
    xs = [p[0].toordinal() for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs) or 1
    y0, y1 = min(ys), max(ys)
    span_y = (y1 - y0) or 1.0

    def px(i: int) -> str:
        x = 4 + (w - 8) * (xs[i] - x0) / ((x1 - x0) or 1)
        yy = 4 + (h - 8) * (1 - (ys[i] - y0) / span_y)
        return f"{x:.1f},{yy:.1f}"

    line = " ".join(px(i) for i in range(len(pts)))
    start_y = 4 + (h - 8) * (1 - (ys[0] - y0) / span_y)
    sign = "+" if ev.change >= 0 else ""
    pct = f" ({sign}{ev.change_pct:.1f}%)" if ev.change_pct is not None and ev.unit != "%" else ""
    delta = (
        f"{sign}{ev.change:.2f} pp"
        if ev.unit in ("%", "pp")
        else f"{sign}{_fmt(ev.change, ev.unit)}"
    )
    return (
        f'<figure class="ev"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{_e(ev.label)}">'
        f"<title>{_e(ev.label)} since first seen</title>"
        f'<line class="base" x1="4" x2="{w - 4}" y1="{start_y:.1f}" y2="{start_y:.1f}"/>'
        f'<polyline points="{line}"/></svg>'
        f"<figcaption><b>{_e(ev.label)}</b> · {ev.start_date} {_fmt(ev.start_value, ev.unit)}"
        f" → {ev.now_date} {_fmt(ev.now_value, ev.unit)} · <b>{delta}{pct}</b>"
        f" <code>{_e(ev.series)}</code></figcaption></figure>"
    )


def _status(thesis: Thesis, mark: Mark | None, res: Resolution | None = None) -> str:
    status, source = effective_status(thesis, mark, res)
    if source == "market":
        when = f" {res.hit_date}" if res and res.hit_date else ""
        return f'<span class="badge {STATUS_BADGE[status]}">{_e(status)} · market{when}</span>'
    if mark:
        note = f" — {_e(mark.note)}" if mark.note else ""
        return (
            f'<span class="badge {STATUS_BADGE[mark.status]}">{_e(mark.status)} · marked</span>'
            f'<span class="sub">{note}</span>'
        )
    extra = ""
    if thesis.self_reported:
        extra += ' <span class="badge warn">self-reported</span>'
    if thesis.overdue:
        extra += ' <span class="badge warn">overdue</span>'
    return (
        f'<span class="badge {STATUS_BADGE[thesis.proposed_status]}">'
        f"{_e(thesis.proposed_status)} · proposed</span>{extra}"
    )


def _target_text(res: Resolution, unit: str) -> str:
    assert res.target is not None
    up = res.test.direction == "up"
    if res.test.expect == "avoid":
        text = f"avoid: stays {'below' if up else 'above'} {_fmt(res.target, unit)}"
    else:
        text = f"{'≥' if up else '≤'} {_fmt(res.target, unit)}"
    return text + (f" by {res.deadline}" if res.deadline else "")


def _avoid_outcome(res: Resolution) -> str:
    if res.verdict == "missed":
        return f"broke on {res.hit_date}"
    return "held" if res.verdict == "hit" else "holding so far"


def _resolution_line(res: Resolution, unit: str) -> str:
    path = (
        f"since first seen: low {_fmt(res.trough_value, unit)} ({res.trough_date}) · "
        f"high {_fmt(res.peak_value, unit)} ({res.peak_date})"
    )
    if res.reversed_on:
        return (
            f'<p class="res">test: {_target_text(res, unit)} → '
            f"<b>closed by reversal on {res.reversed_on}</b> · {path}"
            f' <span class="sub">({_e(res.note)})</span></p>'
        )
    if res.target is None or res.verdict == "untested":
        why = f" · no market test: {_e(res.note)}" if res.note else ""
        return f'<p class="res">{path}{why}</p>'
    if res.test.expect == "avoid":
        outcome = f"<b>{_avoid_outcome(res)}</b>"
    else:
        outcome = {
            "hit": f"<b>hit {res.hit_date}</b>",
            "missed": "<b>missed</b> (deadline passed)",
            "pending": f"<b>not yet</b> · {res.progress or 0:.0%} of the way at best",
        }[res.verdict]
    return (
        f'<p class="res">test: {_target_text(res, unit)} → {outcome} · {path}'
        f' <span class="sub">({_e(res.note)})</span></p>'
    )


def _thesis_card(
    thesis: Thesis,
    calls: dict[str, Call],
    mark: Mark | None,
    ev: ThesisEvidence | None,
    res: Resolution | None = None,
) -> str:
    status, _source = effective_status(thesis, mark, res)
    stances = {t.call_id: t.stance for t in thesis.trajectory}
    quotes = "".join(
        f'<li><a href="{_yt(c.video_id, c.start_seconds)}">{c.upload_date}</a> '
        f'<span class="tag">{_e(stances.get(c.id, ""))}</span> “{_e(c.quote)}”</li>'
        for c in (calls[i] for i in thesis.call_ids if i in calls)
    )
    dots = "".join(
        f'<i class="st-{_e(t.stance)}" title="{t.date} {_e(t.stance)}"></i>'
        for t in thesis.trajectory
    )
    due = f" · due {thesis.due_by}" if thesis.due_by else ""
    return f"""
<article class="card thesis" id="{_e(thesis.id)}" data-status="{_e(status)}" data-topic="{_e(thesis.topic)}">
  <div class="th-head"><h3>{_e(thesis.title)}</h3><div>{_status(thesis, mark, res)}</div></div>
  <div class="meta">{_e(thesis.topic)} · {_e(thesis.horizon)} · first seen {thesis.first_seen} · in {thesis.episodes} sampled episode{"s" if thesis.episodes != 1 else ""} · last {thesis.last_seen}{due} · <code>{_e(thesis.id)}</code></div>
  <p>{_e(thesis.summary)}</p>
  <div class="traj" aria-label="trajectory">{dots}</div>
  <dl class="kv"><dt>confirms</dt><dd>{_e(thesis.would_confirm)}</dd><dt>refutes</dt><dd>{_e(thesis.would_refute)}</dd></dl>
  {_spark(ev) if ev else ""}
  {_resolution_line(res, ev.unit if ev else "") if res else ""}
  <details><summary>{len(thesis.call_ids)} quote{"s" if len(thesis.call_ids) != 1 else ""}</summary><ul class="quotes">{quotes}</ul></details>
</article>"""


def _core_table(
    core: list[Thesis],
    marks: dict[str, Mark],
    evidence: dict[str, ThesisEvidence],
    resolutions: dict[str, Resolution],
) -> str:
    rows = []
    for t in core:
        res, ev = resolutions.get(t.id), evidence.get(t.id)
        status, source = effective_status(t, marks.get(t.id), res)
        if res and res.reversed_on:
            test = _target_text(res, ev.unit if ev else "")
            test += f" · closed by reversal on {res.reversed_on}"
        elif res and res.target is not None and res.verdict != "untested":
            test = _target_text(res, ev.unit if ev else "")
            if res.test.expect == "avoid":
                test += f" · {_avoid_outcome(res)}"
            elif res.verdict == "pending":
                test += f" · {res.progress or 0:.0%}"
        elif ev:
            test = f"{_e(ev.label)}: no numeric test"
        else:
            test = "no market series"
        rows.append(
            f'<tr><td><a href="#{_e(t.id)}">{_e(t.title)}</a></td>'
            f'<td class="num">{t.episodes}</td><td class="nw">{t.first_seen} → {t.last_seen}</td>'
            f"<td>{test}</td>"
            f'<td><span class="badge {STATUS_BADGE[status]}">{_e(status)}</span>'
            f' <span class="sub">{source}</span></td></tr>'
        )
    return (
        '<div class="tablewrap"><table class="core"><thead><tr><th>core view</th>'
        '<th class="num">eps</th><th>first → last</th><th>market test</th><th>status</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _calls_table(extractions: list[VideoExtraction]) -> str:
    rows = []
    for x in extractions:
        for c in x.calls:
            rows.append(
                f'<tr data-speaker="{_e(c.speaker)}"><td class="nw">'
                f'<a href="{_yt(c.video_id, c.start_seconds)}">{c.upload_date}</a></td>'
                f"<td>{_e(c.speaker)}</td><td>{_e(c.kind)}</td><td>{_e(c.horizon)}</td>"
                f"<td>{_e(c.topic)}</td><td>{_e(c.statement)}"
                f'<div class="q">“{_e(c.quote)}”</div></td></tr>'
            )
    return "".join(rows)


CSS = """
  .hero{ border-bottom:1px solid var(--line-2); padding-bottom:var(--s5); margin-bottom:var(--s5); }
  section{ margin-top:var(--s7); }
  .cov svg{ width:100%; height:auto; display:block; }
  .cov .tot{ fill:var(--accent-soft); } .cov .smp{ fill:var(--accent); }
  .cov text{ fill:var(--muted); font:var(--t-2) var(--mono); }
  .heat{ display:grid; gap:2px; font:var(--t-2) var(--mono); color:var(--muted); overflow-x:auto; }
  .heat > div{ min-width:0; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; }
  .heat .c{ height:18px; border-radius:2px; background:var(--accent); }
  .heat .q{ font-size:10px; }
  .filters{ display:flex; flex-wrap:wrap; gap:var(--s2); margin:var(--s3) 0; }
  .thesis{ margin-bottom:var(--s4); }
  .th-head{ display:flex; flex-wrap:wrap; justify-content:space-between; gap:var(--s3); align-items:baseline; }
  .th-head h3{ margin:0; }
  .meta{ font:var(--t-2) var(--mono); color:var(--muted); margin-top:var(--s1); overflow-wrap:anywhere; }
  .traj{ display:flex; flex-wrap:wrap; gap:3px; margin:var(--s2) 0; }
  .traj i{ display:block; width:10px; height:10px; border-radius:50%; background:var(--accent-soft); }
  .traj i.st-asserts{ background:var(--accent); } .traj i.st-strengthens{ background:var(--green); }
  .traj i.st-softens{ background:var(--amber); } .traj i.st-reverses{ background:var(--red); }
  .traj i.st-says-played-out{ background:var(--blue); }
  figure.ev{ margin:var(--s3) 0; } figure.ev svg{ width:100%; max-width:420px; height:auto; display:block; }
  figure.ev polyline{ fill:none; stroke:var(--accent); stroke-width:1.6; }
  figure.ev line.base{ stroke:var(--line-3); stroke-dasharray:3 3; }
  figure.ev figcaption{ font-size:var(--t-1); color:var(--ink-2); overflow-wrap:anywhere; }
  ul.quotes{ font-size:var(--t-1); } ul.quotes li{ margin:var(--s1) 0; }
  table.calls td .q{ color:var(--muted); font-size:var(--t-2); margin-top:var(--s1); }
  td.nw{ white-space:nowrap; }
  p.res{ font-size:var(--t-1); color:var(--ink-2); overflow-wrap:anywhere; }
  table.core td.num{ text-align:right; font-family:var(--mono); }
  details.mentions > summary{ cursor:pointer; margin:var(--s4) 0; font-weight:600; }
  .hidden{ display:none !important; }
"""

JS = """
const sel = (q) => document.querySelectorAll(q);
document.querySelectorAll('[data-filter-status]').forEach(b => b.addEventListener('click', () => {
  const s = b.dataset.filterStatus;
  sel('article.thesis').forEach(a => a.classList.toggle('hidden', s !== 'all' && a.dataset.status !== s));
  sel('[data-filter-status]').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
  const m = document.querySelector('details.mentions'); if (m && s !== 'all') m.open = true;
}));
const speaker = document.getElementById('speaker'), search = document.getElementById('search');
function filterCalls(){
  const sp = speaker.value, q = search.value.toLowerCase();
  sel('table.calls tbody tr').forEach(r => r.classList.toggle('hidden',
    (sp !== 'all' && r.dataset.speaker !== sp) || (q && !r.textContent.toLowerCase().includes(q))));
}
speaker.addEventListener('change', filterCalls); search.addEventListener('input', filterCalls);
filterCalls();
"""


def render_ledger(
    source: Source,
    extractions: list[VideoExtraction],
    theses: list[Thesis],
    marks: dict[str, Mark],
    evidence: dict[str, ThesisEvidence],
    *,
    today: date,
    resolutions: dict[str, Resolution] | None = None,
) -> str:
    resolutions = resolutions or {}
    good = [x for x in extractions if not x.error]
    calls = {c.id: c for x in good for c in x.calls}

    def status_of(t: Thesis) -> str:
        return effective_status(t, marks.get(t.id), resolutions.get(t.id))[0]

    statuses: Counter[str] = Counter(status_of(t) for t in theses)
    included = source.included()
    first = included[0].upload_date if included else None
    last = included[-1].upload_date if included else None
    order = ["realised", "failed", "playing-out", "open", "abandoned", "untestable"]

    def cards_for(group: list[Thesis]) -> str:
        by_status: dict[str, list[Thesis]] = defaultdict(list)
        for t in group:
            by_status[status_of(t)].append(t)
        return "".join(
            _thesis_card(t, calls, marks.get(t.id), evidence.get(t.id), resolutions.get(t.id))
            for status in order
            for t in by_status.get(status, [])
        )

    core = sorted(
        (t for t in theses if t.episodes >= CORE_MIN_EPISODES),
        key=lambda t: (-t.episodes, t.first_seen),
    )
    rest = [t for t in theses if t.episodes < CORE_MIN_EPISODES]
    core_cards, rest_cards = cards_for(core), cards_for(rest)
    buttons = "".join(
        f'<button type="button" class="btn-sm" data-filter-status="{s}" aria-pressed="false">'
        f"{s} ({statuses.get(s, 0)})</button>"
        for s in order
        if statuses.get(s)
    )
    data = json.dumps({"generated": today.isoformat(), "theses": len(theses)})
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(source.channel)} · forecast ledger</title>
<link rel="stylesheet" href="house.css">
<link rel="stylesheet" href="project.css">
<style>{CSS}</style>
</head>
<body>
<main class="wrap">
<header class="hero">
  <span class="eyebrow">forecast ledger · {_e(source.channel)} · generated {today}</span>
  <h1>What he expected, when he first said it, and where it stands.</h1>
  <p class="lede">{len(included)} sampled episodes ({source.policy.per_month} per month, seed <code>{_e(source.policy.seed)}</code>) of {len(source.videos)} uploads, {first} → {last}. Dates are <i>first seen in the sample</i>; counts are <i>sampled episodes</i>. Status comes from your marks, else a market test applied to the daily path, else his own later statements. Not investment advice.</p>
  <div class="verdict">
    <div class="stat"><div class="l">episodes extracted</div><div class="n">{len(good)}</div></div>
    <div class="stat"><div class="l">verified calls</div><div class="n">{len(calls)}</div></div>
    <div class="stat"><div class="l">theses</div><div class="n">{len(theses)}</div></div>
    <div class="stat accent"><div class="l">core views (≥ {CORE_MIN_EPISODES} episodes)</div><div class="n">{len(core)}</div></div>
    <div class="stat"><div class="l">market: realised · failed</div><div class="n">{statuses.get("realised", 0)} · {statuses.get("failed", 0)}</div></div>
    <div class="stat"><div class="l">with market evidence</div><div class="n">{len(evidence)}</div></div>
  </div>
</header>

<section id="coverage"><span class="eyebrow">coverage</span><h2>Uploads and the sample, per month</h2>
<figure class="card cov">{_coverage(source)}</figure></section>

<section id="topics"><span class="eyebrow">what he talks about</span><h2>Topic share per quarter</h2>
<p class="sub">Mean share of each sampled episode spent on a topic, by quarter (darker = more).</p>
<div class="card">{_heatmap(good)}</div></section>

<section id="core"><span class="eyebrow">core views</span><h2>What he keeps coming back to</h2>
<p class="sub">Ideas repeated in {CORE_MIN_EPISODES} or more sampled episodes. The market test is proposed by the model from the claim alone and applied by code to the daily path since he first said it: <b>realised</b> = the level or move was reached before any deadline, <b>failed</b> = its deadline passed without it. For a claim that something will <i>not</i> happen, reaching the level is the failure and holding to the deadline realises it. Repeating an idea renews its deadline by the original span, and a reversal that is his latest word on it closes the test. Your marks override both.</p>
{_core_table(core, marks, evidence, resolutions)}
</section>

<section id="theses"><span class="eyebrow">theses</span><h2>His ideas across episodes</h2>
<p class="sub">Dots are the trajectory: asserts, restates, strengthens (green), softens (amber), reverses (red), says it played out (blue). Market evidence is read from market-getdata.</p>
<div class="filters"><button type="button" class="btn-sm" data-filter-status="all" aria-pressed="true">all ({len(theses)})</button>{buttons}</div>
<h3>Core views ({len(core)})</h3>
{core_cards}
<details class="mentions"><summary>Other theses ({len(rest)}): seen in fewer than {CORE_MIN_EPISODES} sampled episodes</summary>
{rest_cards}
</details>
</section>

<section id="calls"><span class="eyebrow">every call</span><h2>All verified calls</h2>
<div class="filters">
  <label>speaker <select id="speaker"><option value="host" selected>host</option><option value="all">all</option><option value="reported">reported</option><option value="guest">guest</option><option value="unclear">unclear</option></select></label>
  <label>search <input id="search" type="text" placeholder="dollar, gold, 10-year…"></label>
</div>
<div class="tablewrap"><table class="calls"><thead><tr><th>date</th><th>speaker</th><th>kind</th><th>horizon</th><th>topic</th><th>statement / quote</th></tr></thead>
<tbody>{_calls_table(good)}</tbody></table></div>
</section>
</main>
<script type="application/json" id="ledger-meta">{data}</script>
<script>{JS}</script>
</body>
</html>
"""
