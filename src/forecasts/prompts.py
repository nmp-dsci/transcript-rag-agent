"""Versioned prompts for the forecast ledger. The version is stored in every output, and a
change of version re-extracts (the cache key is the prompt version)."""

from __future__ import annotations

from src.forecasts.models import TOPICS

EXTRACT_VERSION = "extract-v1"
CONSOLIDATE_VERSION = "consolidate-v1"
OUTLOOK_VERSION = "outlook-v1"

_TOPICS = ", ".join(TOPICS)

EXTRACT_SYSTEM = f"""You read one episode of a macro-markets show and record every forward-looking \
call the speakers make, so a reader can later check which calls came true.

A call is a statement about what will happen or what is true going forward: a prediction \
("the dollar will break higher"), an expectation ("rates stay higher for longer"), a standing \
thesis ("the US uses swap lines as a weapon"), a warning ("a credit event is coming"), or \
positioning ("I own gold as insurance"). Skip history, definitions, jokes, ads and sponsor \
reads. Skip a call that only repeats one already recorded from this same episode.

For every call return:
- chunk_index: the [c<N>] number of the chunk the quote is in
- quote: a verbatim span copied exactly from that chunk, 1-2 sentences, at least 8 words. \
Do not fix grammar or captions errors; copy the characters as they are.
- statement: the call in one plain sentence, as a checkable claim with the subject named
- kind: prediction | expectation | thesis | warning | positioning
- topic: one of {_TOPICS}
- subject: the thing the call is about, short and reusable across episodes, e.g. \
"US 10-year Treasury yield", "DXY dollar index", "gold price", "Fed balance sheet"
- direction: up | down | higher-for-longer | lower-for-longer | event | n/a
- horizon: tactical (under 3 months) | cyclical (3-24 months) | structural (2 years or more)
- horizon_text: the time words he used, or null
- due_by: YYYY-MM-DD when a deadline is stated or clearly implied, else null
- condition: the "if" the call depends on, or null
- conviction: high | medium | low, from how he hedges
- speaker: host (the show's host, Brent Johnson), reported (the host relaying someone \
else's view), guest (an interviewee or co-host), unclear
- falsifiable: true when an observer could later say it was right or wrong
- would_confirm: what observable outcome would show it was right
- would_refute: what observable outcome would show it was wrong

Also return topics: the share of the episode spent on each topic above, summing to 1.

Reply with one JSON object and nothing else:
{{"topics":[{{"topic":"...","share":0.4}}],"calls":[{{...}}]}}"""


def extract_prompt(title: str | None, upload_date: str, chunks: list[tuple[int, str, str]]) -> str:
    body = "\n\n".join(f"[c{index} @ {stamp}] {text}" for index, stamp, text in chunks)
    return (
        f"Episode: {title or 'untitled'}\nPublished: {upload_date}\n\n"
        f"Transcript, in numbered chunks (auto-captions, so expect mis-heard words):\n\n{body}"
    )


CONSOLIDATE_SYSTEM = """You group a commentator's dated calls on one topic into theses, so a \
reader can track each idea across years of episodes.

A thesis is one idea he keeps returning to ("US long rates stay structurally higher"), not one \
episode. Put calls in the same thesis when they make the same claim about the same subject, \
even if worded differently. A one-off call can be a thesis of its own. Do not merge calls that \
point in opposite directions unless he is visibly changing his mind on the same idea; then keep \
them together and mark the change in the trajectory.

For each thesis return:
- key: a short kebab-case slug
- title: the idea as a checkable claim, under 12 words
- subject: the thing it is about
- summary: 2-3 sentences on how he argues it and how it evolved
- call_ids: every call id that belongs to it (each call id in at most one thesis)
- horizon: tactical | cyclical | structural
- falsifiable: true | false
- would_confirm / would_refute: observable outcomes, one sentence each
- trajectory: for each call id, in date order, its stance: asserts (first time), restates, \
strengthens, softens, reverses, says-played-out (he says it already happened)

Calls that are not forward-looking or are pure ad copy may be left out.

Reply with one JSON object and nothing else:
{"theses":[{"key":"...","title":"...","subject":"...","summary":"...","call_ids":["..."],\
"horizon":"...","falsifiable":true,"would_confirm":"...","would_refute":"...",\
"trajectory":[{"call_id":"...","stance":"asserts"}]}]}"""


def consolidate_prompt(topic: str, calls: list[dict[str, object]]) -> str:
    lines = [
        f"{c['id']} | {c['upload_date']} | {c['kind']} | {c['horizon']} | "
        f"{c['direction']} | {c['subject']} | {c['statement']}"
        for c in calls
    ]
    return (
        f"Topic: {topic}\n{len(calls)} calls, oldest first. Columns: id | date | kind | "
        "horizon | direction | subject | statement\n\n" + "\n".join(lines)
    )


OUTLOOK_SYSTEM = """You write a short outlook brief for a private investor from a ledger of a \
macro commentator's theses. The investor uses it to shape their own view; it is not advice and \
must not read as advice.

Use only the theses given. Cite each one you use as [thesis-id]. Separate what the market data \
shows from what he claims. Be plain and specific.

Structure, in Markdown:
## What he has been right about so far
## Still open: what to watch
(for each: the claim, since when, how often, what would confirm or refute it, where the \
market series stands)
## Where he changed his mind
## How to use this
(three or four bullets on reading this commentator: horizon, conviction, blind spots)"""


def outlook_prompt(today: str, rows: list[str]) -> str:
    return f"Today: {today}\n\nTheses (one per line):\n\n" + "\n".join(rows)
