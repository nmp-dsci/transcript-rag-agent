# Voice description: "Real Estate Market Wrap" narrator

Source: [The recession we can feel but haven't officially had — Real Estate Market Wrap](https://www.youtube.com/watch?v=4Ifj4j7uSv0)
(Tom Panos Real Estate Training, 13 min, one speaker talking to camera). Analysed 2026-12-06.

The aim is to brief a TTS model on a voice **with these qualities**. It is not a clone of the
speaker. The prompts below deliberately leave out his name; don't clone his voice or publish
output under his name without his consent.

## How each attribute was established

| Attribute | Source | Confidence |
|---|---|---|
| Pitch, intonation range, pauses, loudness, brightness, background | Measured from the audio with `scripts/voice_stats.py` | measured |
| Speaking rate | Transcript word count (overlap removed) ÷ duration | measured |
| Delivery style, fillers, phrasing | Transcript (`/api/corpus/4Ifj4j7uSv0/chunks`) | read from text |
| Accent, age | Channel and content (Sydney real estate, Australian place names and politics) | **inferred: check by ear** |

## Measured profile

| Measure | Value | What it means for TTS |
|---|---|---|
| Median pitch (F0) | **105 Hz** (p10 86, p90 135) | Adult male, mid-low register. Baritone, not a deep bass. |
| Intonation range | **7.8 semitones** p10–p90; 2.9 st local SD | Lively and varied, not monotone. Pitch lifts on key words and in the sales pitch. |
| Speaking rate | **~159 wpm** (2,063 words / 13 min) | Brisk conversational pace, a little faster than a typical audiobook read. |
| Speaking time | **97%** of the runtime | Talks almost without stopping. |
| Pauses ≥ 250 ms | **3.6 per minute**, median 0.40 s, p90 0.81 s | Short breath pauses only. Ideas run together, joined with "and" and "so". |
| Loudness range | **24 dB** p10–p90 | Punchy: stresses single words hard, then drops back down. |
| Brightness (spectral centroid) | **~1.6 kHz** | Forward and clear; not dark, muffled or breathy. |
| Background | Noise floor ~34 dB below peaks; noise-like rather than silent in the gaps | Not a studio-dry recording. Some room or ambient tone. |

## Delivery (from the transcript)

- **Persona:** an experienced industry coach giving a weekly market wrap to fellow professionals. Confident, opinionated, plain-spoken, and in charge of the topic.
- **Register:** informal spoken Australian English. Speaks straight to the audience ("Real estate agents, block that off").
- **Rhythm:** short punchy statements between longer run-on explanations. Repeats a point for emphasis: "Buyers are cautious. They're very cautious." "Once the groups are full, they are full."
- **Disfluency, natural rather than polished:** "you know" (10), "actually" (9), "so" (20), "um" (3), and restarts like "I'm not, I'm not" and "a year of two, two halves". Keep a light amount; strip it out and the voice sounds read rather than spoken.
- **Arc:** steady and analytical through the market data, then more urgent and salesy in the coaching pitch (~11:00), then wry and dismissive on politics ("for that reason, I'm doing nothing").

## TTS prompts

### Voice design (free-text models such as ElevenLabs Voice Design)

> A mature Australian man with a mid-low baritone voice, speaking at a brisk conversational pace
> of about 160 words per minute. Confident, warm and plain-spoken: a seasoned industry coach
> talking straight to camera to fellow professionals. Clear, forward tone, neither breathy nor
> booming. Lively intonation that lifts on key words and punches single words for emphasis, then
> drops back to a relaxed, matter-of-fact level. Barely pauses, with short breath breaks and ideas
> running together. Natural and unscripted, with the occasional "you know" or a restarted phrase.
> Close-mic recording in an ordinary room, not a dry studio.

### Delivery instructions (instruction-following TTS such as `gpt-4o-mini-tts`)

```text
Voice: mature Australian male, mid-low baritone, clear and forward.
Tone: confident, direct, warm; a seasoned coach briefing peers. Opinionated but not aggressive.
Pacing: brisk, ~160 wpm; minimal pauses, short breaths only; let clauses run together with "and"/"so".
Intonation: lively; lift and stress the key word in each point; repeat-for-emphasis lines land harder the second time.
Emotion: analytical on data; rising urgency on calls to action; dry and wry on politics.
Pronunciation: general Australian English.
Disfluency: keep a light, natural amount ("you know", a restarted phrase); never polished-announcer.
```

### Parameter hints (models with numeric controls)

- Speed: about 1.05–1.1× a default ~150 wpm voice, aiming for 155–165 wpm.
- Stability / variability: set toward *more expressive*. The pitch range (7.8 st) is wide for speech.
- Pitch: male preset around 100–110 Hz median. Do not pick a deep "trailer" voice.
- Pause or break tokens: at most about 0.4 s between sentences, and rarely above 0.8 s.

## Reproduce

```bash
D=$(mktemp -d) && uvx yt-dlp -x --audio-format wav -o "$D/audio.%(ext)s" "https://www.youtube.com/watch?v=4Ifj4j7uSv0"
uv run --no-project --with librosa python scripts/voice_stats.py "$D/audio.wav"
```

The audio is not committed.
