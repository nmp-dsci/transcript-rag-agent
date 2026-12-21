"""Measure the acoustic profile of a narrator from an audio file, to inform a TTS voice description.

Prints pitch (F0), pitch movement, pause rate, loudness dynamics, brightness and background
noise. Speaking rate (words per minute) comes from the transcript, not from here.

librosa is not a project dependency; run it ad hoc:

    uvx yt-dlp -x --audio-format wav -o "audio.%(ext)s" <youtube-url>   # into a scratch dir
    uv run --no-project --with librosa python scripts/voice_stats.py <scratch>/audio.wav

Do not commit the audio.
"""

from __future__ import annotations

import argparse

import librosa
import numpy as np

SR = 16_000
HOP = 320  # 20 ms
FRAME = 1024
PAUSE_MIN_S = 0.25


def _semitones(f0: np.ndarray) -> np.ndarray:
    return np.asarray(12 * np.log2(f0 / np.median(f0)))


def profile(path: str) -> dict[str, float]:
    y, sr = librosa.load(path, sr=SR, mono=True)
    dur = len(y) / sr

    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr, frame_length=FRAME, hop_length=HOP)
    v = f0[voiced & ~np.isnan(f0)]
    st = _semitones(v)
    win = int(10 * sr / HOP)
    local_sd = []
    for i in range(0, len(f0), win):
        seg = f0[i : i + win]
        seg = seg[~np.isnan(seg)]
        if len(seg) > 20:
            local_sd.append(float(_semitones(seg).std()))

    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    db = 20 * np.log10(rms + 1e-9)
    silent = db < np.percentile(db, 95) - 30
    runs: list[float] = []
    count = 0
    for s in silent:
        if s:
            count += 1
        elif count:
            runs.append(count * HOP / sr)
            count = 0
    pauses = [r for r in runs if r >= PAUSE_MIN_S]

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=FRAME, hop_length=HOP)[0]
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=FRAME, hop_length=HOP)[0]
    speech_db = db[~silent]

    return {
        "duration_s": dur,
        "f0_median_hz": float(np.median(v)),
        "f0_p10_hz": float(np.percentile(v, 10)),
        "f0_p90_hz": float(np.percentile(v, 90)),
        "f0_range_p10_p90_semitones": float(np.percentile(st, 90) - np.percentile(st, 10)),
        "f0_local_sd_semitones": float(np.median(local_sd)),
        "pauses_per_min": len(pauses) / (dur / 60),
        "pause_median_s": float(np.median(pauses)) if pauses else 0.0,
        "pause_p90_s": float(np.percentile(pauses, 90)) if pauses else 0.0,
        "speech_time_fraction": 1 - sum(pauses) / dur,
        "loudness_range_p10_p90_db": float(
            np.percentile(speech_db, 90) - np.percentile(speech_db, 10)
        ),
        "spectral_centroid_hz": float(np.median(centroid[~silent])),
        "pause_flatness": float(np.median(flatness[silent])),
        "noise_floor_db_below_peak": float(np.percentile(db, 99) - np.median(db[silent])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", help="path to a wav/mp3 file")
    args = parser.parse_args()
    for key, value in profile(args.audio).items():
        print(f"{key:30s} {value:.2f}")


if __name__ == "__main__":
    main()
