"""Shared helpers for the chart tools."""
from pathlib import Path

import librosa

ROOT = Path(__file__).resolve().parent.parent
SR = 44100


def load(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def stem_paths(slug):
    d = ROOT / "stems" / "htdemucs" / slug
    return {k: d / f"{k}.mp3" for k in ("drums", "bass", "other", "vocals")}


def loudness(slug, hop=2048):
    """Loudness of the finished recording over time: (times, rms, reference).
    The reference is the level the song sits at or above for a quarter of its
    length; "audible" everywhere means a fraction of that. One definition,
    shared by the generator and the gap scanner so they cannot disagree."""
    import numpy as np
    y = load(ROOT / "audio" / f"{slug}.mp3")
    r = librosa.feature.rms(y=y, frame_length=4096, hop_length=hop)[0]
    return librosa.times_like(r, sr=SR, hop_length=hop), r, float(np.percentile(r, 75)), len(y) / SR
