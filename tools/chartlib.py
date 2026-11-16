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
