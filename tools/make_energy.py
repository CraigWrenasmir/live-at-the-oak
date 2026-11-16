#!/usr/bin/env python3
"""Energy curves for the stage lights.

Reads each song's mp3 and writes charts/energy/<slug>.json with two
curves sampled every 0.25s, each normalised 0..1:

  e   overall loudness (smoothed) - how big the room should feel
  lo  low-band punch (kick/bass)  - how hard the lights should pump

The game loads these if present and falls back to note density if not.
Charts are never touched, so max scores and the leaderboard are unaffected.

Usage: make_energy.py [slug ...]     (no args = every song in setlist.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parent.parent
STEP = 0.25


def curve(y, sr, smooth_s):
    hop = int(sr * STEP)
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop)[0]
    k = max(1, int(round(smooth_s / STEP)))
    if k > 1:
        rms = np.convolve(rms, np.ones(k) / k, mode="same")
    lo, hi = np.percentile(rms, 5), np.percentile(rms, 98)
    return np.clip((rms - lo) / max(hi - lo, 1e-9), 0, 1)


def main():
    setlist = json.loads((ROOT / "charts" / "setlist.json").read_text())
    want = set(sys.argv[1:])
    out_dir = ROOT / "charts" / "energy"
    out_dir.mkdir(exist_ok=True)
    for song in setlist:
        slug = song["slug"]
        if want and slug not in want:
            continue
        y, sr = librosa.load(ROOT / song["audio"], sr=22050, mono=True)
        sos = butter(4, 160, btype="low", fs=sr, output="sos")
        low = sosfiltfilt(sos, y)
        e = curve(y, sr, 2.0)
        lo = curve(low, sr, 0.5)
        data = {"step": STEP,
                "e": [round(float(v), 2) for v in e],
                "lo": [round(float(v), 2) for v in lo]}
        (out_dir / f"{slug}.json").write_text(json.dumps(data, separators=(",", ":")))
        print(f"{slug}: {len(e)} samples, mean energy {e.mean():.2f}")


if __name__ == "__main__":
    main()
