#!/usr/bin/env python3
"""Beats and downbeats for every song with Beat This! (run in .venv-ml).

Writes analysis/<slug>.beats.json: {"beats": [...], "downbeats": [...]}.
Usage: .venv-ml/bin/python tools/analyse_beats.py [slug ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from beat_this.inference import File2Beats

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)
f2b = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
want = sys.argv[1:]
for song in json.loads((ROOT / "charts" / "setlist.json").read_text()):
    slug = song["slug"]
    if want and slug not in want:
        continue
    beats, downbeats = f2b(str(ROOT / "audio" / f"{slug}.mp3"))
    (OUT / f"{slug}.beats.json").write_text(json.dumps(
        {"beats": [round(float(b), 4) for b in beats], "downbeats": [round(float(b), 4) for b in downbeats]}))
    ibi = np.diff(beats)
    print(f"{slug}: {len(beats)} beats, {len(downbeats)} downbeats, median tempo {60 / np.median(ibi):.2f} bpm, "
          f"beats per bar {np.median(np.diff(downbeats)) / np.median(ibi):.2f}")
