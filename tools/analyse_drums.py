#!/usr/bin/env python3
"""Drum kit transcription with ADTOF (run in .venv-ml).

Listens to each song's isolated drum stem and writes
analysis/<slug>.drums.json: hit times for kick, snare, tom, hihat, cymbal.
The model weights are licensed for non-commercial use.

Usage: .venv-ml/bin/python tools/analyse_drums.py [slug ...]
"""
import json
import sys
import tempfile
from pathlib import Path

import pretty_midi
from adtof_pytorch import LABELS_5, transcribe_to_midi

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)
NAMES = {35: "kick", 36: "kick", 38: "snare", 40: "snare", 47: "tom", 45: "tom", 48: "tom", 42: "hihat", 46: "hihat", 49: "cymbal", 51: "cymbal", 57: "cymbal"}
want = sys.argv[1:]
print("model classes (MIDI drum notes):", LABELS_5)
for song in json.loads((ROOT / "charts" / "setlist.json").read_text()):
    slug = song["slug"]
    if want and slug not in want:
        continue
    with tempfile.TemporaryDirectory() as td:
        mid = Path(td) / "d.mid"
        transcribe_to_midi(ROOT / "stems" / "htdemucs" / slug / "drums.mp3", mid, device="cpu")
        pm = pretty_midi.PrettyMIDI(str(mid))
    res = {k: [] for k in ("kick", "snare", "tom", "hihat", "cymbal")}
    for inst in pm.instruments:
        for n in inst.notes:
            res[NAMES.get(n.pitch, "tom")].append(round(float(n.start), 4))
    for k in res:
        res[k].sort()
    (OUT / f"{slug}.drums.json").write_text(json.dumps(res))
    print(f"{slug}: " + ", ".join(f"{k} {len(v)}" for k, v in res.items()))
