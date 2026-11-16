#!/usr/bin/env python3
"""Find stretches of a chart with nothing to play while the music is going.

A gap is the time between the end of one tile (including its hold) and the
start of the next. For each gap it reports how loud the song is there
(relative to the song's typical level) and which stems are active, so a
silent fade is easy to tell from a hole in the chart.

Usage: find_gaps.py [--drafts] [--min 3.0] [slug ...]
"""
import json
import sys

import numpy as np
import librosa

from chartlib import ROOT, SR, load, loudness, stem_paths


def gaps_of(notes, duration, min_len):
    ends = [(0.0, 0.0)] + sorted((n["t"], n["t"] + n.get("len", 0)) for n in notes) + [(duration, duration)]
    out, reach = [], 0.0
    for (t0, e0), (t1, _) in zip(ends, ends[1:]):
        reach = max(reach, e0)
        if t1 - reach >= min_len:
            out.append((reach, t1))
    return out


def levels(slug):
    t, mix, ref, duration = loudness(slug)
    st = {k: librosa.feature.rms(y=load(p), frame_length=4096, hop_length=2048)[0] for k, p in stem_paths(slug).items()}
    n = min(len(mix), *(len(v) for v in st.values()))
    return t[:n], mix[:n], {k: v[:n] for k, v in st.items()}, duration, ref


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    min_len = 3.0
    if "--min" in sys.argv:
        raw = sys.argv[sys.argv.index("--min") + 1]
        min_len = float(raw)
        args = [a for a in args if a != raw]
    cdir = ROOT / "charts" / "drafts" if "--drafts" in sys.argv else ROOT / "charts"
    total = 0
    for song in json.loads((ROOT / "charts" / "setlist.json").read_text()):
        slug = song["slug"]
        if args and slug not in args:
            continue
        t, mix, stems, duration, ref = levels(slug)
        sref = {k: np.percentile(v, 90) + 1e-9 for k, v in stems.items()}
        for diff, name in (("standard", f"{slug}.json"), ("hard", f"{slug}-hard.json")):
            f = cdir / name
            if not f.exists():
                continue
            notes = json.loads(f.read_text())["notes"]
            rows = []
            for a, b in gaps_of(notes, duration, min_len):
                m = (t >= a + 0.3) & (t <= b - 0.3)
                if not m.any():
                    continue
                lvl = float(np.median(mix[m]) / ref)
                act = {k: float(np.median(v[m]) / sref[k]) for k, v in stems.items()}
                if lvl < 0.12:
                    continue                              # silence or the tail of a fade
                rows.append((a, b, lvl, act))
            audible = sum(b - a for a, b, _, _ in rows)
            total += len(rows)
            print(f"{slug} {diff}: {len(rows)} audible gaps of {min_len:.0f}s+ ({audible:.0f}s in total)")
            for a, b, lvl, act in rows:
                who = ", ".join(f"{k} {100 * v:.0f}%" for k, v in sorted(act.items(), key=lambda x: -x[1]) if v >= 0.15)
                print(f"    {int(a // 60)}:{a % 60:04.1f} to {int(b // 60)}:{b % 60:04.1f}  ({b - a:4.1f}s)  loudness {100 * lvl:3.0f}%  active: {who or 'nothing clear'}")
    print(f"\ntotal audible gaps: {total}")


if __name__ == "__main__":
    main()
