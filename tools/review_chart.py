#!/usr/bin/env python3
"""Review a chart against the song: is each tile on the beat, and does the
chart follow one instrument or hop between them?

These songs are sequenced at a strict tempo, so the beat grid (fitted from the
drum stem) is the ruler. For every tile it reports:

  on grid     within 12 ms of a 16th (or triplet) position. Tight.
  near        12 to 25 ms away. Playable but feels slightly off.
  off         more than 25 ms from any grid position.

and for the chart as a whole:

  hops/min    how often the next tile belongs to a different instrument than
              the one before (each tile is matched to the stem with the
              closest note start). High numbers feel arbitrary to play.
  lanes       share of tiles per lane.

Usage: review_chart.py [--drafts] [slug ...]
"""
import json
import sys
from collections import Counter

import numpy as np

from chartlib import ROOT, SR, load, stem_paths
from make_chart_v6 import Grid, detect


def review(slug, chart_dir):
    base = json.loads((ROOT / "charts" / f"{slug}.json").read_text())
    stems = {k: load(p) for k, p in stem_paths(slug).items()}
    duration = len(stems["drums"]) / SR
    on = {"drums": detect(stems["drums"]), "lead": detect(stems["other"] + stems["vocals"]), "bass": detect(stems["bass"])}
    ref = on["drums"] if len(on["drums"][0]) >= 60 else (np.concatenate([v[0] for v in on.values()]), np.concatenate([v[1] for v in on.values()]))
    grid = Grid(ref[0], ref[1], float(base["bpm"]), duration)
    rows = {}
    for diff, name in (("standard", f"{slug}.json"), ("hard", f"{slug}-hard.json")):
        f = chart_dir / name
        if not f.exists():
            continue
        notes = sorted(json.loads(f.read_text())["notes"], key=lambda n: n["t"])
        t = np.array([n["t"] for n in notes])
        resid = np.abs([grid.locate(x)[2] for x in t]) * 1000
        owner = []
        for x in t:
            d = {k: (np.abs(v[0] - x).min() if len(v[0]) else 9) for k, v in on.items()}
            k = min(d, key=d.get)
            owner.append(k if d[k] < 0.04 else "none")
        hops = sum(1 for a, b in zip(owner, owner[1:]) if a != b)
        lanes = Counter(n["lane"] for n in notes)
        rows[diff] = dict(n=len(notes), on=100 * (resid <= 12).mean(), near=100 * ((resid > 12) & (resid <= 25)).mean(),
                          off=100 * (resid > 25).mean(), hops=hops / (duration / 60),
                          none=100 * owner.count("none") / len(owner),
                          lanes=[round(100 * lanes.get(i, 0) / len(notes)) for i in range(4)])
    return grid, rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    drafts = "--drafts" in sys.argv
    chart_dir = ROOT / "charts" / "drafts" if drafts else ROOT / "charts"
    print("reviewing", "DRAFT charts (charts/drafts)" if drafts else "PUBLISHED charts (charts)")
    for song in json.loads((ROOT / "charts" / "setlist.json").read_text()):
        slug = song["slug"]
        if args and slug not in args:
            continue
        grid, rows = review(slug, chart_dir)
        print(f"\n{slug}{'  (uses triplets)' if grid.triplets else ''}")
        for diff, r in rows.items():
            print(f"  {diff:8s} {r['n']:4d} tiles | on grid {r['on']:3.0f}% | near {r['near']:3.0f}% | off {r['off']:3.0f}% | "
                  f"no note under tile {r['none']:3.0f}% | hops/min {r['hops']:4.0f} | lanes {r['lanes']}")


if __name__ == "__main__":
    main()
