#!/usr/bin/env python3
"""Chart generator v6 - one instrument at a time, on the song's own grid.

What v5 got right: every tile is a real hit from an isolated stem.
What made v5 charts feel arbitrary, and what v6 does instead:

  v5 mixed kick, snare, melody and bass tiles into one stream and let a
     "first one wins" spacing filter decide which survived.
  v6 decides bar by bar which instrument you are playing (the lead line if
     there is one, otherwise the drum groove, otherwise the bass) and only
     charts that instrument. Changes of instrument are held for at least
     two bars.

  v5 gave snares alternating lanes, re-laned long runs, and dropped every
     other tile in the intro.
  v6 uses fixed, learnable lanes. Drums: kick = lane 0, snare = lane 2,
     hats = lane 3 (hard). Melody and bass: higher pitch = further right,
     worked out from the notes in that phrase, so a repeated riff always
     looks the same.

  v5 placed tiles at the raw detected time (a 12 ms analysis frame), and
     melody tiles at the first frame the pitch tracker locked on, which is
     late by a varying amount.
  v6 fits the song's tempo grid from the drum stem (tracking any slow drift
     in 20 s windows) and puts every hit that belongs to the grid exactly on
     it. Hits that are clearly off the grid (swing, pushed notes) keep their
     own time. All instruments use the same onset detector, so melody and
     drum tiles share one timing reference.

  v5 filled quiet gaps with hold notes on the grid whether or not anything
     started there.
  v6 only makes a hold from a real note that actually sustains.

The absolute timing reference is unchanged from v5 (stem timeline, same
detector), so the game's measured audio offset still applies.

Writes charts/drafts/<slug>.json and <slug>-hard.json. Play them with
/?draft. Published charts are not touched.

Usage: make_chart_v6.py [slug ...]
"""
import json
import sys
from collections import Counter

import numpy as np
import librosa

from chartlib import ROOT, SR, load, loudness, stem_paths

HOP = 512
BAR = 16                      # slots per bar (16ths)


def detect(y):
    """Onsets (times, strengths). Checked against the songs' strict tempo
    grids: on-grid hits land within about 4-8 ms of each other."""
    if np.abs(y).max() < 1e-3:
        return np.array([]), np.array([])
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    fr = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP)
    return librosa.frames_to_time(fr, sr=SR, hop_length=HOP), env[fr]


def rank(x):
    """Percentile rank 0..1 of each value within its own array."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.ones(len(x))
    return x.argsort().argsort() / (len(x) - 1)


def circ_phase(times, weights, slot):
    ph = (times % slot) / slot * 2 * np.pi
    z = np.sum(weights * np.exp(1j * ph)) / max(weights.sum(), 1e-9)
    return np.abs(z), (np.angle(z) / (2 * np.pi) * slot) % slot


class Grid:
    """The song's beat grid. The phase is tracked in 20 s windows so a tiny
    tempo mismatch never accumulates. Positions within a beat are 16ths, plus
    8th-triplets for songs that use them."""

    def __init__(self, times, strengths, bpm_guess, duration):
        while 60 / bpm_guess / 4 > 0.16:        # very slow songs: count in double time
            bpm_guess *= 2
        strong = strengths >= np.percentile(strengths, 40)
        t, w = times[strong], strengths[strong]
        best = (-1, bpm_guess)
        for bpm in np.arange(bpm_guess - 0.08, bpm_guess + 0.08, 0.001):
            R, _ = circ_phase(t, w, 60 / bpm / 4)
            if R > best[0]:
                best = (R, bpm)
        self.R, self.bpm = best
        self.beat = 60 / self.bpm
        self.slot = self.beat / 4
        _, self.off0 = circ_phase(t, w, self.slot)
        centres, offs = [], []
        for c in np.arange(10, max(duration, 20), 10):
            m = (t >= c - 10) & (t < c + 10)
            if m.sum() < 12:
                continue
            R, o = circ_phase(t[m], w[m], self.slot)
            if R < 0.5:
                continue
            centres.append(c); offs.append((o - self.off0 + self.slot / 2) % self.slot - self.slot / 2)
        self.centres = np.array(centres) if centres else np.array([0.0])
        self.devs = np.array(offs) if offs else np.array([0.0])
        self.drift_ms = float(np.ptp(self.devs) * 1000)
        self.fracs = [0.0, 0.25, 0.5, 0.75]
        # does the song use triplets? count strong hits that sit on a third of
        # a beat and nowhere near a 16th
        near3 = 0
        for x in t:
            f = ((x - self.off(x)) / self.beat) % 1.0
            d16 = min(abs(f - q) for q in (0, .25, .5, .75, 1.0)) * self.beat
            d3 = min(abs(f - q) for q in (1 / 3, 2 / 3)) * self.beat
            if d3 < 0.012 and d16 > 0.02:
                near3 += 1
        self.triplets = near3 / max(len(t), 1) > 0.08
        if self.triplets:
            self.fracs = [0.0, 0.25, 1 / 3, 0.5, 2 / 3, 0.75]
        self.tol = 0.016 if self.triplets else 0.022

    def off(self, t):
        return self.off0 + np.interp(t, self.centres, self.devs)

    def locate(self, t, bias=0.0):
        """Nearest grid position to t: (position in beats, its time, t - time)."""
        o = self.off(t)
        bp = (t - bias - o) / self.beat
        bi = np.floor(bp)
        f = bp - bi
        q = min(self.fracs + [1.0], key=lambda q: abs(f - q))
        pos = bi + q
        tq = o + pos * self.beat
        return float(pos), float(tq), float(t - bias - tq)


def classify_drums(y, times):
    S = np.abs(librosa.stft(y, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=SR)
    lo = S[freqs < 150].mean(axis=0)
    mid = S[(freqs >= 200) & (freqs < 2500)].mean(axis=0)
    hi = S[freqs >= 6000].mean(axis=0)
    out = []
    for t in times:
        f = int(t * SR / HOP)
        a, b = max(0, f - 1), min(len(lo), f + 4)
        e_lo, e_mid, e_hi = lo[a:b].max(), mid[a:b].max(), hi[a:b].max()
        if e_lo > 1.5 * e_mid and e_lo > 3 * e_hi:
            out.append("kick")
        elif e_hi > 2.0 * e_mid and e_lo < 0.5 * e_mid:
            out.append("hat")
        elif e_lo > e_mid:
            out.append("kick")
        else:
            out.append("snare")
    return out


class PitchMap:
    """Strongest pitch just after a given moment, as a MIDI note number. Works
    on chords and synth patches where a monophonic tracker gives up."""

    def __init__(self, y, fmin, octaves):
        self.ok = np.abs(y).max() >= 1e-3
        self.base = librosa.hz_to_midi(fmin)
        self.C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=fmin, n_bins=octaves * 12,
                                    bins_per_octave=12)) if self.ok else None

    def at(self, times):
        out = []
        for t in times:
            if not self.ok:
                out.append(60.0); continue
            a = int((t + 0.02) * SR / HOP); b = int((t + 0.13) * SR / HOP) + 1
            seg = self.C[:, a:min(b, self.C.shape[1])]
            out.append(self.base + (int(seg.mean(axis=1).argmax()) if seg.size else 0))
        return np.array(out)


def sustain_of(rms, rms_t, t):
    """How long a note rings: time until its level falls below 35 % of its
    opening level."""
    a = np.searchsorted(rms_t, t + 0.02); b = np.searchsorted(rms_t, t + 0.1)
    if b <= a or b >= len(rms):
        return 0.0
    peak = rms[a:b + 1].max()
    if peak <= 0:
        return 0.0
    below = np.where(rms[b:] < 0.35 * peak)[0]
    return float(rms_t[b + below[0]] - t) if len(below) else float(rms_t[-1] - t)


def build(slug):
    base_chart = json.loads((ROOT / "charts" / f"{slug}.json").read_text())
    stems = {k: load(p) for k, p in stem_paths(slug).items()}
    duration = len(stems["drums"]) / SR
    lead_y = stems["other"] + stems["vocals"]

    d_t, d_s = detect(stems["drums"])
    l_t, l_s = detect(lead_y)
    b_t, b_s = detect(stems["bass"])
    ref_t, ref_s = (d_t, d_s) if len(d_t) >= 60 else (np.concatenate([d_t, l_t, b_t]), np.concatenate([d_s, l_s, b_s]))
    grid = Grid(ref_t, ref_s, float(base_chart["bpm"]), duration)
    beat, slot = grid.beat, grid.slot

    kinds = np.array(classify_drums(stems["drums"], d_t)) if len(d_t) else np.array([])
    events = []
    loose = []           # pitched detections that missed the grid; only used to fill holes
    stats = {}
    pitch_lead = PitchMap(lead_y, librosa.note_to_hz("C2"), 6)
    pitch_bass = PitchMap(stems["bass"], librosa.note_to_hz("C1"), 4)

    def add(times, strengths, kind, midis=None, pitched=False):
        """Pitched voices are sequenced, so a detection that is not on the grid
        is a false alarm (a filter sweep, an echo, a separation artefact) and is
        dropped. Drum hits off the grid are real (flams, swung ghosts): strong
        ones keep their own time."""
        if not len(times):
            stats[kind] = (0, 0); return
        r = rank(strengths)
        bias = 0.0
        if pitched:                              # slow attacks are detected late: centre them
            res = np.array([grid.locate(t)[2] for t in times])
            near = np.abs(res) < 0.03
            bias = float(np.median(res[near])) if near.sum() > 20 else 0.0
        kept = 0
        for i, t in enumerate(times):
            pos, tq, resid = grid.locate(t, bias)
            on = abs(resid) <= grid.tol
            if not on and (pitched or r[i] < 0.5):
                if pitched and abs(resid) <= 0.06:
                    loose.append(dict(t=float(t), pos=pos, tq=tq, on=True, s=float(r[i]) * 0.6, kind=kind,
                                      midi=float(midis[i]), rep=False))
                continue
            kept += 1
            events.append(dict(t=float(t), pos=pos if on else (t - grid.off(t)) / beat, tq=tq if on else float(t),
                               on=on, s=float(r[i]), kind=kind, midi=None if midis is None else float(midis[i])))
        stats[kind] = (len(times), kept)

    # Drums. If ADTOF has transcribed the kit (tools/analyse_drums.py) use it:
    # it separates kick, snare, hi-hat, tom and cymbal far better than the
    # three-band guess below, and its hits sit tighter on the grid. Its times
    # run a constant ~16 ms early against our reference, so they are shifted
    # onto it; loudness comes from the drum stem's own onset curve.
    ad_file = ROOT / "analysis" / f"{slug}.drums.json"
    if ad_file.exists():
        ad = json.loads(ad_file.read_text())
        env = librosa.onset.onset_strength(y=stems["drums"], sr=SR, hop_length=HOP)
        allt = np.array(sorted(t for v in ad.values() for t in v))
        res = np.array([grid.locate(t)[2] for t in allt]) if len(allt) else np.array([0.0])
        near = np.abs(res) < 0.03
        shift = -float(np.median(res[near])) if near.sum() > 20 else 0.0
        for src, kd in (("kick", "kick"), ("snare", "snare"), ("tom", "tom"), ("hihat", "hat"), ("cymbal", "hat")):
            t = np.array(ad.get(src, [])) + shift
            if not len(t):
                continue
            f = np.clip((t * SR / HOP).astype(int), 0, len(env) - 1)
            st_ = np.array([env[max(0, i - 2): i + 4].max() for i in f])
            add(t, st_, kd if src != "cymbal" else "cym")
        for e in events:                       # cymbals chart like hats
            if e["kind"] == "cym":
                e["kind"] = "hat"
        drum_src = "ADTOF"
    else:
        for kd in ("kick", "snare", "hat"):
            m = kinds == kd
            add(d_t[m], d_s[m], kd)
        drum_src = "band guess"
    add(l_t, l_s, "lead", pitch_lead.at(l_t), pitched=True)
    add(b_t, b_s, "bass", pitch_bass.at(b_t), pitched=True)

    # one event per grid position per kind
    uniq = {}
    for e in events:
        key = (e["kind"], round(e["pos"] * 12))
        if key not in uniq or e["s"] > uniq[key]["s"]:
            uniq[key] = e
    events = sorted(uniq.values(), key=lambda e: e["tq"])

    # Bar length and where bars start. Beat This! (tools/analyse_beats.py)
    # hears the beat the way a listener does: it knows a song in three, and
    # one felt at half the sequencer tempo. Without it, assume 4 and let the
    # kick and snare vote for beat 1.
    BB = 4
    beat0 = None
    bt_file = ROOT / "analysis" / f"{slug}.beats.json"
    if bt_file.exists():
        bt = json.loads(bt_file.read_text())
        if len(bt["downbeats"]) > 8 and len(bt["beats"]) > 16:
            felt = float(np.median(np.diff(bt["beats"])))
            per_bar = int(round(np.median(np.diff(bt["downbeats"])) / felt))
            ratio = 2 if felt / beat > 1.5 else 1                 # half-time feel
            if per_bar in (3, 4):
                BB = per_bar * ratio
                votes = Counter(int(round(grid.locate(t)[0])) % BB for t in bt["downbeats"])
                beat0 = votes.most_common(1)[0][0]
    if beat0 is None:
        score = np.zeros(BB)
        for e in events:
            if e["on"] and abs(e["pos"] - round(e["pos"])) < 1e-6:
                b = int(round(e["pos"]))
                if e["kind"] == "kick":
                    score[b % BB] += 1 + e["s"]
                if e["kind"] == "snare":
                    score[(b - 1) % BB] += 0.5; score[(b - 3) % BB] += 0.5
        beat0 = int(score.argmax()) if score.any() else 0
    for e in events:
        e["bar"] = int(np.floor((e["pos"] - beat0) / BB))
    # loops repeat: a note that also appears 1, 2 or 4 bars away is confirmed
    have = set((e["kind"], round(e["pos"] * 12)) for e in events if e["on"])
    for e in events:
        p = round(e["pos"] * 12)
        e["rep"] = e["on"] and any((e["kind"], p + d * BB * 12) in have for d in (-4, -2, -1, 1, 2, 4))
    n_bars = max((e["bar"] for e in events), default=0) + 1

    def bar_levels(y):
        r = librosa.feature.rms(y=y, hop_length=HOP)[0]
        rt = librosa.times_like(r, sr=SR, hop_length=HOP)
        lv = np.zeros(n_bars)
        for b in range(n_bars):
            t0 = grid.off0 + (beat0 + BB * b) * beat; m = (rt >= t0) & (rt < t0 + BB * beat)
            lv[b] = r[m].mean() if m.any() else 0
        ref = np.percentile(lv[lv > 0], 90) if (lv > 0).any() else 1
        return lv / max(ref, 1e-9), r, rt
    L_lead, lead_rms, rms_t = bar_levels(lead_y)
    L_drum, _, _ = bar_levels(stems["drums"])
    L_bass, bass_rms, _ = bar_levels(stems["bass"])

    def solid(e):                 # worth charting: clearly struck, or part of a repeating figure
        if e["kind"] in ("kick", "snare", "tom", "hat"):
            return e["s"] >= 0.12
        return e["s"] >= 0.55 or (e["rep"] and e["s"] >= 0.15)
    by_bar = {}
    for e in events:
        if e["bar"] >= 0 and solid(e):
            by_bar.setdefault(e["bar"], []).append(e)

    # Is there a clear riff? Compare each bar's pattern of pitched notes with
    # the bars either side. A sequenced riff repeats; stray detections do not.
    def riff(kind):
        pats = [frozenset(round((e["pos"] - beat0 - BB * b) * 12) for e in by_bar.get(b, []) if e["kind"] == kind)
                for b in range(n_bars)]
        out = np.zeros(n_bars)
        for b in range(n_bars):
            sims = []
            for o in (b - 2, b - 1, b + 1, b + 2):
                if 0 <= o < n_bars and (pats[b] or pats[o]):
                    sims.append(len(pats[b] & pats[o]) / len(pats[b] | pats[o]))
            out[b] = max(sims) if sims else 0
        return out
    riff_lead, riff_bass = riff("lead"), riff("bass")
    RIFF_MIN = 0.45

    voice = []
    for b in range(n_bars):
        evs = by_bar.get(b, [])
        n_lead = sum(1 for e in evs if e["kind"] == "lead") if riff_lead[b] >= RIFF_MIN else 0
        n_drum = sum(1 for e in evs if e["kind"] in ("kick", "snare", "tom"))
        n_bass = sum(1 for e in evs if e["kind"] == "bass") if riff_bass[b] >= RIFF_MIN else 0
        if n_lead >= 3 and L_lead[b] >= 0.3:
            voice.append("lead")
        elif n_drum >= 2 and L_drum[b] >= 0.2:
            voice.append("drums")
        elif n_bass >= 2 and L_bass[b] >= 0.3:
            voice.append("bass")
        elif n_lead >= 1 and L_lead[b] >= 0.3:
            voice.append("lead")
        elif n_drum >= 1:
            voice.append("drums")
        elif sum(1 for e in evs if e["kind"] == "lead") >= 2 and L_lead[b] >= 0.3:
            voice.append("lead")          # no drums and no clear riff, but something is playing: follow it
        elif sum(1 for e in evs if e["kind"] == "bass") >= 2 and L_bass[b] >= 0.3:
            voice.append("bass")
        else:
            voice.append(None)
    # loop-based music changes in four-bar blocks, so the instrument you play
    # is decided per block: the bars vote, and a tie keeps what you had
    prev = None
    for b0 in range(0, n_bars, 4):
        votes = Counter(v for v in voice[b0:b0 + 4] if v is not None)
        if not votes:
            prev = None
            continue
        top = votes.most_common()
        win = prev if prev in votes and votes[prev] == top[0][1] else top[0][0]
        for b in range(b0, min(b0 + 4, n_bars)):
            if voice[b] is not None or len(votes) and sum(votes.values()) >= 3:
                voice[b] = win
        prev = win

    # ------------------------------------------------------------------
    # No holes. After the main pass, any stretch of 2 s or more with nothing
    # to play while the song is audible gets filled, trying the most
    # trustworthy evidence first and only falling back when a hole remains:
    #   1. notes on the grid that the main pass passed over (weak, or not the
    #      block's chosen instrument)
    #   2. pitched detections that sat just off the grid, pulled onto it
    #   3. a direct test of every grid position in the loudest stem: does the
    #      sound step up here?
    #   4. held notes for sustained sound with no clear attacks, one per bar
    #   5. a tile on each beat, if all else fails
    # Each hole is filled from one instrument family, the one loudest there.
    GAP_MIN = 2.0
    AUDIBLE = 0.08                # fraction of the song's reference loudness
    FAM = {"kick": "drums", "snare": "drums", "tom": "drums", "hat": "drums", "lead": "lead", "bass": "bass"}
    for e in loose:
        e["bar"] = int(np.floor((e["pos"] - beat0) / BB))
    mix_t, mix_r, mix_ref, _ = loudness(slug)
    k_s = max(1, int(0.4 * SR / 2048))
    mix_s = np.convolve(mix_r, np.ones(k_s) / k_s, mode="same")
    stem_r = {"lead": lead_rms, "bass": bass_rms,
              "drums": librosa.feature.rms(y=stems["drums"], hop_length=HOP)[0]}
    stem_ref = {k: np.percentile(v, 90) + 1e-9 for k, v in stem_r.items()}
    stem_y = {"lead": lead_y, "bass": stems["bass"], "drums": stems["drums"]}
    act_cache = {}

    def slot_scores(fam, a, b, step):
        """How sharply the stem's sound steps up at each grid position in [a, b]."""
        if fam not in act_cache:
            env = librosa.onset.onset_strength(y=stem_y[fam], sr=SR, hop_length=256)
            act_cache[fam] = (env, librosa.times_like(env, sr=SR, hop_length=256), np.percentile(env, 90))
        env, et, p90 = act_cache[fam]
        out = []
        pos = np.ceil(((a - grid.off(a)) / beat) / step) * step
        while True:
            t = grid.off(a) + pos * beat
            if t >= b:
                break
            w = (et >= t - 0.02) & (et <= t + 0.035); m = (et >= t + slot * 0.35) & (et <= t + slot * 0.7)
            if w.any():
                out.append((float(pos), float(t), float(env[w].max() - (np.median(env[m]) if m.any() else 0)) / p90))
            pos += step
        return out

    def hold_for(e, nxt):
        """Length of the hold a pitched tile earns, 0 for a tap."""
        if e.get("force_len"):
            return e["force_len"]
        if e["voice"] not in ("lead", "bass"):
            return 0.0
        gap = nxt - e["tq"]
        if gap < max(6 * slot, 0.7):
            return 0.0
        sus = sustain_of(lead_rms if e["voice"] == "lead" else bass_rms, rms_t, e["t"])
        ln = np.floor(min(sus, gap - 2 * slot, 32 * slot) / slot) * slot
        return float(ln) if ln >= 4 * slot else 0.0

    def audible_holes(seq):
        """(start, end) of every stretch with nothing to play while the song is audible."""
        seq = sorted(seq, key=lambda e: e["tq"])
        raw, reach = [], 0.0
        for i, e in enumerate(seq):
            if e["tq"] - reach >= GAP_MIN:
                raw.append((reach, e["tq"]))
            nxt = seq[i + 1]["tq"] if i + 1 < len(seq) else duration
            reach = max(reach, e["tq"] + hold_for(e, nxt))
        if duration - reach >= GAP_MIN:
            raw.append((reach, duration))
        out = []
        for a, b in raw:
            m = (mix_t >= a) & (mix_t <= b)
            on = mix_s[m] >= AUDIBLE * mix_ref
            if not on.any():
                continue
            tt = mix_t[m]
            first, last = int(np.argmax(on)), int(len(on) - 1 - np.argmax(on[::-1]))
            # trim silence off both ends; short breaths inside still count as the song playing
            if tt[last] - tt[first] >= GAP_MIN * 0.9 and on[first:last + 1].mean() >= 0.5:
                out.append((float(max(a, tt[first] - 0.05)), float(min(b, tt[last] + 0.05))))
        return out

    def fam_order(a, b):
        m = (rms_t >= a) & (rms_t <= b)
        lv = {k: float(np.median(v[:len(rms_t)][m]) / stem_ref[k]) if m.any() else 0 for k, v in stem_r.items()}
        return [k for k in sorted(lv, key=lambda k: -lv[k]) if lv[k] >= 0.05], lv

    def fill_gaps(kept, diff, min_space):
        log = Counter()
        allowed = ("kick", "snare", "tom", "lead", "bass") + (("hat",) if diff == "hard" else ())

        def free(t, extra=()):
            return all(abs(t - k["tq"]) >= min_space * 0.97 for k in kept) and \
                   all(abs(t - x) >= min_space * 0.97 for x in extra)

        def put(cands, a, b, tier):
            n = 0
            for e in sorted(cands, key=lambda e: -e["w"]):
                if a < e["tq"] < b and free(e["tq"]):
                    kept.append(e); n += 1
            log[tier] += n
            return n

        for tier in (1, 2, 3, 4, 5):
            holes = audible_holes(kept)
            if not holes:
                break
            for a, b in holes:
                fams, lv = fam_order(a, b)
                lo, hi = (a + min_space if a > 0.05 else a), b - min_space
                if tier == 1:
                    for fam in fams or ["drums", "lead", "bass"]:
                        c = [dict(e, voice=fam, w=e["s"] + (0.35 if e["pos"] % 1.0 < 1e-6 else 0))
                             for e in events if lo < e["tq"] < hi and e["kind"] in allowed and FAM[e["kind"]] == fam and e["s"] >= 0.05]
                        if len(c) >= max(2, (b - a) / 2.5) and put(c, lo, hi, 1):
                            break
                elif tier == 2:
                    for fam in [f for f in fams if f != "drums"]:
                        c = [dict(e, voice=fam, w=e["s"]) for e in loose if lo < e["tq"] < hi and e["kind"] == fam and e["s"] >= 0.12]
                        if c and put(c, lo, hi, 2):
                            break
                elif tier == 3:
                    for fam in fams:
                        sc = slot_scores(fam, lo, hi, 0.5 if diff == "standard" else 0.25)
                        if not sc:
                            continue
                        vals = np.array([v for _, _, v in sc])
                        thr = max(0.3, float(np.median(vals) + 1.5 * np.median(np.abs(vals - np.median(vals)))))
                        pm = pitch_lead if fam != "bass" else pitch_bass
                        c = []
                        for pos, t, v in sc:
                            if v >= thr:
                                c.append(dict(t=t, pos=pos, tq=t, on=True, s=min(1.0, v / 2), w=v, rep=False,
                                              kind="kick" if fam == "drums" else fam, voice=fam,
                                              midi=float(pm.at([t])[0]), bar=int(np.floor((pos - beat0) / BB))))
                        if c and put(c, lo, hi, 3):
                            break
                elif tier == 4:
                    fam = next((f for f in fams if f != "drums"), None)
                    if fam is None:
                        continue
                    pm = pitch_lead if fam == "lead" else pitch_bass
                    # one held note per bar, starting on the bar line (or the first beat inside the hole)
                    pos = np.ceil((lo + 0.05 - grid.off(lo)) / beat)
                    n = 0
                    while True:
                        t = grid.off(lo) + pos * beat
                        nxt_bar = (np.floor((pos - beat0) / BB) + 1) * BB + beat0
                        end = min(grid.off(lo) + nxt_bar * beat, hi)
                        ln = np.floor((end - t - 2 * slot) / slot) * slot
                        if t >= hi - 4 * slot:
                            break
                        if ln >= 4 * slot and free(t):
                            kept.append(dict(t=float(t), pos=float(pos), tq=float(t), on=True, s=0.3, w=0, rep=False,
                                             kind=fam, voice=fam, midi=float(pm.at([t + 0.1])[0]), force_len=round(float(ln), 3),
                                             bar=int(np.floor((pos - beat0) / BB))))
                            n += 1
                        pos = nxt_bar
                    log[4] += n
                else:
                    step = 1 if beat >= 0.4 else 2
                    pos = np.ceil(((lo - grid.off(lo)) / beat) / step) * step
                    n = 0
                    while True:
                        t = grid.off(lo) + pos * beat
                        if t >= hi:
                            break
                        if free(t):
                            kept.append(dict(t=float(t), pos=float(pos), tq=float(t), on=True, s=0.3, w=0, rep=False, kind="kick",
                                             voice="drums", midi=None, bar=int(np.floor((pos - beat0) / BB))))
                            n += 1
                        pos += step
                    log[5] += n
            kept.sort(key=lambda e: e["tq"])
        log["left"] = len(audible_holes(kept))
        return kept, log

    filled = {}
    charts = {}
    for diff in ("standard", "hard"):
        min_space = 0.18 if diff == "standard" else 0.09
        cands = []
        for b in range(n_bars):
            v = voice[b]
            if v is None:
                continue
            kset = {"lead": ("lead",), "bass": ("bass",),
                    "drums": ("kick", "snare", "tom") if diff == "standard" else ("kick", "snare", "tom", "hat")}[v]
            for e in by_bar.get(b, []):
                if e["kind"] in kset:
                    f = e["pos"] % 1.0
                    # standard keeps the drum part to its backbone: hits on the
                    # beat, plus off-beat hits only when they are clearly accented
                    if diff == "standard" and v == "drums" and f > 1e-6 and e["s"] < 0.55:
                        continue
                    w = (e["s"] + (0.5 if e["kind"] in ("kick", "snare", "tom") else 0) + (0.2 if e["rep"] else 0)
                         + (0.35 if f < 1e-6 else 0.2 if abs(f - 0.5) < 1e-6 else 0))
                    cands.append(dict(e, voice=v, w=w))
        # the most important hits claim their place first; anything closer
        # than the difficulty's minimum spacing to a kept tile is left out
        kept = []
        taken = []
        BODY = ("kick", "snare", "tom")
        for e in sorted(cands, key=lambda e: -e["w"]):
            clash = [k for k in kept if abs(e["tq"] - k["tq"]) < min_space * 0.97]
            if clash:
                # hard: kick and snare (or tom) landing together are played together
                same = [k for k in clash if abs(e["tq"] - k["tq"]) < 1e-6]
                if not (diff == "hard" and len(clash) == 1 and same and e["kind"] in BODY
                        and same[0]["kind"] in BODY and e["kind"] != same[0]["kind"]
                        and (e["kind"] == "kick") != (same[0]["kind"] == "kick")):
                    continue
            kept.append(e)
        kept.sort(key=lambda e: e["tq"])
        kept, fill_log = fill_gaps(kept, diff, min_space)
        filled[diff] = fill_log

        # lanes. Drums are fixed; pitched voices are ranked within each phrase
        # (a run of up to 4 bars on the same voice)
        # drums read like a kit split across two hands: the kick walks the two
        # left lanes beat by beat, the backbeat snare is lane 2, and anything
        # the right hand plays off the beat (fills, hats) is lane 3
        def drum_lane(e):
            if e["kind"] == "kick":
                return int(np.floor((e["pos"] - beat0) / (2 if BB == 8 else 1))) % 2
            if e["kind"] == "snare":
                return 2 if e["pos"] % 1.0 < 1e-6 else 3
            if e["kind"] == "tom":
                return 2 if e["pos"] % 1.0 < 0.5 else 3       # fills roll across the right hand
            return 3
        i = 0
        while i < len(kept):
            e = kept[i]
            if e["voice"] == "drums":
                e["lane"] = drum_lane(e); i += 1
                continue
            start_bar = e["bar"] - e["bar"] % 4
            j = i
            while j < len(kept) and kept[j]["voice"] == e["voice"] and kept[j]["bar"] < start_bar + 4:
                j += 1
            phrase = kept[i:j]
            uniq_p = sorted(set(round(p["midi"]) for p in phrase))
            if len(uniq_p) == 1:
                # one repeated pitch: hands alternate, on the beat left, off it right
                for p in phrase:
                    p["lane"] = 1 if (p["pos"] % 1.0) < 0.2 or abs(p["pos"] % 1.0 - 0.5) < 0.05 and len(phrase) > 8 and round(p["pos"]) % 2 == 0 else 2
            else:
                for p in phrase:
                    r_ = uniq_p.index(round(p["midi"])) / (len(uniq_p) - 1)
                    p["lane"] = int(round(r_ * 3))
            i = j

        # holds: a pitched note that really sustains into empty space
        notes = []
        for idx, e in enumerate(kept):
            n = {"t": round(e["tq"], 3), "lane": e["lane"]}
            ln = hold_for(e, kept[idx + 1]["tq"] if idx + 1 < len(kept) else duration)
            if ln:
                n["len"] = round(float(ln), 3)
            notes.append(n)
            # big hits are doubles (hard): the strongest few accents take two lanes
            paired = any(k is not e and abs(k["tq"] - e["tq"]) < 1e-6 for k in kept[max(0, idx - 2): idx + 3])
            if diff == "hard" and e["s"] >= 0.94 and "len" not in n and not paired:
                if e["voice"] == "drums":
                    other = {0: 1, 1: 0, 2: 3, 3: 2}[e["lane"]]
                else:
                    other = e["lane"] + 1 if e["lane"] < 3 else 2
                notes.append({"t": n["t"], "lane": other})
        notes.sort(key=lambda n: (n["t"], n["lane"]))

        chart = dict(base_chart)
        chart["notes"] = notes
        chart["bpm"] = round(float(grid.bpm), 3)
        chart["beatOffset"] = round(float(grid.off0), 4)
        chart.pop("beats", None)
        chart["generator"] = "v6"
        charts[diff] = (chart, kept)

    out = ROOT / "charts" / "drafts"
    out.mkdir(exist_ok=True)
    (out / f"{slug}.json").write_text(json.dumps(charts["standard"][0], indent=1))
    (out / f"{slug}-hard.json").write_text(json.dumps(charts["hard"][0], indent=1))

    vc = Counter(v or "rest" for v in voice)
    print(f"\n{slug}: bpm {grid.bpm:.3f} (grid fit {grid.R:.2f}, phase wander {grid.drift_ms:.0f} ms"
          f"{', uses triplets' if grid.triplets else ''}), {n_bars} bars of {BB} beats"
          f"{' (half-time feel)' if BB == 8 else ''}{'' if bt_file.exists() else ' [no Beat This! data]'}, drums from {drum_src}")
    print(f"  clear-riff bars: lead {100 * (riff_lead >= RIFF_MIN).mean():.0f}%, bass {100 * (riff_bass >= RIFF_MIN).mean():.0f}%")
    print("  detections kept (on the grid): " + ", ".join(f"{k} {b}/{a}" for k, (a, b) in stats.items()))
    print("  you play: " + ", ".join(f"{k} {100 * v // n_bars}%" for k, v in vc.most_common()))
    sw = sum(1 for a, b in zip(voice, voice[1:]) if a != b)
    runs, a = [], 0
    for b in range(1, n_bars + 1):
        if b == n_bars or voice[b] != voice[a]:
            t0 = grid.off0 + (beat0 + BB * a) * beat
            runs.append(f"{int(t0 // 60)}:{int(t0 % 60):02d} {voice[a] or 'rest'} x{b - a}")
            a = b
    print("  timeline (start, instrument, bars): " + " | ".join(runs))
    for diff, (chart, kept) in charts.items():
        ns = chart["notes"]
        lanes = Counter(n["lane"] for n in ns)
        offg = sum(1 for e in kept if not e["on"])
        fl = filled[diff]
        print(f"           hole filling: {fl[1]} passed-over notes, {fl[2]} pulled onto the grid, {fl[3]} from the grid test, "
              f"{fl[4]} held notes, {fl[5]} beat tiles | holes left: {fl['left']}")
        print(f"  {diff:8s} {len(ns):4d} tiles ({len(ns) / duration:.1f}/s) | lanes % "
              f"{[round(100 * lanes.get(i, 0) / max(len(ns), 1)) for i in range(4)]} | holds {sum(1 for n in ns if n.get('len'))} | "
              f"own-time drum hits {offg} | instrument changes {sw}")


if __name__ == "__main__":
    setlist = json.loads((ROOT / "charts" / "setlist.json").read_text())
    want = sys.argv[1:]
    for song in setlist:
        if not want or song["slug"] in want:
            build(song["slug"])
