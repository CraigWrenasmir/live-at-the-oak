# Wrenasmir — Live at The Oak

A retro (PSX / Guitar Hero era) rhythm game built around the *Live at The Oak* set.
Web-first; iOS wrap planned via Capacitor/Expo once the core game is solid.

## Play locally

```sh
cd ~/Live-at-The-Oak
python3 -m http.server 8041
# open http://localhost:8041
```

Keys **D F J K** (or tap the four lanes on touch). Run **Calibrate timing**
once per device — the offset is stored in localStorage.

## Architecture

- `index.html` — the whole game. All gameplay time derives from
  `AudioContext.currentTime`; rendering is a pure function of song position,
  so dropped frames can never desync judgement. Internal render is 640×360
  upscaled with `image-rendering: pixelated` for the PSX look.
- `charts/*.json` — note charts: `{bpm, beatOffset, duration, lanes, notes:[{t, lane}]}`.
- `tools/make_chart.py` — chart generator v2 (librosa + scipy): band-split
  onsets — kick (<140Hz) → lane 0, snare (140–2500Hz) → lanes 1/2, hats
  (>4kHz) → lane 3 — snapped to a 16th grid; quiet stretches with energy
  become chains of hold notes (`len` in seconds) through to the end of song.
  ```sh
  .venv/bin/python tools/make_chart.py audio/Song.mp3 charts/song.json [min_gap] [floor_pct] [--no-hats]
  # standard: 0.26 55 --no-hats — hard: 0.14 30
  ```

## Roadmap

1. ✅ Core timing engine + playable highway (Crafluropi, Standard/Hard)
2. Chart editor (waveform, scrub, place/move notes, instant playtest)
3. Low-poly Wrenasmir + Oak stage in Blender (via MCP) → glTF → Three.js scene
4. Retro post shader (dither, chromatic aberration, VHS glitch banner)
5. Menus / full set list, star power, hold notes
6. Capacitor/Expo wrap → TestFlight → App Store

## Stage lights follow the song

`tools/make_energy.py` reads each mp3 and writes `charts/energy/<slug>.json`
(overall loudness and low-end punch, four samples a second). The game uses
these to drive the room: house lights, beams, festoons, PA woofers, crowd.
Charts are not touched, so max scores and the leaderboard are unaffected.

    .venv/bin/python tools/make_energy.py            # every song
    .venv/bin/python tools/make_energy.py mabon      # one song

Re-run it only if a song's audio file changes.

## Charts v6 and reviewing where the tiles land

`tools/make_chart_v6.py` writes draft charts to `charts/drafts/` (play them
with `/?draft`). It charts one instrument at a time (the lead line when there
is one, otherwise the drum groove), puts sequenced notes exactly on the song's
fitted beat grid, and uses fixed lane rules. Published charts are not touched.

    .venv-ml/bin/python tools/analyse_beats.py         # once: bar length and downbeats (Beat This!)
    .venv-ml/bin/python tools/analyse_drums.py         # once: kick/snare/hat/tom/cymbal (ADTOF, non-commercial weights)
    .venv/bin/python tools/make_chart_v6.py            # all songs
    .venv/bin/python tools/find_gaps.py --drafts       # any stretch with nothing to play while the song is audible
    .venv/bin/python tools/review_chart.py             # measure published charts
    .venv/bin/python tools/review_chart.py --drafts    # measure the drafts
    .venv/bin/python tools/render_audit.py mabon 75 30 # song + chart as clicks (drafts; --base for published)

In the game, add `?ticks` to hear a click on every tile, e.g.
`/?demo=mabon&at=75&draft&ticks` (bot plays the draft, clicks on) or
`/?draft&ticks` to play it yourself.

`.venv-ml` is a second Python 3.11 environment (`uv venv --python 3.11 .venv-ml`,
then `uv pip install torch torchaudio librosa beat_this`) used only for
`analyse_beats.py`. Its output in `analysis/` tells v6 the bar length (Spinet
Destroiet is in three; Rdst Gm is felt in half-time). v6 still runs without it.
