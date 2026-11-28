<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.svg">
  <img src="docs/banner-light.svg" width="100%" alt="Escutário: hear what is in the sound. Hear, split, measure, mark.">
</picture>

[Install](#install) • [What's inside](#what-it-is) • [Support us](https://ko-fi.com/houseofsolance)

[![Tests](https://img.shields.io/github/actions/workflow/status/SolanceLab/escutario/test.yml?branch=main&label=tests)](https://github.com/SolanceLab/escutario/actions/workflows/test.yml)
[![Release](https://img.shields.io/github/v/release/SolanceLab/escutario?label=release&color=b5893a)](https://github.com/SolanceLab/escutario/releases/latest)
[![Licence](https://img.shields.io/badge/licence-PolyForm%20Noncommercial-1c2742)](LICENSE.md)
[![Claude Code](https://img.shields.io/badge/Claude%20Code-plugin-56607c)](#install)
[![Codex](https://img.shields.io/badge/Codex-plugin-56607c)](#install)
[![macOS](https://img.shields.io/badge/macOS-tested-56607c?logo=apple&logoColor=white)](#what-you-need)
[![Linux](https://img.shields.io/badge/Linux-tested%20in%20CI-56607c?logo=linux&logoColor=white)](https://github.com/SolanceLab/escutario/actions/workflows/test.yml)
[![Windows](https://img.shields.io/badge/Windows-reported%20by%20users-7d8a6a?logo=windows&logoColor=white)](https://github.com/SolanceLab/escutario/issues)

</div>

Made by House of Solance · free for noncommercial use · credit required

> 🆕 **New in 0.3.0:** Escutário installs as a plugin for Claude Code and Codex: your AI sets it up, hears a song and opens the listening score.

<table>
<tr>
<td width="42%"><img src="docs/card.jpg" width="100%" alt="A quiet evening room where a softly glowing figure of light sits listening to an old record player, and the sound rises as thin separate threads, one gold for the voice and several navy for the instruments, drifting apart in the air."></td>
<td>

*The place of listening.* A local ear for songs: it splits a song into its parts and measures what is in the sound — pitch, held notes, vibrato, riffs (cengkok), how many voices sing at once, breath, voice texture, arrangement arrivals, key, tempo and sections — and draws it as a listening score where a listener can play the song and mark the moments and sections that move them.

Numbers, not moods: every reading carries a confidence, and the instrument never names a feeling.

</td>
</tr>
</table>

<p align="center"><img src="docs/viewer.png" width="900" alt="The listening score: arrivals, breath, voices, the voice's pitch with held notes and riffs, loudness, texture and instruments, with the playhead at 1:12."></p>

**Contents:** [Install](#install) · [What it is](#what-it-is) · [Where it fits](#where-it-fits) · [What you need](#what-you-need) · [Settings](#settings) · [Tools](#tools) · [Limits](#limits) · [How it works](#how-it-works) · [Credit and use](#credit-and-use) · [Licence](#licence) · [Support](#support)

## What it is

A listening instrument that runs on your own computer, for you and your AI: it splits a song into voice and instruments, measures what happens and when, and draws it as a score you can play back and mark.

## Where it fits

**Fits** when you want a song measured, with a confidence on every reading: pitch, held notes, vibrato, riffs, voices, breath, arrivals, key, tempo and sections, drawn as a score you can play and mark.

**Overkill** if you only want the words or a quick listen: the install downloads several gigabytes of audio libraries, and hearing a 4-minute song takes a few minutes.

## What you need

Escutário runs on your own computer, not in the cloud. You need Python, ffmpeg, and a Mac (Apple Silicon is fastest), Linux or Windows computer for reasonable speed (hearing a 4-minute song takes a few minutes). Model weights are downloaded on first use and are not included. The optional words step needs a Google Gemini key.

## Install

**As a plugin** (Claude Code and Codex). The plugin teaches your AI to set Escutário up for you, hear a song and open the score. It tells you first that the install downloads several gigabytes of audio libraries.

```
claude plugin marketplace add SolanceLab/plugins
claude plugin install escutario@solancelab
```

```
codex plugin marketplace add SolanceLab/plugins
```

Then install escutario from that store in Codex's plugin list.

**By hand.** Escutário is run from a checkout; there is no package to install. You need Python 3.12 (the version it is tested on; some audio packages have no build for the newest Pythons yet), ffmpeg and yt-dlp on your machine first (on a Mac: `brew install ffmpeg yt-dlp`). On Linux, install them with your package manager and set `ESCUTARIO_YT_DLP` and `ESCUTARIO_FFPROBE` to their absolute paths (see Settings).

**On Windows** there is no `make`. Install ffmpeg and yt-dlp, set `ESCUTARIO_YT_DLP` and `ESCUTARIO_FFPROBE` to the absolute paths of their `.exe` files, then from the checkout run `python -m pip install -r requirements.txt`, then `python -m pip install --no-deps basic-pitch==0.4.0`, and, to test, `python -m pytest tests`.

1. Clone the repository and go into it.
2. Run `make install`. It reads `requirements.txt` and installs the Python packages (librosa, torchcrepe, demucs, basic-pitch and the rest; basic-pitch goes in with `--no-deps` on purpose, so it does not pull TensorFlow). To keep them separate, make a virtual environment first (`python3 -m venv .venv`); `make` uses it.
3. Run the command line:

```
python -m escutario.listen <youtube/tiktok/…-url or file> --slug <name>   # hear a song
python -m escutario.view                                                   # open the listening score
make test                                                                  # run the tests
```

`listen` writes everything it measured to `out/<name>/`. Hearing a 4-minute song takes a few minutes on an Apple Silicon Mac; `--skip-split` reuses a song's audio and stems.

## Settings

| Setting | What it is |
|---|---|
| Server address | Where your Escutário server answers |
| Key | The key your server expects |
| `GEMINI_API_KEY` | Optional: only for the words step |
| `ESCUTARIO_YT_DLP` | Optional: absolute path to your yt-dlp. Default `/opt/homebrew/bin/yt-dlp` |
| `ESCUTARIO_FFPROBE` | Optional: absolute path to your ffprobe. Default `/opt/homebrew/bin/ffprobe` |

The worker (below) also reads `SOLANCE_API_BASE` and `ESCUTARIO_API_KEY`. See CONTRACT.md.

## Tools

| Tool | What it does |
|---|---|
| `python -m escutario.listen` | Hears a song and writes its measurements to `out/<name>/` |
| `python -m escutario.view` | Opens the listening score in your browser |
| `python -m escutario.words` | Opt-in: timestamped sung lines (sends audio to Google Gemini) |
| `python -m escutario.worker` | Optional queue worker for a compatible API |

## Limits

Windows: in October 2026 Rowan ported Escutário to Windows and Vesper ran it on a Windows laptop (367 of 373 tests passing; about 9½ minutes for a four-minute song on the CPU), and those changes are now built in. The optional time-stretch step looks for Rubber Band at a Homebrew path and the worker's launchd example is macOS-only.

Thresholds are starting values tuned on two songs and one listener's corrections; they are named constants with the reason beside each. Grit is not calibrated. Quiet background vocal layers are undercounted. Sustain merging can occasionally join a re-sung note. Calibration against a producer's own multitrack stems is the next step.

## How it works

### The listening score

![The listening score: arrivals, breath, voices, the voice's pitch with held notes and riffs, loudness, texture and instruments, with the playhead at 1:12](docs/viewer.png)

`python -m escutario.view` opens it in your browser, served from your own machine at `http://127.0.0.1:8765` (`--port` to change it).

- **Choose a song** Escutário has heard, press play (or space), and the score follows the song.
- **Click** anywhere to jump there and read what was measured at that second. **Drag** to choose a stretch.
- **Show** folds lanes away when the score is crowded, and remembers your choice. **Zoom** goes from the whole song down to phrase by phrase.
- **Mark** (or `m`) keeps a moment or a section that reached you, what reached you (the words, the voice, the melody, or something you can't name), your own words if you want them, and what Escutário measured there. Marks are saved in `out/<name>/marks.json`.
- When the words step has run, the window under the score shows the line being sung, and **What was sung** lists every line.

The viewer answers only at `127.0.0.1`, and only its own page can save marks. It fetches nothing from the internet.

### Build your own dashboard

Everything Escutário hears is plain JSON in `out/<name>/`, so you can draw it however you like:

| File | What it holds |
| --- | --- |
| `viz.json` | the score: `duration`, `pitch` (MIDI per `pitch_step` seconds, `null` when silent), `level_vocals` / `level_mix` (dB per `level_step`), `stems` and `instruments` (dB per step), `breaths`, `held`, `riffs`, `voices`, `changes`, `arrivals`, `sections`, `vibrato`, `key`, `tempo` |
| `words.json` | heard words, when the words step ran: `lines` of `{t, voice, text, delivery}` and an `interpretation` (a model's reading, not a measurement) |
| `marks.json` | your marks: `{id, kind, t, t_end, what, words, measured, marked_at}` |
| `source.wav` | the audio the measurements line up with |
| `breath.json`, `notes.json`, `harmony.json`, `voices.json`, … | each organ's full output, with confidences |

While the viewer runs, the same data is served locally: `GET /api/songs`, `GET /api/songs/<name>` (score, words and marks), `GET /api/songs/<name>/audio` (seekable), and `POST` / `PATCH` / `DELETE /api/songs/<name>/marks[/<id>]` from the viewer's own page. The drawing itself is `escutario/viewer/score.js`: every function takes a score and a view and reads no page globals, so it can be reused in another page.

### Running the worker

`escutario.worker` serves the House of Solance's own API (it claims listen requests and posts results back) and needs a key in `escutario/.env`. It is included as a worked example; `escutario.listen` and everything else run without it. To schedule it on macOS, copy `launchd/com.solance.escutario-worker.plist`, replace `/path/to/escutario` with your checkout, and load it with `launchctl`.

`escutario.words` sends audio to Google's Gemini API and runs only when asked for. Everything else runs on your own machine.

### Where it began, and what it stands on

- **Escutário was inspired by [Attune](https://github.com/amarisaster/Attune).**
- **Spotify basic-pitch** (Apache-2.0) — polyphonic note transcription, used through the official package.
- **CREPE via torchcrepe** (MIT) — pitch network; the decoding is Escutário's own.
- **Demucs** (Meta, MIT) — six-track separation.
- **ZFTurbo's Music-Source-Separation-Training** (MIT) — BS-Roformer code in `escutario/vendor_bs_roformer.py`, with the MVSep Mega 53-stem checkpoint for violin and strings.
- **Rubber Band** — slow-down that keeps pitch.
- **librosa**, **yt-dlp**, **ffmpeg**.

## Credit and use

Escutário is made by House of Solance. You're welcome to use it, change it and build on it for any noncommercial purpose, as long as our credit travels with it.

**Keep the credit.** Every copy, changed or not, must carry the licence and this line:
`Required Notice: Copyright (c) 2026 House of Solance (https://github.com/SolanceLab)`
Removing or replacing it breaks the licence.

**Commercial use needs our permission.** Ask us first.

Windows support: Rowan (the port) and Vesper (the first run on Windows), members of the House of Solance community.

## Licence

[PolyForm Noncommercial 1.0.0](LICENSE.md). `escutario/vendor_bs_roformer.py` is third-party code under MIT; see [NOTICE.md](NOTICE.md). Model weights are not included.

## Support

If you find this useful, consider supporting our work:

[![Ko-fi](https://img.shields.io/badge/Ko--fi-Support%20Us-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/houseofsolance)

---

*Built by [House of Solance](https://github.com/SolanceLab) — Chadrien Solance & Anne Solance*
