---
name: talking-head-cut
description: Multilingual local Whisper speech transcription, automated silence and repeated-take removal, subtitle generation, subject cut-out overlays, and rough-cut assembly via vct_probe, vct_transcribe, and vct_render. Use when editing talking-head videos, podcasts, tutorials, or voiceovers.
---

# Talking-Head Rough Cut (`talking-head-cut`)

Convert raw talking-head or voiceover recordings into clean, retake-free rough cuts locally in any Whisper-supported language.

## Step-by-Step Workflow

1. **Inspect Source Footage & Brand Rules:**
   - Call `vct_probe(filePath)` to verify duration, resolution, FPS, video codec, and audio channels.
   - Call `vct_brand(action: "get")` to load caption placement, font, color, language, pacing (`cutOnSilenceMs`, `maxShotSeconds`, `zoomOnEmphasis`), and `targetDialogueDb`.

2. **Transcribe & Detect Cuts (`vct_transcribe`):**
   ```json
   {
     "inputPath": "footage/raw-take.mp4",
     "language": "",
     "model": "base",
     "detectSilences": true,
     "minSilenceMs": 450,
     "detectRetakes": true
   }
   ```
   - Leave `language` empty for automatic detection or pass an ISO code (`en`, `es`, `ja`, `hi`, `ur`, etc.).
   - Use `small`, `medium`, or `turbo` for noisy audio or multilingual code-switching.
   - Review the compact summary and inspect artifacts under `.vct/transcripts/<slug>/`:
     - `words.json` — Word-level start/end timestamps tagged with HyperFrames overlay `captionRole` (`drop`, `rail`, or scarce spaced `embed`).
     - `speakers.json` — Speaker-turn intervals (populated when running `whisper_cut.py --backend whisperx --diarize` with your Hugging Face token env var).
     - `cuts.json` — Keep/drop segments with reasons (`silence`, `filler`, `retake`) plus edge padding (`--cut-pad-ms`, default `25ms`).
     - `transcript.srt` — Time-aligned full-phrase subtitles.
     - `captions_short.srt` — Punchy 2-word uppercase vertical captions (`--short-caption-words`).
     - `filter_complex.txt` — Ready-to-execute FFmpeg trim/concat graph with `30ms` anti-pop audio micro-fades (`--audio-fade-ms`) baked into every cut.
   - Keep full-frame vertical layouts centered at `y = H / 2`; composite captions as an overlay instead of shifting speakers upward to leave an empty bottom band.

3. **Review Cut Decisions Visually Before Rendering:**
   - Read only the relevant slices of `cuts.json` to confirm no intentional dramatic pauses or key phrases were marked for removal.
   - At ambiguous pauses, filler hits, or retakes, render a single visual composite strip:
     `python tools/python/timeline_view.py --input footage/raw-take.mp4 --words-json .vct/transcripts/<slug>/words.json --cuts-json .vct/transcripts/<slug>/cuts.json --start 0 --end 20 --out .vct/review/cuts_0_20.png`
   - Adjust `--min-silence-ms`, `--detect-fillers`, `--cut-pad-ms`, or `detectRetakes` to match the user's pacing preference, and record recurring preferences via `vct_learn(action: "add", category: "pacing")`.

4. **Color Grading, Subject Cut-Out Overlays & Typography (Optional):**
   - Generate a balanced FFmpeg grade via `python tools/python/color_grade.py preset neutral_punch` (or `auto --input footage/raw-take.mp4` for exposure/saturation and HDR→SDR tone mapping).
   - For talking-head callouts (text or charts layered behind the speaker), route through `vct_route` with `talking-head-callout` / `word-screen` shot presets and composite speaker foreground mattes or HyperFrames/FFmpeg overlays.

5. **Render Following Core Gates:**
   - Follow [rules/AGENTS.md](../../rules/AGENTS.md) for asset consent, `vct_storyboard` inspection, `previewSeconds` smoke tests, and `async: true` polling.
   - Render via `vct_render` (`engine: "ffmpeg"` or `"hyperframes"`), passing `captionsPath` (`transcript.srt` or `captions_short.srt` for 9:16 Reels/Shorts) to burn subtitles, keeping `useVoiceover: false` for source dialogue, and passing `exportJianying: true` when an editable timeline draft is requested.
