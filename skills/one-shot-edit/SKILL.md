---
name: one-shot-edit
description: End-to-end master workflow for one-shot After Effects / CapCut–grade edits in any future chat. Combines scene-cut segmentation, YuNet 5-landmark face and multi-speaker safe framing, static corner watermark detection, sub-bass drop detection (beat_sync.py), optical-flow slow motion with C1 spline cameras and TrueType kinetic captions (twixtor_edit.py), color grading (color_grade.py), visual timeline verification (timeline_view.py), and SSIM/PSNR reference diffing. Use whenever the user asks for a polished edit, reel, short, character edit, or beat-synced montage in one shot.
---

# One-Shot Pro Edit (`one-shot-edit`)

Deliver polished, beat-locked, watermark-free, face-centered edits on the **first pass**—without guessing timestamps or manually hunting cropped faces across iterations.

## 1. Check Available Backends & Fetch Optional Face Model

```bash
python tools/python/twixtor_edit.py backends
python tools/python/scene_smart.py download-models   # optional 228 KB MIT YuNet face + 5-landmark model
```

- Uses pure local open-source tools (FFmpeg, OpenCV, NumPy, Pillow, librosa).
- Automatically leverages `rife-ncnn-vulkan`, `realesrgan-ncnn-vulkan`, `rembg`, `scenedetect`, or `faster-whisper` when present, with deterministic OpenCV fallbacks otherwise.

## 2. Trim Raw Footage Losslessly (`lossless_cut.py`) & Auto-Audit Before Writing a Single Frame

1. **Trim giant raw sources losslessly (`lossless_cut.py`):**
   - Extract scenes from long high-bitrate recordings without re-encoding: `python tools/python/lossless_cut.py cut --input raw.mp4 --segments "0:04-0:18" --snap-keyframes --out-dir clips/` (or `--smart-cut` only for frame-exact boundaries).
2. **Detect song BPM, kicks, energy arc & major drop (`beat_sync.py`):**
   - Inspect `primaryDropSec`, `dropCandidatesSec`, `kickTimesSec`, `beatsSec`, and `energyCurve`.
   - Land the Act 1 → Act 2 transition squarely on `primaryDropSec` so the beat launches the montage.
3. **Segment clean shots (`scene_smart.py detect-scenes`):**
   - Guarantees every montage window stays strictly inside a single camera cut (`ss .. se_max`), excluding credit cards and abrupt mid-clip cuts.
4. **Audit fake high-FPS duplicates & watermarks (`twixtor_edit.py analyze-clip` + `scene_smart.py detect-watermarks`):**
   - Reject repeated-frame pack clips (`likelyFakeHighFps: true`) whenever a cleaner native source exists; `twixtor_edit.py render` also deduplicates frozen frames automatically before `DISOpticalFlow`.
   - Apply `safeCropRect` / `activeRows` to strip letterbox bars and static corner logos automatically.
5. **Score faces, frontalness & multi-speaker boxes (`scene_smart.py analyze-faces`):**
   - Uses YuNet 5-landmark symmetry (`avgFrontalScore`) to reject back-of-head, profile-only, dark, or hazy shots automatically.
   - Uses `safeCropRect` union framing on interviews/two-shots so co-stars are never clipped on the side edges.

## 3. Generate, Verify Seams & Visually Inspect the Plan in One Gate

```bash
python tools/python/scene_smart.py auto-plan \
  --clips clip1.mp4 clip2.mp4 \
  --audio track.mp3 \
  --count 18 --width 1080 --height 1920 --fps 60 \
  --out-plan .vct/edit/plan.json \
  --out-sheet .vct/edit/candidates_sheet.png
python tools/python/twixtor_edit.py check-seams --plan .vct/edit/plan.json
```

- **Mandatory single visual gate:** open `candidates_sheet.png` once to verify every single selected face is sharp, uncropped, logo-free, and right-side-up BEFORE encoding.
- For dialogue cuts, run `whisper_cut.py` (automatically selects `whisperx` for Wav2Vec2 word alignment and optional `--diarize` speaker turns in `speakers.json`, else `faster-whisper`, with 30ms anti-pop fades, filler trimming, `drop`/`rail`/`embed` caption roles, and 2-word uppercase `captions_short.srt`). Check ambiguous edges with `timeline_view.py`.

## 4. Director Craft Defaults (Apply Automatically)

| Edit Type | Shot Length | Audio Targets |
| :--- | :--- | :--- |
| Talking head | 2–5 s | `-14 LUFS`, `<= -1 dBTP`, music `-18..-25 dB` under voice |
| Reels / Shorts / TikTok | 2–3 s (beat hook every 5–7 s) | `-14` to `-12 LUFS`, `<= -1 dBTP` |
| Beat-drop velocity montage | 0.45–0.75 s equal-beat windows | `-12` to `-11 LUFS`, `<= -1 dBTP`, smooth `1.2–1.8 s` tail fade |

- **Master audio with procedural SFX (`sfx_master.py mix`):** layer a drop riser + sub-bass slam, `45ms` pre-rolled silk whooshes (`2–4` frames *before* each visual cut), and optional finale bloom with `alimiter:level=disabled` verified by `ebur128`.
- **Follow seam vector physics:** avoid ping-pong flips (`LEFT → RIGHT`) or Z-sign inversions (`push → pull`) unless motivated by a `chapterBreak` or `cause`; use `cut_the_curve_*`, `zoom_through`, or `inverse_zoom_through` over opaque `#000` stage ground.
- **Follow the overlay caption law:** center compositions on the true vertical center (`y = H / 2`), keep verbatim captions on the `rail`, and reserve `embed` climax text for scarce spaced peaks (standalone, zero stale surrounding lines).
- Never speed up montage clips (`<= 1.00×` true source-FPS velocity scaling) and optionally enable subtle 35mm highlight bloom (`halationAmount: 0.12–0.16`).
- Omit unrequested floating particles/dew drops, blurred sidebars, and channel watermarks.
- Keep finale reveals held cleanly (`1.2–1.8 s`) with an eased fade-to-black synced to the audio tail fade.

## 5. One-Command Render + Upload + QA Sheet

```bash
python tools/python/twixtor_edit.py render \
  --plan .vct/edit/plan.json \
  --out out/edit_master.mp4 \
  --upload-out out/edit_upload.mp4 \
  --sheet .vct/edit/final_sheet.png
```

- Open `final_sheet.png` straight from the rendered MP4, run `vct_qa` to confirm specs and EBU R128 loudness, and (when matching a reference video) run `scene_smart.py profile-style --input ref.mp4` for pacing/burst/tint/cut-to-kick benchmarks plus `scene_smart.py diff-ref --rendered out/edit_upload.mp4 --reference ref.mp4` for objective `SSIM`/`PSNR` metrics.
- For high-impact After Effects–style VFX (optical-flow `rsmb_blur`, decaying Twitch shake + RGB split, Ghost echo trails, radial Ripple waves, Deep Glow, split-tone micro-clarity, `65ms` anticipation beat-lock, stacked mixed-font titles, and slowed-and-reverb audio), follow the **`ae-velocity-edit`** skill (`tools/python/ae_vfx.py` + `sfx_master.py --slowed-reverb`).
