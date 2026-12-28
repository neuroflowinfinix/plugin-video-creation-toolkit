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

## 2. Auto-Audit Footage & Audio Before Writing a Single Frame

1. **Detect song BPM, kicks, energy arc & major drop (`beat_sync.py`):**
   - Inspect `primaryDropSec`, `dropCandidatesSec`, `kickTimesSec`, `beatsSec`, and `energyCurve`.
   - Land the Act 1 → Act 2 transition squarely on `primaryDropSec` so the beat launches the montage.
2. **Segment clean shots (`scene_smart.py detect-scenes`):**
   - Guarantees every montage window stays strictly inside a single camera cut (`ss .. se_max`), excluding credit cards and abrupt mid-clip cuts.
3. **Audit fake high-FPS duplicates & watermarks (`twixtor_edit.py analyze-clip` + `scene_smart.py detect-watermarks`):**
   - Reject repeated-frame pack clips (`likelyFakeHighFps: true`) whenever a cleaner native source is available.
   - Apply `safeCropRect` / `activeRows` to strip letterbox bars and static corner logos automatically.
4. **Score faces, frontalness & multi-speaker boxes (`scene_smart.py analyze-faces`):**
   - Uses YuNet 5-landmark symmetry (`avgFrontalScore`) to reject back-of-head, profile-only, dark, or hazy shots automatically.
   - Uses `safeCropRect` union framing on interviews/two-shots so co-stars are never clipped on the side edges.

## 3. Generate & Visually Inspect the Plan in One Gate

```bash
python tools/python/scene_smart.py auto-plan \
  --clips clip1.mp4 clip2.mp4 \
  --audio track.mp3 \
  --count 18 --width 1080 --height 1920 --fps 60 \
  --out-plan .vct/edit/plan.json \
  --out-sheet .vct/edit/candidates_sheet.png
```

- **Mandatory single visual gate:** open `candidates_sheet.png` once to verify every single selected face is sharp, uncropped, logo-free, and right-side-up BEFORE encoding.
- For dialogue cuts, run `whisper_cut.py` (30ms anti-pop fades, filler detection, 2-word uppercase `captions_short.srt`) and check ambiguous edges with `timeline_view.py`.

## 4. Director Craft Defaults (Apply Automatically)

| Edit Type | Shot Length | Audio Targets |
| :--- | :--- | :--- |
| Talking head | 2–5 s | `-14 LUFS`, `<= -1 dBTP`, music `-18..-25 dB` under voice |
| Reels / Shorts / TikTok | 2–3 s (beat hook every 5–7 s) | `-14` to `-12 LUFS`, `<= -1 dBTP` |
| Beat-drop velocity montage | 0.45–0.75 s equal-beat windows | `-12` to `-11 LUFS`, `<= -1 dBTP`, smooth `1.2–1.8 s` tail fade |

- Place SFX transients `2–4` frames *before* the visual cut they accentuate.
- Never speed up montage clips (`<= 1.00×` true source-FPS velocity scaling).
- Never repeat consecutive transition types; use eased `0.26–0.34 s` cross-blended transitions and C1 spline `cameraPath` tracking.
- Swap punch captions to **standalone** text (zero stale lines left above or below the punch phrase).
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

- Open `final_sheet.png` straight from the rendered MP4, run `vct_qa` to confirm specs and EBU R128 loudness, and (when matching a reference video) run `scene_smart.py diff-ref --rendered out/edit_upload.mp4 --reference ref.mp4` for objective `SSIM`/`PSNR` metrics.
