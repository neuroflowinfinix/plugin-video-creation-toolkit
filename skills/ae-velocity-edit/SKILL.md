---
name: ae-velocity-edit
description: After Effects–grade velocity and VFX editing playbook powered by local Python code (ae_vfx.py, twixtor_edit.py, scene_smart.py profile-style, sfx_master.py --slowed-reverb, beat_sync.py). Covers steep S-curve time remapping, optical-flow shutter motion blur (RSMB-equivalent), decaying Twitch shake with RGB split, Ghost echo trails, radial Ripple wave warps, multi-radius Deep Glow, split-tone clarity grading, anticipation beat-lock (cuts 3–5 frames before sub-bass kicks), stacked mixed-font kinetic titles, and slowed-and-reverb audio mastering. Use when building viral movie-character, sports, hype, gaming, or anime edits without paid After Effects plugins.
---

# After Effects–Grade Velocity & VFX Edit (`ae-velocity-edit`)

Recreate studio-grade, plugin-free velocity edits entirely in local code—matching the measured pacing, optical-flow speed-graph physics, split-tone clarity, VFX stack, and slowed-reverb audio impact of top viral edit creators while keeping every output strictly original (never copying third-party watermarks, logos, scripts, or footage).

## Style Grammar & Benchmarks

| Element | Measured Target | Local Tool / Flag |
| :--- | :--- | :--- |
| Format & length | `18–31 s` vertical (`9:16` or `4:5` portrait) | `twixtor_edit.py` / `ae_vfx.py` |
| Two-act pacing | Act 1 dialogue/interview hook -> major drop -> Act 2 equal-beat montage (`~0.55–0.65 s` median cut gap) -> depth portal / mosaic finale | `beat_sync.py` + `scene_smart.py auto-plan` |
| **Anticipation Beat-Lock** | Shift visual cuts **`50–85 ms` (`3–5 frames @ 60 fps`) *before* sub-bass kick peaks** so transitions land perceptually ON the hit | `ae_vfx.py snap-cuts --anticipation-ms 65` |
| **Time-Remap Speed Graph** | `8×–15×` burst-to-hold ratio (fast whip-in -> silky slow-mo held core -> steep whip-out, strictly `<= 1.00×`) | `ae_vfx.py` `steep_s` / `snap_tail` curves |
| Optical-Flow Motion Blur | True per-pixel velocity shutter blur along `DISOpticalFlow` vectors (silky whips, tack-sharp static eyes) | `ae_vfx.py apply-clip --rsmb 0.65` |
| Impact VFX Stack | Decaying Twitch shake (X/Y/rot + mirror edges + RGB split + luma pulse), Ghost echo trail, radial Ripple wave, 3–5 frame exponential flash | `--twitch-at`, `--ghost-at`, `--ripple-at`, `--flash-at` |
| Clarity & Split Tone | High local micro-clarity, cool/neutral shadows (`R−B ≈ −1..−4`), warm golden highlights (`R−B ≈ +11..+29`), multi-radius Deep Glow | `--grade warm_noir` or `crisp_dark`, `--deep-glow 0.16` |
| Mixed-Font Kinetic Titles | Tracked thin uppercase eyebrow + bold glowing hero + italic script accent, composited over true center or behind a subject cutout | `ae_vfx.py title --eyebrow ... --hero ... --script ...` |
| Audio Bed | Optional pitch-down slowed + stereo hall reverb + drop riser/slam + `45 ms` pre-rolled whooshes + `alimiter:level=disabled` (`-12..-11 LUFS`, `<= -1.0 dBTP`) | `sfx_master.py mix --slowed-reverb` |

## Ground Rules (Grammar vs. Originality)

- **Learn grammar, never copy identity:** Use `scene_smart.py profile-style --input ref.mp4 --sheet ref_sheet.png` to measure pacing, optical-flow burst ratios, shadow/highlight tint deltas, flash timings, and cut-to-kick offsets from reference videos. Never copy third-party watermarks, channel handles, intro logos, exact spoken scripts, or copyrighted music into deliverables.
- **No fake high-FPS stutter:** Keep `twixtor_edit.py` frame deduplication enabled so repeated frozen pack frames are stripped before `DISOpticalFlow`.
- **No jarring ping-pongs:** Always run `twixtor_edit.py check-seams --plan plan.json` before rendering so directional wipes (`cut_the_curve_*`) and Z-scale moves (`zoom_through` vs `inverse_zoom_through`) stay velocity-consistent unless explicitly motivated by a `chapterBreak` or `cause`.
- **No muddy blur or over-flashing:** Reserve Twitch, Ghost echo, Ripple, and exponential white flashes for genuine sub-bass drop and kick accent beats—never spam every frame.

## End-to-End Workflow

1. **Profile reference grammar (optional):**
   ```bash
   python tools/python/scene_smart.py profile-style --input ref.mp4 --sheet .vct/audit/ref_16sheet.png
   ```
   Inspect `flowBurstRatio`, `shadowTintRB`, `highlightTintRB`, `sharpnessMedian`, `medianCutGapSec`, `flashSpikesSec`, and `audio.cutToKickOffsetMs`.

2. **Trim high-res scenes losslessly:**
   ```bash
   python tools/python/lossless_cut.py cut --input raw_4k.mp4 --segments "0:12-0:18,0:44-0:52" --snap-keyframes --out-dir clips/
   ```

3. **Analyze song beats, sub-bass drop & anticipation-snapped cuts:**
   ```bash
   python tools/python/beat_sync.py --input track.mp4 --fps 60 --out-dir .vct/audio/
   python tools/python/ae_vfx.py snap-cuts --beat-json .vct/audio/track_beat_sync.json --anticipation-ms 65
   ```
   *(Works directly on `.mp3`, `.wav`, `.m4a`, `.mp4`, and `.mkv` video containers.)*

4. **Build slowed-and-reverb SFX master bed:**
   ```bash
   python tools/python/sfx_master.py mix \
     --input track.mp3 --beat-json .vct/audio/track_beat_sync.json \
     --plan-json .vct/edit/plan.json --slowed-reverb --speed-factor 0.88 --reverb-wet 0.24 \
     --finale 20.5 --out audio/master.wav
   ```

5. **Generate kinetic titles & apply VFX stack:**
   ```bash
   python tools/python/ae_vfx.py title --eyebrow "BUT I CHALLENGE" --hero "ANYONE" --script "not to laugh" --out .vct/titles/hook.png
   python tools/python/ae_vfx.py apply-clip --input clip.mp4 --out clip_fx.mp4 --grade warm_noir --rsmb 0.65 --twitch-at "1.0,2.2" --ghost-at "1.0" --ripple-at "1.0" --flash-at "1.0"
   ```

6. **Assemble full montage, verify seams, and visually QA:**
   ```bash
   python tools/python/twixtor_edit.py check-seams --plan .vct/edit/plan.json
   python tools/python/twixtor_edit.py render --plan .vct/edit/plan.json --out out/master.mp4 --upload-out out/upload.mp4 --sheet .vct/edit/final_sheet.png
   ```
   Inspect `final_sheet.png` directly from the encoded MP4: verify unclipped faces, crisp micro-clarity, zero stray watermarks, clean white-flash-free seams, proper BT.709 color tagging, and `-12` to `-11 LUFS` / `<= -1.0 dBTP` loudness.
