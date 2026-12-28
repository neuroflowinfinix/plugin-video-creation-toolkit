---
name: kinetic-montage
description: High-craft vertical and horizontal beat-synced velocity edits using optical-flow slow motion (twixtor_edit.py), duplicate-frame source audits, logo-safe subject crops, eased cross-blended transitions, clean standalone kinetic captions, odd-grid radial tunnel finales, color grading (color_grade.py), and librosa beat grids (vct_beat_sync). Use for character edits, hype reels, sports highlights, and CapCut or After Effects–style music montages.
---

# Kinetic Velocity Montage (`kinetic-montage`)

Build smooth, high-bitrate, beat-locked music edits locally without paid plugins or cloud API keys.

## Workflow

1. **Audit Every Source Clip First (`analyze-clip` & `scene_smart.py`):**
   - Run `python tools/python/twixtor_edit.py backends` to see available local AI tools (YuNet, `rife-ncnn-vulkan`, `realesrgan-ncnn-vulkan`, `rembg`).
   - Run `python tools/python/scene_smart.py detect-scenes --input <clip>` and `detect-watermarks --input <clip>` to isolate single-cut windows (`ss .. se_max`) and exclude letterbox bars or static corner logos automatically.
   - Run `python tools/python/scene_smart.py analyze-faces --input <clip> --start <s> --end <e>` to verify frontal 5-landmark face quality (rejecting back-of-head/dark/hazy shots) and obtain multi-speaker `safeCropRect` plus smooth C1 `cameraPath` keyframes.
   - Run `python tools/python/twixtor_edit.py analyze-clip --input <clip> --start <sec> --frames 30` to catch `likelyFakeHighFps` duplicate-frame packs and verify sharpness.
   - Prefer genuine high-bitrate native sources over repeated-frame packs. When mixed frame rates are unavoidable (for example `23.976fps` or `30fps` mixed with `60fps`), rely on `twixtor_edit.py`'s source-FPS velocity scaling so slow motion never accidentally speeds up.

2. **Extract Beat, Kick & Sub-Bass Drop Grid (`vct_beat_sync`):**
   - Call `vct_beat_sync` at the target output FPS (typically `60` for velocity edits) to capture `bpm`, `primaryDropSec`, `dropCandidatesSec`, `kickTimesSec`, `beatsSec`, `downbeatsSec`, `onsetsSec`, and `energyCurve`.
   - Structure pacing in clear acts:
     - **Act 1 (Setup / Dialogue / Hook):** tight subject-only crops on a clean matte canvas (avoid blurred sidebars unless requested). Keep stacked hook captions clean and swap to a **standalone** punch word when shifting phrasing so no leftover surrounding words remain.
     - **Act 2 (Drop & Montage):** unique, non-overlapping source windows of nearly equal beat length, U-shaped optical-flow slow motion (`<= 1.00×`, never sped up), and hard `se_max` clamps so transition tail padding never crosses into the next camera cut.

3. **Choose Smooth Eased Transitions & Framing:**
   - Favor `0.26–0.34s` eased cross-blends (`smooth_zoom_cross`, `whip_soft`, `whip_left`, `whip_right`, `whip_up`, `spin_zoom`, `zoom_glitch`) over harsh snap cuts unless the reference explicitly uses hard cuts.
   - Keep faces and key action centered within the vertical safe frame using `cx`, `cy`, and gentle push-in zoom (`z0` around `1.02–1.06` to `1.00`).
   - Apply subtle beat shake (`0.40–0.58`) rather than heavy jitter that hides faces.

4. **Color Grading & Crisp Finishing (`color_grade.py`):**
   - Run `python tools/python/color_grade.py list` to pick a preset (`crisp_clean`, `warm_cinema`, `cool_noir`, `vibrant_reels`, `golden_editorial`, `high_contrast_mono`, `neutral_punch`), or run `python tools/python/color_grade.py auto --input <clip>` to inspect HDR/SDR status and balanced exposure adjustments.
   - Apply gentle finishing sharpen after optical-flow warping and tag exports explicitly as BT.709.

5. **Finale & Export:**
   - Finish with an odd-grid mosaic (`5×5` prevents center cross seams) barrel-warping through a 5-pass half-resolution doubling radial blur (prevents concentric ring banding), optionally revealing a clean subject cutout held long enough to read (`1.2–1.8s`) before an eased fade-to-black synced with the music tail fade-out.
   - Render a high-quality master (`CRF 11`, `320k` AAC, `48 kHz`, `+faststart`) and a distribution upload copy (`CRF 14`, `-preset slow`, audio copied).

6. **Visual & Audio QA (`vct_qa` & `timeline_view.py`):**
   - Inspect key frames at dialogue cuts, caption swaps, mid-transitions, every fast montage clip, and the finale hold to confirm faces are unclipped, captions are clean, and no logos leaked in.
   - Verify loudness targets (`-14` to `-11 LUFS` integrated depending on genre, true peak `<= -1.0 dBTP`) and listen to the final tail fade for clicks or pops.
