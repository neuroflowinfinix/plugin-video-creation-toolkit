# After Effects–Grade Velocity & VFX Skill Upgrade Plan

## Goal
Distill the measured frame-level editing grammar of viral character/movie/sports velocity edits (researched across `@fictic_editz` top Shorts/Videos, `@Hoboeditsss`/`@Hoboedits2`/`@hoboedits0` top Shorts/tutorials, plus local forensic analysis of `ref_mr_perfection.mp4` and `ref_stay_hard.mkv`) and best practices from the open-source ecosystem (`heygen-com/hyperframes`, `alisadiq-ai/favstash-ai-video-editing-skills`, `ZiadAbdelkarim/beat-synced-edit`, `ANVEAI/motion-pack`, `haidrrrry/claude-remotion-skill`) into a cohesive, CPU-runnable, retail-isolated **`ae-velocity-edit`** skill and Python VFX engine inside `plugin-video-creation-toolkit`.

## Measured Reference Findings (Grammar Only — Never Assets/Watermarks)
- **Format & pacing:** 18–31s vertical/portrait edits (`9:16` or `4:5`/`9:10`), Act 1 dialogue/interview hook leading into a slowed-and-reverb phonk/funk drop, Act 2 equal-beat montage (~`0.58–0.60s` median cut gaps at ~100 BPM), finishing on a portal/mosaic depth reveal with held title/portrait.
- **Anticipation beat-lock:** Cuts consistently lead sub-bass kick peaks by **~50–85ms (3–5 frames @ 60fps)** (`ref_mr_perfection.mp4`: drop `7.765s` vs cut `7.667s`, median cut-to-kick `80ms`; `ref_stay_hard.mkv`: drop `16.448s` vs cut `16.367s`, median cut-to-kick `67.5ms`).
- **Time-remap speed graph signature:** 8x–15x ratio between slow-mo held core (`0.58–1.06 px/fr`) and whip transition bursts (`5.22–15.86 px/fr`).
- **Visual clarity & color split:** Low duplicate-frame ratio (`0.001–0.034`), high local clarity (Laplacian variance `~1158–1205`), cool/neutral shadows (`R-B: -1.0..-3.5`), warm golden highlights (`R-B: +11.1..+28.8`).
- **Signature VFX stack:** Optical-flow shutter blur (RSMB-equivalent), decaying stochastic Twitch shake (X/Y/rot + RGB split + exposure pulse), Ghost/Echo trail, radial ripple wave warp, multi-radius Deep Glow, mirror-edge Motion Tile warps, exponential 3–5 frame flash spikes, and stacked mixed-font kinetic titles.
- **Bugs discovered during audit:**
  1. `beat_sync.py` failed to decode video containers (`.mp4`, `.mkv`, `.mov`, `.webm`) directly through `librosa.load`.
  2. HSV histogram cut detection misses blurred/whip velocity transitions that MAD-peak detection reliably isolates.

## Implementation Steps
1. **Fix `tools/python/beat_sync.py`:** Automatically extract a temporary 48 kHz mono PCM WAV via FFmpeg when direct audio loading fails on video containers.
2. **Upgrade `tools/python/scene_smart.py`:** Add `profile-style --input <video> [--sheet <png>]` subcommand combining transition-aware MAD-peak cut detection, flash-spike detection, optical-flow burst-ratio profiling, shadow/highlight `R-B` split tint, Laplacian sharpness, and `beat_sync.py` cut-to-kick millisecond anticipation offset measurement (plus optional 4x4 review sheet).
3. **Create `tools/python/ae_vfx.py`:** Pure OpenCV/NumPy/Pillow After Effects–grade VFX engine:
   - `ae_graph_velocity()` (`fictic_s`, `hobo_snap`, `smooth_u` time-remap speed curves)
   - `rsmb_blur()` (true per-pixel directional optical-flow motion blur via `DISOpticalFlow`)
   - `twitch_shake()` (decaying Y+X + rotation + mirror-edge tile + RGB split + exposure pulse)
   - `ghost_echo()` (translucent scale-up echo trail)
   - `ripple_wave()` (radial shockwave ripple distortion)
   - `deep_glow()` (multi-radius inverse-falloff bloom)
   - `impact_flash()` & `dip_to_black()`
   - `clarity_split_grade()` (`warm_noir`, `crisp_dark`, `neutral_hd` presets)
   - `render_stacked_kinetic_title()` (tracked eyebrow + metallic bold hero + glowing script accent PNG/RGBA)
   - `anticipation_snap_times()` (shift cut timestamps `50–85ms` before kick peaks)
   - CLI subcommands: `presets`, `snap-cuts`, `title`, and `apply-clip`.
4. **Upgrade `tools/python/sfx_master.py`:** Add optional `--slowed-reverb`, `--speed-factor` (default `0.88`), and `--reverb-wet` (default `0.24`) using FFmpeg `asetrate`/`aresample`/`aecho` before SFX layering and loudness mastering.
5. **Create `skills/ae-velocity-edit/SKILL.md`** and cross-link from `skills/one-shot-edit/SKILL.md` (strictly keeping grammar vs. originality rules — zero copied watermarks or creator assets).
6. **Add comprehensive unit + FFmpeg integration tests** in `tests/test_pipelines_python.js`.
7. **Make targeted end-user updates** to `README.md` and `CHANGELOG.md`.
8. **Run `py_compile` + `npm test > Logs/npm-test.log` + `git diff --check`**, write summary artifact, commit, and push to `origin/main` (no `v*` tags).

## Edge Cases & Safety
- Package isolation: zero hardcoded user paths, zero creator watermarks or copyrighted assets.
- `ae_vfx.py` handles clips with zero audio, tiny resolutions, or empty effect timestamp lists cleanly.
- `beat_sync.py` always deletes temporary extracted WAV files in `finally:`.
- `sfx_master.py --slowed-reverb` enforces safe `speed-factor` bounds (`0.65..1.00`) and preserves `alimiter:level=disabled`.
- Existing CLI signatures remain clean and backward-consistent with zero legacy fallbacks.
