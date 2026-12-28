# Premium Editing Skills & Local Media Pipeline Upgrade Plan

**Date:** 2026-12-28  
**Goal:** Elevate `plugin-video-creation-toolkit` to CapCut / After Effects–level editing quality with zero paid API keys, zero proprietary license lock-in, and zero npm runtime bloat.

## Context & Ecosystem Review

Reviewed both referenced community workflows against the existing `v2.1.0` toolkit:

1. **HeyGen `hyperframes` (`heygen-com/hyperframes`, Apache 2.0):** Already integrated via `lib/hyperframes-registry.js` (400+ searchable blocks/components). Its `reverse-any-video` workflow inspired our local, credit-free `reverse-edit` skill.
2. **Browser Use `video-use` (`browser-use/video-use`, MIT):** Relies on a paid ElevenLabs API key for transcription; however, its core editing crafts — `30ms` audio anti-pop fades at jump cuts, filler-word trimming, 2-word uppercase vertical captions, `timeline_view` visual composite strips, and reusable FFmpeg color-grading presets — fill real gaps in our local `faster-whisper` pipeline.
3. **Remotion (`remotion-dev/skills`):** Excluded from core package dependencies due to commercial licensing restrictions for teams over 3 employees and overlap with Apache 2.0 / MIT HyperFrames.

## Implementation Phases

1. **Upgrade `tools/python/whisper_cut.py`:**
   - Bake `30ms` audio anti-pop micro-fades (`afade=t=in/out`) into every keep segment in `build_filter_complex()` (skipped cleanly if segment duration is under `2 * fade`).
   - Add standalone filler-word detection (`detect_filler_cuts`, `--detect-fillers`, multilingual filler list + safe padding via `--cut-pad-ms`).
   - Emit vertical-ready 2-word uppercase SRT (`build_short_srt` → `captions_short.srt`) alongside `transcript.srt`.
2. **Add `tools/python/timeline_view.py`:**
   - Generate a single compact PNG composite (`filmstrip + audio waveform envelope + word labels + cut-candidate bands`) over `--start` / `--end` using `ffmpeg`, `pillow`, and `numpy`.
3. **Add `tools/python/color_grade.py`:**
   - Provide curated retail FFmpeg grading presets (`neutral_punch`, `warm_cinema`, `cool_noir`, `golden_editorial`, `crisp_clean`, `vibrant_reels`, `high_contrast_mono`), HDR→SDR tone-mapping helper, two-band crisp detail sharpening filter, and percentile-based `auto` grading from sampled frame statistics.
4. **Add `tools/python/twixtor_edit.py`:**
   - Retail-generic velocity montage & vertical framing CLI (`analyze-clip` and `render --plan <json> --out <mp4>`).
   - `analyze-clip`: detects resolution, true FPS, active letterbox bounds, fake-60fps duplicate-frame ratio, and sharpness score.
   - `render`: true source-FPS velocity scaling (`<= 1.00×`, never speeds up), `DISOpticalFlow` slow-mo with `INTER_CUBIC` remap and native-frame snapping outside `[0.22, 0.78]`, logo-safe `crop_y`/`crop_rect`/`se_max` framing, eased cross-blended transitions (`smooth_zoom_cross`, `whip_soft`, `whip_left`, `whip_right`, `whip_up`, `spin_zoom`, `zoom_glitch`) with tail padding, standalone or stacked kinetic captions, odd-grid (`5×5`) barrel-warp radial tunnel finale (5-pass doubling blur), bottom-up cutout reveal, hold + eased fade-to-black, BT.709 color tagging, and optional `CRF 14` upload encode.
5. **Add Skills & Preset:**
   - `skills/kinetic-montage/SKILL.md`
   - `skills/reverse-edit/SKILL.md`
   - Update `skills/talking-head-cut/SKILL.md`
   - Add `presets/styles/kinetic-montage-clean.json` and refine `presets/shots/beat-montage.json`
6. **Tests & Documentation:**
   - Update `tests/test_pipelines_python.js`, `tests/test_router.js`, and `tests/test_hooks.js` (plus dedicated tests for `timeline_view.py`, `color_grade.py`, and `twixtor_edit.py`).
   - Targeted, end-user-friendly updates to `README.md` and `CHANGELOG.md` (`[Unreleased]`).
   - Run full `npm test` saving logs to `Logs/npm-test.log`.
   - Write final review & summary artifacts in `.artifacts/`.

## Edge Cases & Guardrails

- **Package isolation:** Zero system-specific paths, zero hardcoded user data, zero external API keys required.
- **Zero legacy fallbacks:** Update `build_filter_complex()` and matching test assertions universally.
- **Mixed-FPS footage:** `twixtor_edit.py` scales velocity curves by `min(1.0, src_fps / out_fps)` and clamps `src_end <= se_max` so tail padding never crosses scene cuts.
- **Short keep segments:** `whisper_cut.py` caps `afade` duration to `min(fade_sec, seg_dur / 3.0)` when a keep segment is shorter than `3 * fade_sec`.
- **No accidental publishing:** Leave `package.json`/`plugin.json` version at `2.1.0` and do not create or push `v*` tags.

## Verification Strategy

- Run pure unit tests & CLI negative-path checks across all Python tools.
- Run a real synthetic `ffmpeg` + `twixtor_edit.py analyze-clip` + `timeline_view.py` + `color_grade.py` smoke test using generated temp clips (cleaned up afterward).
- Run `npm test` (`Logs/npm-test.log`) and verify 0 failures across the full suite.
