# Instagram AI Film Studio Upgrade Plan

## Goal
Distill the highest-value, CPU-friendly, retail-safe capabilities from the 13 open-source tools highlighted in `@syntaix.ai`'s AI Film Studio carousel (specifically `heygen-com/hyperframes`, `mifi/lossless-cut`, `m-bain/whisperX`, and procedural mastering inspired by `facebookresearch/audiocraft`) plus our `v9` production lessons into `plugin-video-creation-toolkit` so future edits achieve velocity-matched After Effects / HyperFrames flow in one shot.

## Scope Decisions
- **Adopted directly into executable tools & skills:**
  1. **`mifi/lossless-cut`** -> `tools/python/lossless_cut.py` (I-frame probe, lossless `-c copy` multi-segment trim, optional keyframe snapping, lossless concat merge, and explicit `--smart-cut` boundary re-encode).
  2. **`heygen-com/hyperframes` (`cut-the-curve`, `motion-doctrine`, `seam-craft`, `captions-overlay`)** -> upgraded `tools/python/twixtor_edit.py` (`cut_the_curve_left/right/up/down`, `zoom_through`, `inverse_zoom_through`, opaque black stage-ground guard, static `validate_vector_ledger()` + `check-seams` CLI subcommand) and caption role classification (`drop` / `rail` / `embed`) in `tools/python/whisper_cut.py`.
  3. **`m-bain/whisperX`** -> optional `--backend auto|whisperx|faster-whisper|openai-whisper` and `--diarize` (`--hf-token-env`) support in `tools/python/whisper_cut.py`, emitting `speakers.json` speaker-turn intervals for multi-speaker interview auto-framing.
  4. **Production audio mastering & `v9` discoveries** -> `tools/python/sfx_master.py` (48 kHz stereo drop riser + sub-bass slam, pre-rolled transition whooshes, finale bloom, tail fade, `alimiter:level=disabled`, and `ebur128` verification) plus built-in `dedupe_frames()` before `DISOpticalFlow` and subtle `apply_halation()` highlight bloom in `tools/python/twixtor_edit.py`.
- **Intentionally skipped from core retail dependencies:**
  - `Wan-Video/Wan2.2`, `Comfy-Org/ComfyUI`, `fishaudio/fish-speech`, `resemble-ai/chatterbox`, `facebookresearch/audiocraft` (heavy GPU model weights; unsuitable for portable CPU/Termux retail installs).
  - `Zulko/moviepy` (slower wrapper than the direct NumPy + OpenCV + raw FFmpeg pipe already in `twixtor_edit.py`).
  - `ManimCommunity/manim`, `ahujasid/mcp-for-blender` (Blender 3D/motion routing already covered via `motion-director`; no bundled GUI weights).
  - `FFmpeg/FFmpeg` & `mrdoob/three.js` (already supported via system FFmpeg and the existing HyperFrames registry).

## Implementation Steps
1. Add `tools/python/lossless_cut.py` (`keyframes`, `cut` subcommands with segment parser, EDL JSON input, keyframe snapping, optional lossless merge, and explicit smart re-encode).
2. Add `tools/python/sfx_master.py` (`mix` subcommand reading music bed + optional beat JSON / timeline JSON / explicit `--drop`, `--transitions`, `--finale` flags, synthesizing deterministic 48 kHz stereo SFX, applying `volume` + `alimiter:level=disabled`, and reporting measured LUFS & true peak via `ebur128`).
3. Upgrade `tools/python/twixtor_edit.py`:
   - Add `dedupe_frames()` and wire `dedupeThresh` (default `0.35`, `0` disables) into `render_from_plan()` before `DISOpticalFlow` with frame-index remapping so playback speed stays `<= 1.00x`.
   - Add `apply_halation()` (warm-gold highlight bloom, configurable `halationAmount`/`halationThresh`).
   - Add HyperFrames-grade transitions: `cut_the_curve_left`, `cut_the_curve_right`, `cut_the_curve_up`, `cut_the_curve_down`, `zoom_through`, `inverse_zoom_through` (partial ~12% travel, mirrored `power4.in`/`power4.out`, linear exit opacity over opaque black ground, matched peak blur, and Z-sign discipline).
   - Add `validate_vector_ledger()` + `check-seams` subcommand catching opposing-direction ping-pongs and unmotivated Z-sign flips.
4. Upgrade `tools/python/whisper_cut.py`:
   - Add `--backend`, `--diarize`, and `--hf-token-env` flags (reading HF token solely from the named env var, never logged).
   - Add pure-Python `build_speaker_turns()` -> `speakers.json` and `classify_caption_roles()` (`drop` / `rail` / `embed`, keeping `embed` scarce and spaced).
5. Update `skills/kinetic-montage/SKILL.md`, `skills/one-shot-edit/SKILL.md`, and `skills/talking-head-cut/SKILL.md` with the new workflows and overlay/seam laws.
6. Expand `tests/test_pipelines_python.js` with real FFmpeg/Python verification for all four tools.
7. Make targeted end-user updates to `README.md` and `CHANGELOG.md`.
8. Run `npm test` (logged to `Logs/npm-test.log`), verify `git diff --check`, write the summary artifact, commit, and push to `origin/main` (no `v*` tags).

## Edge Cases
- `lossless_cut.py`: clips with sparse keyframes (warn/snap cleanly or use `--smart-cut`), overlapping/out-of-range segments, missing audio tracks, non-existent files.
- `twixtor_edit.py`: static/short clips where deduplication drops almost everything (keep at least 2 frames when possible; never divide by zero or exceed `1.00x`), `check-seams` on 0- or 1-shot plans, `cut_the_curve` opaque `#000` stage ground preventing white flash.
- `sfx_master.py`: mono or non-48 kHz inputs (normalize via FFmpeg to 48 kHz stereo PCM WAV), empty transition lists, SFX never spilling past `durationSec`, `alimiter` with `level=disabled` to prevent hidden auto-makeup gain.
- `whisper_cut.py`: clean error when explicitly requested `--backend whisperx` isn't installed; deterministic pure helpers testable without downloading models.

## Verification Strategy
- Real FFmpeg synthetic MP4 test for `lossless_cut.py keyframes` and `cut --merge` (proving video/audio streams preserved without re-encode and duration valid).
- Synthetic WAV test for `sfx_master.py mix` verifying `-20 dBFS` input + riser/whoosh/bloom produces valid 48 kHz stereo mastered output and reports `integratedLufs` and `truePeakDbfs` cleanly.
- Unit tests for `dedupe_frames`, `cut_the_curve_*`, `zoom_through`, `inverse_zoom_through`, `validate_vector_ledger`, `apply_halation`, `build_speaker_turns`, and `classify_caption_roles` inside `tests/test_pipelines_python.js`.
- Full `npm test` passing cleanly with log written to `Logs/npm-test.log`.
