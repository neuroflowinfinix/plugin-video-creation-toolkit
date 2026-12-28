# One-Shot Professional AI Editing Upgrade Plan

**Date:** 2026-12-28  
**Goal:** Equip `plugin-video-creation-toolkit` with automated scene segmentation, YuNet face/landmark framing, static corner watermark detection, sub-bass drop/kick beat analysis, C1 spline camera motion, real TrueType kinetic typography, optional AI backend adapters (`rife-ncnn-vulkan`, `realesrgan-ncnn-vulkan`, `rembg`), SSIM/PSNR reference diffing, and a unified `one-shot-edit` master skill so future sessions deliver After Effects / CapCut–grade edits in one pass.

## Research Findings (MIT / Apache 2.0 / BSD-3 Ecosystem)

- **`Breakthrough/PySceneDetect` (BSD-3):** Shot-cut segmentation prevents slicing across hard cuts or credit cards. Implemented directly via OpenCV HSV + luminance delta peak detection (with optional `scenedetect` upgrade).
- **OpenCV Zoo YuNet (`FaceDetectorYN`, MIT):** Fast CPU face + 5-landmark (eyes, nose, mouth corners) detection built into OpenCV 4.5+/5.x, solving clipped faces, two-shot cropping (co-star retention), and back-of-head rejection. Model (`~232 KB` `face_detection_yunet_2023mar.onnx`) is fetched on demand into user cache/workspace (never bloated into the npm tarball).
- **`danielgatis/rembg` (MIT), `nihui/rife-ncnn-vulkan` (MIT), `xinntao/Real-ESRGAN-ncnn-vulkan` (BSD-3):** Optional AI matting, frame interpolation, and upscaling adapters probed portably with clean fallbacks.
- **`nexu-io/openmotion` (Apache 2.0), `iart-ai/motion-design-skills` (MIT), `RajaskaJanuardani/motion-craft` (MIT), `kmilo93sd/agent-video-editor` (MIT):** Distilled C1 Catmull-Rom spline camera curves, pacing tables, `-14` to `-11 LUFS` / `<= -1.0 dBTP` mix targets, SFX transient pre-roll (`2–4` frames), transition variety auditing, and quantitative `SSIM`/`PSNR` reference parity checks.
- **Excluded:** GPL-3.0 (`RobustVideoMatting`), proprietary/commercial-restricted (`Remotion`), and paid cloud-only APIs (`ElevenLabs`, `HeyGen Cloud`).

## Implementation Plan

1. **Upgrade `tools/python/beat_sync.py`:**
   - Preserve all existing JSON keys.
   - Add STFT sub-bass (`20–140 Hz`) drop detector (`dropCandidatesSec`, `primaryDropSec`), kick-peak tracker (`kickTimesSec`), and normalized energy arc (`energyCurve`).
2. **Add `tools/python/scene_smart.py`:**
   - Subcommands: `detect-scenes`, `analyze-faces`, `detect-watermarks`, `download-models`, `diff-ref`, and `auto-plan`.
   - Detects hard cuts, active letterbox bounds, static corner/lower-third watermarks, frontal face & 5-landmark quality scores (rejecting back-of-head/dark/hazy/blurry/duplicate-heavy shots), multi-speaker safe crop rectangles, C1 camera paths, and generates a ready-to-render beat-locked `plan.json` plus a labeled visual verification contact sheet.
3. **Upgrade `tools/python/twixtor_edit.py`:**
   - Real OS TrueType font discovery (`InterDisplay-BlackItalic`, `BebasNeue`, `FreeSerifBoldItalic`, `Inter-Bold`, `Lato`, `DejaVuSans-Bold`) with tracked letter spacing, dual-pass glow, drop shadow, standalone single-line centering, and optional `fontPath` override.
   - C1 Catmull-Rom spline camera path evaluation (`cameraPath`) alongside beat-reactive micro-zoom/shake.
   - Transition variety selector (no back-to-back repeats) + optional drop flash micro-hit.
   - Optional AI backend probe (`backends` subcommand: `rife-ncnn-vulkan`, `realesrgan-ncnn-vulkan`, `rembg`, `yunet`) and one-command `--upload-out` (`CRF 14` slow) + `--sheet` (visual QA sheet) outputs.
4. **Skills, Presets, Tests & Docs:**
   - Add `skills/one-shot-edit/SKILL.md`.
   - Refine `skills/kinetic-montage/SKILL.md` and `skills/reverse-edit/SKILL.md` to reference `scene_smart.py`, sub-bass drops, `backends`, and `diff-ref`.
   - Update `tests/test_pipelines_python.js` and `tests/test_hooks.js` (9 skills).
   - Update `README.md` and `CHANGELOG.md` (`[Unreleased]`, end-user friendly, zero internal symbols).
   - Run full `npm test` (`Logs/npm-test.log`) and real-world validation on user-provided media (`Logs/real-validation.log`, zero media committed).
   - Write review & summary artifacts in `.artifacts/`, commit cleanly, and push `origin main` (no `v*` tags).

## Edge Cases & Guardrails

- Pure retail isolation: zero hardcoded local paths, zero brand/user-specific names, zero committed binaries/models/videos.
- Graceful fallback when YuNet ONNX or optional `ncnn`/`rembg` tools are absent (clear JSON status + deterministic OpenCV fallback).
- Zero `stderr=subprocess.PIPE` deadlocks (always use temporary files for FFmpeg stderr).
