# One-Shot AI Editing Upgrade Review

**Date:** 2026-12-28  
**Scope:** `tools/python/beat_sync.py`, `tools/python/scene_smart.py`, `tools/python/twixtor_edit.py`, `skills/one-shot-edit/SKILL.md`, `skills/kinetic-montage/SKILL.md`, `skills/reverse-edit/SKILL.md`, tests, and documentation.

## Findings & Fixes Applied During Real-Footage Validation

1. **Hero-face centering (`tools/python/scene_smart.py`):** On shots containing a secondary blurred face or mirror reflection (`clip_arm_reload_hd.mp4` @ `47.82–48.40s`), taking the median over *all* detected faces pulled `recommendedCx` to `0.4584`. Switching `recommendedCx`/`recommendedCy` to the median of `bestFace` (while keeping `safeCropRect` as the union of all faces for multi-speaker interviews) nailed the exact subject center (`recommendedCx: 0.1679`).
2. **Zero-face `None` guard (`tools/python/scene_smart.py`):** A dark/empty candidate scene produced `bestFace: None`, raising `TypeError` inside `analyze_faces_in_video`. Fixed cleanly with `next((s["bestFace"]["cx"] ...), 0.5)`.
3. **Real-world verification proof (`Logs/real-validation.log`, `Logs/real-validation-v2.log`):**
   - `twixtor_edit.py analyze-clip` caught fake 60fps duplication on the old pack clip (`duplicateFrameRatio: 0.7895`, `likelyFakeHighFps: true`, `sharpnessScore: 36.43`) vs the clean HD source (`0.0`, `false`, `135.13`).
   - `scene_smart.py detect-watermarks` + `analyze-faces` on the two-shot interview detected `activeRows: [656, 1263]`, the top-right static logo box (`staticEdgeDensity: 0.1343`), and `safeCropRect: [64, 679, 683, 980]`.
   - `beat_sync.py` automatically pinpointed the chorus drop at `primaryDropSec: 50.517s` (`score: 0.332`).
   - `scene_smart.py auto-plan` scored 29 single-cut scenes and generated 8 centered, unclipped, alternating hero shots automatically on the first pass (`test_auto_plan_sheet.png`).
4. **Repository hygiene:** Zero binary models or media files committed to Git (YuNet ONNX `228 KB` MIT model downloads on demand into `~/.cache/vct/models/`). `npm test` passed `184/184` (`Logs/npm-test.log`).

## Recommended Next Steps

- Optional: add a small CLI wrapper command in `tools/node/vct_cli.mjs` and an MCP action to invoke `scene_smart.py auto-plan` and `twixtor_edit.py render` directly from Studio if desired.
- Before publishing a new npm release, bump `package.json` and `plugin.json` to `2.2.0`, move `[Unreleased]` entries in `CHANGELOG.md`, push `main`, and only then tag `v2.2.0`.
