# One-Shot AI Editing Upgrade Summary

**Date:** 2026-12-28  
**Result:** Complete — `184/184` unit/contract tests pass (`Logs/npm-test.log`) and real-footage validation passed end-to-end (`Logs/real-validation-v2.log`).

## Created Files

- `tools/python/scene_smart.py` — Hard-cut scene segmentation, optional on-demand MIT YuNet 5-landmark face & frontalness scorer, multi-speaker union crop calculator, static corner watermark detector, FFmpeg SSIM/PSNR reference diffing, and one-command `auto-plan` generator (emits beat-locked `plan.json` + labeled candidate contact sheet).
- `skills/one-shot-edit/SKILL.md` — Master end-to-end editing workflow encoding source audits, pacing/loudness targets, audio transient pre-roll, single-gate visual QA, and zero-mistake defaults for future chats.
- `.artifacts/2026-12-28_one-shot-ai-editing-plan.md`
- `.artifacts/2026-12-28_one-shot-ai-editing-review.md`
- `.artifacts/2026-12-28_one-shot-ai-editing-summary.md`

## Modified Files

- `tools/python/beat_sync.py` — Added STFT sub-bass (`20–140 Hz`) drop detection (`primaryDropSec`, `dropCandidatesSec`), kick peaks (`kickTimesSec`), and normalized `energyCurve` while preserving all existing JSON keys.
- `tools/python/twixtor_edit.py` — Added cross-platform TrueType font discovery (`Inter`, `Bebas Neue`, `Lato`, `FreeSerifBoldItalic`, OS fallbacks), tracked dual-pass glowing captions, C1 Catmull-Rom spline camera path evaluation (`eval_camera_path`), optional drop flash, optional AI backend probe (`backends`), and one-command `--upload-out` (`CRF 14` slow) and `--sheet` outputs.
- `skills/kinetic-montage/SKILL.md` — Integrated `scene_smart.py`, `backends`, and sub-bass drop fields.
- `skills/reverse-edit/SKILL.md` — Added quantitative `diff-ref` (`SSIM`/`PSNR`) parity check.
- `tests/test_hooks.js` — Extended skill contract assertions from `8` to `9` skills.
- `tests/test_pipelines_python.js` — Added unit and CLI negative-path checks for `scene_smart.py`, `eval_camera_path`, and `twixtor_edit.py backends`.
- `README.md` & `CHANGELOG.md` — Targeted end-user-friendly updates covering one-shot smart editing, drop detection, spline cameras, and SSIM/PSNR parity checks.
