---
name: reverse-edit
description: Local, credit-free reference-video deconstruction workflow to analyze pacing, cut timestamps, caption layout and switch frames, beat drops, color looks, and transitions from an example edit before rebuilding with the user's own footage. Use when the user shares a reference video and asks to match its edit style, rhythm, captions, or transitions.
---

# Reference Edit Deconstruction (`reverse-edit`)

Break down any user-supplied reference video locally using contact sheets, audio beat analysis, and visual timeline composites—zero cloud credits required.

## Workflow

1. **Probe & Beat-Map the Reference:**
   - Call `vct_probe(filePath)` to record resolution, aspect ratio, FPS, codec, and exact duration.
   - Run `vct_beat_sync` on the reference audio to extract `bpm`, `downbeatsSec`, and major drop/onset timestamps.

2. **Map Every Cut, Act & Transition:**
   - Generate dense contact sheets (`tools/node/contact_sheet_video.mjs` or FFmpeg tile strips) across the full clip and zoomed strips around the drop and finale.
   - Record every act boundary (setup/dialogue vs. drop vs. finale), average shot length per act, and transition type (`hard cut`, `smooth_zoom_cross`, `whip`, `spin_zoom`, `glitch`, `radial tunnel`).

3. **Measure Typography, Framing & Color Tokens:**
   - Inspect frames around every caption change to record line count, relative vertical position (`yRatio`), weight, italic/serif pairing, color/glow hex values, and exact switch frames.
   - Note active-frame cropping (letterbox bars, aspect ratio, speaker framing tightness) and color mood (`warm_cinema`, `cool_noir`, `crisp_clean`, etc.) via `color_grade.py`.
   - Identify any watermarks, handles, or lower-thirds present in the reference so they are cleanly excluded—never copy third-party branding or unowned footage.

4. **Verify Cuts Visually (`timeline_view.py`):**
   - Run `python tools/python/timeline_view.py --input <ref> --out .vct/review/ref_timeline.png --start <s> --end <e>` on dense dialogue or drop sections to inspect waveform peaks alongside video frames in a single PNG.

5. **Rebuild & Quantitative Side-by-Side QA:**
   - Map the extracted grammar (timing, transition durations, caption hierarchy, color feel) onto the user's own approved footage and audio via `motion-director` (HyperFrames) or `kinetic-montage` (`twixtor_edit.py`).
   - Run `vct_qa`, compare side-by-side contact sheets, and run `python tools/python/scene_smart.py diff-ref --rendered <out.mp4> --reference <ref.mp4>` to record objective `SSIM` and `PSNR` parity before final export.
