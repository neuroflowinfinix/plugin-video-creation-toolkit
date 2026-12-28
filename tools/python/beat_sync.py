#!/usr/bin/env python3
"""Audio BPM, beat grid, downbeat, and onset extractor powered by librosa."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any


def fail(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(code)


def slugify(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-").lower()
    return cleaned or "audio"


def _load_audio_with_container_fallback(input_path: Path, librosa_mod: Any, ffmpeg_bin: str = "ffmpeg") -> tuple[Any, int]:
    try:
        return librosa_mod.load(str(input_path), sr=None, mono=True)
    except Exception as direct_exc:
        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".wav")
        Path(tmp_name).unlink(missing_ok=True)
        tmp_wav = Path(tmp_name)
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(input_path), "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(tmp_wav)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
            )
            if proc.returncode != 0 or not tmp_wav.is_file() or tmp_wav.stat().st_size == 0:
                fail(f"Failed to load audio from {input_path}: {direct_exc} (ffmpeg fallback: {(proc.stderr or '').strip()[:240]})")
            return librosa_mod.load(str(tmp_wav), sr=None, mono=True)
        except FileNotFoundError:
            fail(f"Failed to load audio from {input_path}: {direct_exc} (binary '{ffmpeg_bin}' not found for container extraction)")
        finally:
            try:
                import os
                os.close(tmp_fd)
            except OSError:
                pass
            tmp_wav.unlink(missing_ok=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="VCT librosa beat and onset extraction CLI")
    parser.add_argument("--input", required=True, help="Path to local audio or video file")
    parser.add_argument("--fps", type=float, default=30.0, help="Project FPS for frame alignment (default: 30)")
    parser.add_argument("--sensitivity", type=float, default=0.5, help="Onset sensitivity 0.1..1.0 (default: 0.5)")
    parser.add_argument("--out-dir", default="", help="Optional output directory for beat_sync JSON artifact")
    parser.add_argument("--ffmpeg-path", default="ffmpeg", help="FFmpeg binary for video container audio extraction")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        fail(f"Audio input file not found: {input_path}")
    if args.fps <= 0 or args.fps > 240:
        fail("--fps must be in (0, 240] (greater than 0 and at most 240).")
    if args.sensitivity <= 0.0 or args.sensitivity > 1.0:
        fail("--sensitivity must be between 0.0 (exclusive) and 1.0 (inclusive).")

    try:
        import librosa  # type: ignore
        import numpy as np  # type: ignore
    except ImportError as exc:
        fail(f"Missing audio analysis dependency ({exc.name}). Install with: pip install librosa numpy")

    y, sr = _load_audio_with_container_fallback(input_path, librosa, ffmpeg_bin=args.ffmpeg_path)

    if y is None or y.size == 0 or not sr or sr <= 0:
        fail(f"Audio stream is empty (0 samples) in {input_path}.")
    duration_sec = round(float(librosa.get_duration(y=y, sr=sr)), 3)

    tempo_raw, beat_frames_audio = librosa.beat.beat_track(y=y, sr=sr)
    if isinstance(tempo_raw, np.ndarray):
        bpm = round(float(tempo_raw.item() if tempo_raw.size == 1 else tempo_raw[0]), 2)
    else:
        bpm = round(float(tempo_raw), 2)

    beat_times = librosa.frames_to_time(beat_frames_audio, sr=sr)
    beats_sec = [round(float(t), 3) for t in beat_times]
    beat_frames = [int(round(t * args.fps)) for t in beat_times]
    downbeats_sec = [beats_sec[i] for i in range(0, len(beats_sec), 4)]

    delta = round(0.05 + (1.0 - args.sensitivity) * 0.25, 4)
    onset_frames_audio = librosa.onset.onset_detect(y=y, sr=sr, delta=delta, backtrack=True)
    onset_times = librosa.frames_to_time(onset_frames_audio, sr=sr)
    onsets_sec = [round(float(t), 3) for t in onset_times]
    onset_frames = [int(round(t * args.fps)) for t in onset_times]

    # Sub-bass (20–140 Hz) energy arc, kick peaks, and major drop candidates
    hop = 512
    n_fft = 2048
    stft_mag = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    bass_mask = (freqs >= 20.0) & (freqs <= 140.0)
    bass_rms = np.sqrt(np.mean(np.square(stft_mag[bass_mask, :]), axis=0)) if np.any(bass_mask) else np.zeros(stft_mag.shape[1])
    full_rms = np.sqrt(np.mean(np.square(stft_mag), axis=0))
    frame_times = librosa.frames_to_time(np.arange(full_rms.size), sr=sr, hop_length=hop)

    drop_candidates: list[dict[str, Any]] = []
    kick_times_sec: list[float] = []
    energy_curve: list[dict[str, float]] = []

    if full_rms.size >= 8:
        fps_env = sr / float(hop)
        win_prev = max(4, int(round(2.0 * fps_env)))
        win_next = max(4, int(round(1.5 * fps_env)))
        bass_norm = bass_rms / max(1e-6, float(np.percentile(bass_rms, 98)))
        full_norm = full_rms / max(1e-6, float(np.percentile(full_rms, 98)))

        # Compute drop score: sustained bass + overall energy jump over preceding 2s window
        scores = np.zeros_like(bass_norm)
        for i in range(win_prev, max(win_prev, bass_norm.size - win_next)):
            pre_b = float(np.mean(bass_norm[i - win_prev : i]))
            post_b = float(np.mean(bass_norm[i : i + win_next]))
            pre_f = float(np.mean(full_norm[i - win_prev : i]))
            post_f = float(np.mean(full_norm[i : i + win_next]))
            jump = max(0.0, post_b - pre_b) * 0.68 + max(0.0, post_f - pre_f) * 0.32
            scores[i] = jump * (0.55 + 0.45 * min(1.0, post_b))

        # Greedy peak picking separated by >= 6s
        min_gap_frames = max(1, int(round(6.0 * fps_env)))
        order = np.argsort(scores)[::-1]
        picked: list[int] = []
        for idx in order:
            sc = float(scores[idx])
            if sc < 0.08 or len(picked) >= 5:
                break
            if all(abs(int(idx) - p) >= min_gap_frames for p in picked):
                picked.append(int(idx))
        for idx in sorted(picked):
            t_raw = float(frame_times[idx])
            # Snap drop candidate to nearest detected beat within 0.25s if present
            if beats_sec:
                nearest = min(beats_sec, key=lambda b: abs(b - t_raw))
                t_snap = nearest if abs(nearest - t_raw) <= 0.25 else t_raw
            else:
                t_snap = t_raw
            drop_candidates.append(
                {
                    "timeSec": round(t_snap, 3),
                    "frame": int(round(t_snap * args.fps)),
                    "score": round(float(scores[idx]), 3),
                }
            )
        drop_candidates.sort(key=lambda d: d["score"], reverse=True)

        # Kick-band transient peaks separated by >= 0.22s
        bass_diff = np.maximum(0.0, np.diff(bass_norm, prepend=bass_norm[0]))
        k_thresh = max(0.10, float(np.percentile(bass_diff, 88)))
        min_k_gap = max(1, int(round(0.22 * fps_env)))
        last_k = -min_k_gap
        for i in range(1, bass_diff.size - 1):
            if bass_diff[i] >= k_thresh and bass_diff[i] >= bass_diff[i - 1] and bass_diff[i] >= bass_diff[i + 1]:
                if i - last_k >= min_k_gap:
                    kick_times_sec.append(round(float(frame_times[i]), 3))
                    last_k = i

        # Downsample energy curve to <= 40 buckets for compact JSON summaries
        n_buckets = min(40, max(4, int(round(duration_sec / 2.0))))
        edges = np.linspace(0, full_norm.size, n_buckets + 1, dtype=int)
        for bi in range(n_buckets):
            a, b = int(edges[bi]), int(edges[bi + 1])
            if b <= a:
                continue
            energy_curve.append(
                {
                    "t": round(float(frame_times[min(a, frame_times.size - 1)]), 2),
                    "energy": round(min(1.0, float(np.mean(full_norm[a:b]))), 3),
                    "bass": round(min(1.0, float(np.mean(bass_norm[a:b]))), 3),
                }
            )

    primary_drop_sec = drop_candidates[0]["timeSec"] if drop_candidates else (downbeats_sec[0] if downbeats_sec else None)

    payload: dict[str, Any] = {
        "ok": True,
        "inputPath": str(input_path),
        "durationSec": duration_sec,
        "sampleRate": int(sr),
        "fps": args.fps,
        "sensitivity": args.sensitivity,
        "bpm": bpm,
        "beatCount": len(beats_sec),
        "onsetCount": len(onsets_sec),
        "kickCount": len(kick_times_sec),
        "primaryDropSec": primary_drop_sec,
        "dropCandidatesSec": drop_candidates,
        "beatsSec": beats_sec,
        "beatFrames": beat_frames,
        "downbeatsSec": downbeats_sec,
        "kickTimesSec": kick_times_sec,
        "onsetsSec": onsets_sec,
        "onsetFrames": onset_frames,
        "energyCurve": energy_curve,
        "artifactPath": None,
    }

    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = out_dir / f"{slugify(input_path.stem)}_beat_sync.json"
        payload["artifactPath"] = str(artifact_path)
        artifact_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
