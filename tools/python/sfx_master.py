#!/usr/bin/env python3
"""Procedural SFX layering and broadcast-safe loudness mastering CLI."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

SAMPLE_RATE = 48000


def fail(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(code)


def _run_ffmpeg_capture(cmd: list[str], label: str) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if proc.returncode != 0:
        fail(f"FFmpeg {label} failed ({proc.returncode}): {(proc.stderr or '')[:400]}")
    return proc.stderr or ""


def decode_to_stereo_f32(input_path: Path, ffmpeg_bin: str = "ffmpeg", duration_sec: float | None = None) -> Any:
    import numpy as np  # type: ignore

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = Path(tf.name)
    try:
        cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(input_path)]
        if duration_sec is not None and duration_sec > 0:
            cmd += ["-t", f"{duration_sec:.4f}"]
        cmd += ["-ac", "2", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(tmp_wav)]
        _run_ffmpeg_capture(cmd, "decode")
        with wave.open(str(tmp_wav), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if data.size == 0:
            fail(f"Decoded 0 audio samples from {input_path}.")
        return data.reshape(-1, 2)
    finally:
        tmp_wav.unlink(missing_ok=True)


def _write_stereo_wav(path: Path, audio: Any) -> None:
    import numpy as np  # type: ignore

    clipped = np.clip(audio, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _bandpass_fft(noise: Any, lo_hz: float, hi_hz: float) -> Any:
    import numpy as np  # type: ignore

    n = noise.shape[0]
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    spec = np.fft.rfft(noise)
    mask = ((freqs >= lo_hz) & (freqs <= hi_hz)).astype(np.float32)
    taper = np.clip((freqs - lo_hz * 0.7) / max(1.0, lo_hz * 0.3), 0.0, 1.0) * np.clip(
        (hi_hz * 1.3 - freqs) / max(1.0, hi_hz * 0.3), 0.0, 1.0
    )
    return np.fft.irfft(spec * np.maximum(mask, taper), n=n).astype(np.float32)


def synth_riser(dur_sec: float = 0.80, gain: float = 0.24, seed: int = 11) -> Any:
    import numpy as np  # type: ignore

    n = max(16, int(round(dur_sec * SAMPLE_RATE)))
    t = np.linspace(0.0, dur_sec, n, endpoint=False, dtype=np.float32)
    p = t / max(1e-4, dur_sec)
    env = np.power(p, 2.2) * np.sin(np.minimum(1.0, (1.0 - p) * 28.0) * (math.pi * 0.5))
    rng = np.random.default_rng(seed)
    n_l = _bandpass_fft(rng.standard_normal(n).astype(np.float32), 260.0, 4800.0)
    n_r = _bandpass_fft(rng.standard_normal(n).astype(np.float32), 260.0, 4800.0)
    sweep_phase = 2.0 * math.pi * np.cumsum(55.0 + 145.0 * (p ** 2)) / SAMPLE_RATE
    sub = np.sin(sweep_phase).astype(np.float32) * 0.55
    left = (n_l * 0.45 + sub) * env * gain
    right = (n_r * 0.45 + sub) * env * gain
    return np.stack([left, right], axis=1)


def synth_drop_slam(dur_sec: float = 0.48, gain: float = 0.42, seed: int = 23) -> Any:
    import numpy as np  # type: ignore

    n = max(16, int(round(dur_sec * SAMPLE_RATE)))
    t = np.linspace(0.0, dur_sec, n, endpoint=False, dtype=np.float32)
    freq = 36.0 + 82.0 * np.exp(-t * 14.0)
    phase = 2.0 * math.pi * np.cumsum(freq) / SAMPLE_RATE
    sub = np.sin(phase).astype(np.float32) * np.exp(-t * 5.8)
    rng = np.random.default_rng(seed)
    punch = _bandpass_fft(rng.standard_normal(n).astype(np.float32), 80.0, 1400.0) * np.exp(-t * 28.0) * 0.35
    sig = (sub + punch) * gain
    return np.stack([sig, sig], axis=1)


def synth_whoosh(dur_sec: float = 0.16, gain: float = 0.16, seed: int = 37, pan: float = 0.0) -> Any:
    import numpy as np  # type: ignore

    n = max(16, int(round(dur_sec * SAMPLE_RATE)))
    t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    env = np.power(np.sin(t * math.pi), 1.6)
    rng = np.random.default_rng(seed)
    body = _bandpass_fft(rng.standard_normal(n).astype(np.float32), 380.0, 3200.0)
    body = body / max(1e-4, float(np.max(np.abs(body))))
    l_g = math.cos((pan + 1.0) * math.pi * 0.25)
    r_g = math.sin((pan + 1.0) * math.pi * 0.25)
    sig = body * env * gain
    return np.stack([sig * l_g * 1.4, sig * r_g * 1.4], axis=1)


def synth_finale_bloom(dur_sec: float = 0.60, gain: float = 0.28, seed: int = 53) -> Any:
    import numpy as np  # type: ignore

    n = max(16, int(round(dur_sec * SAMPLE_RATE)))
    t = np.linspace(0.0, dur_sec, n, endpoint=False, dtype=np.float32)
    p = t / max(1e-4, dur_sec)
    env = np.power(np.sin(p * math.pi), 1.35)
    sub = np.sin(2.0 * math.pi * np.cumsum(62.0 - 28.0 * p) / SAMPLE_RATE).astype(np.float32) * 0.65
    rng = np.random.default_rng(seed)
    air_l = _bandpass_fft(rng.standard_normal(n).astype(np.float32), 520.0, 3800.0) * 0.18
    air_r = _bandpass_fft(rng.standard_normal(n).astype(np.float32), 520.0, 3800.0) * 0.18
    return np.stack([(sub + air_l) * env * gain, (sub + air_r) * env * gain], axis=1)


def _overlay(dst: Any, src: Any, start_sec: float, cutoff_sec: float) -> bool:
    if start_sec >= cutoff_sec:
        return False
    idx0 = int(round(start_sec * SAMPLE_RATE))
    if idx0 < 0:
        src = src[-idx0:]
        idx0 = 0
    max_end = min(dst.shape[0], int(round(cutoff_sec * SAMPLE_RATE)))
    idx1 = min(max_end, idx0 + src.shape[0])
    if idx1 <= idx0:
        return False
    dst[idx0:idx1] += src[: idx1 - idx0]
    return True


def measure_loudness(audio_path: Path, ffmpeg_bin: str = "ffmpeg") -> dict[str, float | None]:
    stderr = _run_ffmpeg_capture(
        [ffmpeg_bin, "-hide_banner", "-nostats", "-i", str(audio_path), "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
        "ebur128",
    )
    i_match = re.findall(r"\bI:\s*(-?\d+(?:\.\d+)?)\s*LUFS", stderr)
    lra_match = re.findall(r"\bLRA:\s*(-?\d+(?:\.\d+)?)\s*LU", stderr)
    pk_match = re.findall(r"\bPeak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", stderr)
    return {
        "integratedLufs": float(i_match[-1]) if i_match else None,
        "loudnessRangeLu": float(lra_match[-1]) if lra_match else None,
        "truePeakDbfs": float(pk_match[-1]) if pk_match else None,
    }


def mix_and_master(
    music_path: Path,
    out_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    drop_sec: float | None = None,
    transitions_sec: list[float] | None = None,
    finale_sec: float | None = None,
    preroll_ms: float = 45.0,
    fade_out_sec: float = 1.6,
    sfx_tail_guard_sec: float = 1.5,
    gain_db: float = 0.5,
    limiter_ceiling: float = 0.82,
    duration_sec: float | None = None,
    slowed_reverb: bool = False,
    speed_factor: float = 0.88,
    reverb_wet: float = 0.24,
) -> dict[str, Any]:
    import numpy as np  # type: ignore

    src_for_mix = music_path
    sr_tmp: Path | None = None
    if slowed_reverb:
        sf = max(0.65, min(1.0, float(speed_factor)))
        wet = max(0.05, min(0.60, float(reverb_wet)))
        fd, name = tempfile.mkstemp(suffix=".wav")
        import os
        os.close(fd)
        sr_tmp = Path(name)
        sr_filter = (
            f"asetrate={int(round(SAMPLE_RATE * sf))},aresample={SAMPLE_RATE},"
            f"aecho=0.82:{min(0.92, 0.55 + wet):.2f}:48|96|152:{wet:.2f}|{wet * 0.72:.2f}|{wet * 0.45:.2f}"
        )
        _run_ffmpeg_capture(
            [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(music_path), "-ac", "2", "-ar", str(SAMPLE_RATE), "-af", sr_filter, "-c:a", "pcm_s16le", str(sr_tmp)],
            "slowed-reverb",
        )
        src_for_mix = sr_tmp

    try:
        bed = decode_to_stereo_f32(src_for_mix, ffmpeg_bin=ffmpeg_bin, duration_sec=duration_sec).copy()
    finally:
        if sr_tmp is not None:
            sr_tmp.unlink(missing_ok=True)
    total_dur = bed.shape[0] / SAMPLE_RATE
    cutoff_sec = max(0.0, total_dur - max(0.0, sfx_tail_guard_sec)) if sfx_tail_guard_sec > 0 else total_dur
    sfx_bus = np.zeros_like(bed)
    events = {"drop": False, "whooshes": 0, "finale": False}

    if drop_sec is not None and 0.0 <= drop_sec < total_dur:
        riser = synth_riser(0.80)
        slam = synth_drop_slam(0.48)
        _overlay(sfx_bus, riser, drop_sec - 0.80, total_dur)
        events["drop"] = _overlay(sfx_bus, slam, drop_sec, total_dur)

    preroll = preroll_ms / 1000.0
    for idx, t_cut in enumerate(transitions_sec or []):
        if t_cut <= 0.0 or t_cut >= cutoff_sec:
            continue
        pan = -0.32 if (idx % 2 == 0) else 0.32
        if _overlay(sfx_bus, synth_whoosh(0.16, seed=37 + idx * 7, pan=pan), t_cut - preroll, cutoff_sec):
            events["whooshes"] += 1

    if finale_sec is not None and 0.0 <= finale_sec < total_dur:
        events["finale"] = _overlay(sfx_bus, synth_finale_bloom(0.60), finale_sec, total_dur)

    mixed = bed + sfx_bus
    if fade_out_sec > 0.0:
        nf = min(mixed.shape[0], int(round(fade_out_sec * SAMPLE_RATE)))
        if nf > 0:
            curve = np.power(np.cos(np.linspace(0.0, math.pi * 0.5, nf, dtype=np.float32)), 1.6)[:, None]
            mixed[-nf:] *= curve

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        raw_mix_wav = Path(tf.name)
    try:
        _write_stereo_wav(raw_mix_wav, mixed)
        # Always pass level=disabled so FFmpeg alimiter never injects hidden auto-makeup gain.
        af = f"volume={gain_db:.2f}dB,alimiter=limit={limiter_ceiling:.3f}:attack=5:release=50:level=disabled"
        cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw_mix_wav), "-af", af]
        if out_path.suffix.lower() in (".m4a", ".mp4", ".aac"):
            cmd += ["-c:a", "aac", "-b:a", "320k", "-ar", str(SAMPLE_RATE)]
        else:
            cmd += ["-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE)]
        cmd.append(str(out_path))
        _run_ffmpeg_capture(cmd, "master")
    finally:
        raw_mix_wav.unlink(missing_ok=True)

    loudness = measure_loudness(out_path, ffmpeg_bin=ffmpeg_bin)
    return {
        "ok": True,
        "inputPath": str(music_path),
        "outputPath": str(out_path),
        "durationSec": round(total_dur, 4),
        "sampleRate": SAMPLE_RATE,
        "channels": 2,
        "slowedReverb": bool(slowed_reverb),
        "speedFactor": round(float(speed_factor), 3) if slowed_reverb else 1.0,
        "gainDb": gain_db,
        "limiterCeiling": limiter_ceiling,
        "events": events,
        **loudness,
    }


def _load_times_from_json(path: Path, key: str) -> list[float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if key == "drop":
        val = data.get("primaryDropSec")
        return [float(val)] if val is not None else []
    shots = data.get("shots") or []
    return [float(s["s"]) for i, s in enumerate(shots) if i > 0 and s.get("trans", "none") != "none"]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="VCT procedural SFX layering and broadcast loudness mastering CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_mix = sub.add_parser("mix", help="Layer drop riser/slam, whooshes, and finale bloom onto a music bed")
    p_mix.add_argument("--input", required=True, help="Source music bed (WAV/MP3/M4A/MP4)")
    p_mix.add_argument("--out", required=True, help="Output mastered WAV or M4A path")
    p_mix.add_argument("--beat-json", default="", help="Optional beat_sync.py JSON for automatic primaryDropSec")
    p_mix.add_argument("--plan-json", default="", help="Optional montage timeline JSON for transition timestamps")
    p_mix.add_argument("--drop", type=float, default=None, help="Override drop impact time in seconds")
    p_mix.add_argument("--transitions", default="", help="Comma-separated transition times in seconds")
    p_mix.add_argument("--finale", type=float, default=None, help="Optional finale bloom time in seconds")
    p_mix.add_argument("--preroll-ms", type=float, default=45.0, help="Pre-roll whooshes before cuts (default: 45ms)")
    p_mix.add_argument("--fade-out", type=float, default=1.6, help="Smooth tail fade-out in seconds (default: 1.6)")
    p_mix.add_argument("--sfx-tail-guard", type=float, default=1.5, help="Keep whooshes silent in final N seconds")
    p_mix.add_argument("--gain-db", type=float, default=0.5, help="Pre-limiter gain in dB (default: 0.5)")
    p_mix.add_argument("--limiter", type=float, default=0.82, help="Linear peak ceiling (0.82 ~ -1.7 dBFS)")
    p_mix.add_argument("--duration", type=float, default=None, help="Optional duration trim in seconds")
    p_mix.add_argument("--slowed-reverb", action="store_true", help="Apply pitch-down slowed + stereo hall reverb before mastering")
    p_mix.add_argument("--speed-factor", type=float, default=0.88, help="Slowed playback rate in [0.65, 1.0] (default: 0.88)")
    p_mix.add_argument("--reverb-wet", type=float, default=0.24, help="Hall reverb wet mix in [0.05, 0.60] (default: 0.24)")
    p_mix.add_argument("--ffmpeg-path", default="ffmpeg")

    args = parser.parse_args()
    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        fail(f"Input audio not found: {input_path}")
    if not (0.05 <= float(args.limiter) <= 1.0):
        fail("--limiter must be in [0.05, 1.0].")
    if not (0.65 <= float(args.speed_factor) <= 1.0):
        fail("--speed-factor must be in [0.65, 1.0].")

    try:
        import numpy as np  # noqa: F401  # type: ignore
    except ImportError as exc:
        fail(f"Missing dependency ({exc.name}). Install with: pip install numpy")

    drop_sec = args.drop
    if drop_sec is None and args.beat_json:
        drops = _load_times_from_json(Path(args.beat_json).resolve(), "drop")
        drop_sec = drops[0] if drops else None

    trans_times: list[float] = []
    if args.transitions.strip():
        trans_times = [float(x.strip()) for x in args.transitions.split(",") if x.strip()]
    elif args.plan_json:
        trans_times = _load_times_from_json(Path(args.plan_json).resolve(), "transitions")

    result = mix_and_master(
        input_path,
        Path(args.out).resolve(),
        ffmpeg_bin=args.ffmpeg_path,
        drop_sec=drop_sec,
        transitions_sec=trans_times,
        finale_sec=args.finale,
        preroll_ms=float(args.preroll_ms),
        fade_out_sec=float(args.fade_out),
        sfx_tail_guard_sec=float(args.sfx_tail_guard),
        gain_db=float(args.gain_db),
        limiter_ceiling=float(args.limiter),
        duration_sec=args.duration,
        slowed_reverb=bool(args.slowed_reverb),
        speed_factor=float(args.speed_factor),
        reverb_wet=float(args.reverb_wet),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
