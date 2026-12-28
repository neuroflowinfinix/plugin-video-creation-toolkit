#!/usr/bin/env python3
"""Curated FFmpeg color-grading presets, crisp detail finishing, HDR->SDR check, and auto-grade helper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

GRADE_PRESETS: dict[str, dict[str, str]] = {
    "neutral_punch": {
        "summary": "Balanced clean contrast and gentle saturation lift for talking heads and tutorials.",
        "filter": "eq=contrast=1.06:brightness=0.01:saturation=1.06,unsharp=5:5:0.45:3:3:0.0",
    },
    "crisp_clean": {
        "summary": "Clean modern social-edit finish with subtle shadow clarity and tight detail sharpening.",
        "filter": "eq=contrast=1.09:brightness=0.015:saturation=1.08:gamma=1.04,colorbalance=bs=0.02:gs=0.01:rh=0.02:gh=0.005,unsharp=5:5:0.70:3:3:0.0",
    },
    "warm_cinema": {
        "summary": "Warm golden highlights balanced with subtle cool shadows for narrative storytelling.",
        "filter": "eq=contrast=1.10:brightness=-0.01:saturation=1.04,colorbalance=rs=-0.02:bs=0.04:rh=0.05:gh=0.02:bh=-0.03,unsharp=5:5:0.50:3:3:0.0",
    },
    "cool_noir": {
        "summary": "High-contrast slate and cyan mood with restrained saturation for dramatic edits.",
        "filter": "eq=contrast=1.16:brightness=-0.03:saturation=0.88,colorbalance=rs=-0.03:gs=0.01:bs=0.05:rh=-0.02:bh=0.03,unsharp=5:5:0.55:3:3:0.0",
    },
    "golden_editorial": {
        "summary": "Warm sunlit film feel with gentle lifted blacks and soft highlight warmth.",
        "filter": "eq=contrast=1.07:brightness=0.01:saturation=1.05:gamma=1.05,colorbalance=rs=0.02:gs=0.01:bs=-0.02:rh=0.06:gh=0.03:bh=-0.04",
    },
    "vibrant_reels": {
        "summary": "Punchy vertical-video look tuned for mobile OLED contrast without skin clipping.",
        "filter": "eq=contrast=1.11:brightness=0.01:saturation=1.14,unsharp=5:5:0.60:3:3:0.0",
    },
    "high_contrast_mono": {
        "summary": "Crisp monochrome contrast for throwback beats, dramatic quotes, or teaser cuts.",
        "filter": "hue=s=0,eq=contrast=1.22:brightness=-0.02,unsharp=5:5:0.65:3:3:0.0",
    },
}


def fail(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(code)


def get_preset_filter(name: str) -> str:
    key = name.strip().lower()
    if key not in GRADE_PRESETS:
        allowed = ", ".join(sorted(GRADE_PRESETS))
        raise KeyError(f"Unknown grade preset '{name}'. Available: {allowed}.")
    return GRADE_PRESETS[key]["filter"]


def compute_auto_grade_from_stats(
    mean_luma: float,
    std_luma: float,
    mean_sat: float,
    *,
    sharpen: bool = True,
) -> tuple[str, dict[str, float]]:
    """Map normalized [0..1] luminance/contrast/saturation statistics into a safe SDR FFmpeg eq filter."""
    mean_luma = max(0.0, min(1.0, float(mean_luma)))
    std_luma = max(0.0, min(0.5, float(std_luma)))
    mean_sat = max(0.0, min(1.0, float(mean_sat)))

    brightness = max(-0.08, min(0.08, (0.47 - mean_luma) * 0.35))
    contrast = max(0.95, min(1.22, 1.0 + (0.21 - std_luma) * 0.85))
    saturation = max(0.90, min(1.22, 1.0 + (0.28 - mean_sat) * 0.55))
    gamma = max(0.92, min(1.14, 1.0 + (0.42 - mean_luma) * 0.25))

    parts = [f"eq=contrast={contrast:.3f}:brightness={brightness:.3f}:saturation={saturation:.3f}:gamma={gamma:.3f}"]
    if sharpen:
        parts.append("unsharp=5:5:0.45:3:3:0.0")
    stats = {
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3),
        "saturation": round(saturation, 3),
        "gamma": round(gamma, 3),
    }
    return ",".join(parts), stats


def probe_is_hdr(input_path: Path, ffprobe_bin: str = "ffprobe") -> bool:
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=color_transfer,color_primaries",
        "-of",
        "json",
        str(input_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
    if proc.returncode != 0:
        return False
    try:
        streams = (json.loads(proc.stdout or "{}").get("streams") or [])
    except json.JSONDecodeError:
        return False
    if not streams:
        return False
    tr = str(streams[0].get("color_transfer") or "").lower()
    pr = str(streams[0].get("color_primaries") or "").lower()
    return tr in ("smpte2084", "arib-std-b67") or pr == "bt2020"


def hdr_to_sdr_prefix() -> str:
    return "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"


def sample_clip_stats(
    input_path: Path,
    start_sec: float = 0.0,
    samples: int = 5,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, float]:
    import numpy as np  # type: ignore

    w, h = 160, 90
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-i",
        str(input_path),
        "-vf",
        f"fps=1,scale={w}:{h}",
        "-frames:v",
        str(max(1, samples)),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=45)
    if proc.returncode != 0 or not proc.stdout:
        fail(f"Failed to sample frames from {input_path} for auto color grading.")
    frame_bytes = w * h * 3
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames <= 0:
        fail(f"No video frames decoded from {input_path}.")
    arr = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape((n_frames, h, w, 3)).astype(np.float32) / 255.0
    luma = 0.2126 * arr[:, :, :, 0] + 0.7152 * arr[:, :, :, 1] + 0.0722 * arr[:, :, :, 2]
    max_c = np.max(arr, axis=3)
    min_c = np.min(arr, axis=3)
    sat = np.where(max_c > 1e-4, (max_c - min_c) / np.maximum(max_c, 1e-4), 0.0)
    return {
        "framesSampled": float(n_frames),
        "meanLuma": round(float(np.mean(luma)), 4),
        "stdLuma": round(float(np.std(luma)), 4),
        "meanSat": round(float(np.mean(sat)), 4),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="VCT FFmpeg color-grading preset & auto-grade helper")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available color-grading presets")

    p_preset = sub.add_parser("preset", help="Print the FFmpeg -vf filter chain for a preset")
    p_preset.add_argument("name", help="Preset name")

    p_auto = sub.add_parser("auto", help="Analyze clip exposure/saturation and emit a safe FFmpeg -vf chain")
    p_auto.add_argument("--input", required=True, help="Path to source video file")
    p_auto.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_auto.add_argument("--samples", type=int, default=5, help="Number of frames to sample (default: 5)")
    p_auto.add_argument("--no-sharpen", action="store_true", help="Omit gentle unsharp finishing")
    p_auto.add_argument("--ffmpeg-path", default="ffmpeg")
    p_auto.add_argument("--ffprobe-path", default="ffprobe")

    args = parser.parse_args()
    if args.command == "list":
        print(json.dumps({"ok": True, "presets": GRADE_PRESETS}, indent=2))
        return

    if args.command == "preset":
        try:
            flt = get_preset_filter(args.name)
        except KeyError as exc:
            fail(str(exc))
        print(json.dumps({"ok": True, "preset": args.name.strip().lower(), "filter": flt}))
        return

    if args.command == "auto":
        input_path = Path(args.input).resolve()
        if not input_path.is_file():
            fail(f"Input video file not found: {input_path}")
        if args.start < 0:
            fail("--start must be non-negative.")
        if args.samples <= 0 or args.samples > 60:
            fail("--samples must be in [1, 60].")
        try:
            import numpy as np  # noqa: F401  # type: ignore
        except ImportError as exc:
            fail(f"Missing dependency ({exc.name}). Install with: pip install numpy")

        stats = sample_clip_stats(input_path, start_sec=args.start, samples=args.samples, ffmpeg_bin=args.ffmpeg_path)
        eq_filter, adjustments = compute_auto_grade_from_stats(
            stats["meanLuma"],
            stats["stdLuma"],
            stats["meanSat"],
            sharpen=not args.no_sharpen,
        )
        is_hdr = probe_is_hdr(input_path, args.ffprobe_path)
        full_filter = f"{hdr_to_sdr_prefix()},{eq_filter}" if is_hdr else eq_filter
        print(
            json.dumps(
                {
                    "ok": True,
                    "inputPath": str(input_path),
                    "isHdr": is_hdr,
                    "stats": stats,
                    "adjustments": adjustments,
                    "filter": full_filter,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
