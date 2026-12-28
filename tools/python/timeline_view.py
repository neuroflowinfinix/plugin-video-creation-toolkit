#!/usr/bin/env python3
"""Render a compact visual timeline composite: filmstrip + waveform + word labels + cut bands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


def fail(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(code)


def probe_duration(input_path: Path, ffprobe_bin: str = "ffprobe") -> float:
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        str(input_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, timeout=30)
    except FileNotFoundError:
        fail(f"Required binary '{ffprobe_bin}' not found in PATH.")
    except subprocess.CalledProcessError as exc:
        fail(f"ffprobe failed on {input_path}: {(exc.stderr or '').strip() or exc}")
    data = json.loads(proc.stdout or "{}")
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    if dur <= 0.0:
        fail(f"Could not determine positive duration for {input_path}.")
    return dur


def load_waveform_envelope(
    input_path: Path,
    start_sec: float,
    end_sec: float,
    bins: int,
    ffmpeg_bin: str = "ffmpeg",
) -> list[float]:
    import numpy as np  # type: ignore

    dur = max(0.05, end_sec - start_sec)
    sr = 8000
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "s16le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=60)
    if proc.returncode != 0 or not proc.stdout:
        return [0.0] * bins
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return [0.0] * bins
    edges = np.linspace(0, samples.size, bins + 1, dtype=int)
    env: list[float] = []
    for i in range(bins):
        a, b = int(edges[i]), int(edges[i + 1])
        if b <= a:
            env.append(0.0)
        else:
            env.append(float(np.max(np.abs(samples[a:b]))))
    peak = max(env) if env else 0.0
    if peak > 1e-5:
        env = [min(1.0, v / peak) for v in env]
    return env


def extract_filmstrip_frames(
    input_path: Path,
    start_sec: float,
    end_sec: float,
    count: int,
    tile_w: int,
    tile_h: int,
    ffmpeg_bin: str = "ffmpeg",
) -> list[Any]:
    from PIL import Image  # type: ignore

    dur = max(0.05, end_sec - start_sec)
    step = dur / max(1, count)
    frames: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="vct-tlv-") as tmp_dir:
        tmp = Path(tmp_dir)
        for i in range(count):
            ts = start_sec + (i + 0.5) * step
            out_png = tmp / f"f_{i:02d}.png"
            cmd = [
                ffmpeg_bin,
                "-v",
                "error",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(input_path),
                "-frames:v",
                "1",
                "-vf",
                f"scale={tile_w}:{tile_h}:force_original_aspect_ratio=increase,crop={tile_w}:{tile_h}",
                str(out_png),
            ]
            subprocess.run(cmd, capture_output=True, timeout=30)
            if out_png.is_file():
                with Image.open(out_png) as im:
                    frames.append(im.convert("RGB"))
            else:
                frames.append(Image.new("RGB", (tile_w, tile_h), (18, 22, 28)))
    return frames


def load_json_items(path_str: str, key: str) -> list[dict[str, Any]]:
    if not path_str:
        return []
    p = Path(path_str).resolve()
    if not p.is_file():
        fail(f"JSON input file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict) and isinstance(data.get(key), list):
        return [x for x in data[key] if isinstance(x, dict)]
    return []


def render_timeline_composite(
    *,
    frames: list[Any],
    envelope: list[float],
    words: list[dict[str, Any]],
    cuts: list[dict[str, Any]],
    start_sec: float,
    end_sec: float,
    width: int = 1600,
    tile_h: int = 120,
) -> Any:
    from PIL import Image, ImageDraw, ImageFont  # type: ignore

    header_h = 34
    wave_h = 110
    words_h = 68
    total_h = header_h + tile_h + wave_h + words_h
    dur = max(0.05, end_sec - start_sec)

    def t_to_x(t: float) -> int:
        return int(round(((t - start_sec) / dur) * width))

    canvas = Image.new("RGB", (width, total_h), (12, 15, 20))
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = ImageFont.load_default()

    # Header bar + time ticks
    draw.rectangle([0, 0, width, header_h], fill=(18, 23, 30, 255))
    draw.text((10, 10), f"TIMELINE VIEW  {start_sec:.2f}s -> {end_sec:.2f}s  ({dur:.2f}s)", fill=(220, 232, 245, 255), font=font)
    n_ticks = max(2, min(10, int(dur) + 1))
    for i in range(n_ticks + 1):
        tt = start_sec + (dur * i) / n_ticks
        x = max(0, min(width - 1, t_to_x(tt)))
        draw.line([(x, header_h - 8), (x, header_h)], fill=(120, 150, 180, 255), width=1)
        if x < width - 48:
            draw.text((x + 3, header_h - 14), f"{tt:.2f}s", fill=(160, 195, 225, 255), font=font)

    # Filmstrip band
    n_frames = max(1, len(frames))
    fw = width / n_frames
    for i, frm in enumerate(frames):
        x0 = int(round(i * fw))
        x1 = int(round((i + 1) * fw))
        resized = frm.resize((max(1, x1 - x0), tile_h))
        canvas.paste(resized, (x0, header_h))
        draw.line([(x0, header_h), (x0, header_h + tile_h)], fill=(10, 12, 16, 190), width=1)

    # Waveform band
    wy0 = header_h + tile_h
    w_mid = wy0 + wave_h // 2
    draw.rectangle([0, wy0, width, wy0 + wave_h], fill=(16, 20, 27, 255))
    draw.line([(0, w_mid), (width, w_mid)], fill=(48, 62, 78, 255), width=1)
    if envelope:
        n_bins = len(envelope)
        for i, amp in enumerate(envelope):
            x = int(round((i / max(1, n_bins)) * width))
            half = max(1, int(round(amp * (wave_h * 0.44))))
            draw.line([(x, w_mid - half), (x, w_mid + half)], fill=(86, 196, 236, 220), width=1)

    # Cut overlays across filmstrip + waveform
    cut_colors = {
        "silence": (220, 62, 62, 72),
        "filler": (245, 166, 35, 84),
        "retake": (182, 86, 240, 84),
    }
    cut_border = {
        "silence": (245, 92, 92, 230),
        "filler": (255, 188, 64, 230),
        "retake": (208, 122, 255, 230),
    }
    for c in cuts:
        cs, ce = float(c.get("startSec", 0.0)), float(c.get("endSec", 0.0))
        if ce <= start_sec or cs >= end_sec:
            continue
        x0 = max(0, t_to_x(cs))
        x1 = min(width, max(x0 + 2, t_to_x(ce)))
        reason = str(c.get("reason") or "silence")
        draw.rectangle([x0, header_h, x1, wy0 + wave_h], fill=cut_colors.get(reason, cut_colors["silence"]))
        draw.rectangle([x0, header_h, x1, wy0 + wave_h], outline=cut_border.get(reason, cut_border["silence"]), width=1)
        if x1 - x0 >= 38:
            draw.text((x0 + 3, wy0 + 4), reason.upper(), fill=(255, 245, 245, 255), font=font)

    # Word labels band (2 alternating rows to prevent crowding)
    ly0 = wy0 + wave_h
    draw.rectangle([0, ly0, width, total_h], fill=(12, 16, 22, 255))
    draw.line([(0, ly0), (width, ly0)], fill=(45, 55, 70, 255), width=1)
    row_idx = 0
    for w in words:
        ws = float(w.get("startSec", 0.0))
        we = float(w.get("endSec", ws))
        if we <= start_sec or ws >= end_sec:
            continue
        txt = str(w.get("word") or "").strip()
        if not txt:
            continue
        x0 = max(0, t_to_x(ws))
        x1 = min(width, max(x0 + 10, t_to_x(we)))
        ry = ly0 + (8 if row_idx % 2 == 0 else 36)
        draw.rectangle([x0, ry, x1, ry + 20], fill=(34, 48, 66, 235), outline=(92, 152, 198, 220), width=1)
        draw.text((x0 + 3, ry + 4), txt[:18], fill=(238, 244, 252, 255), font=font)
        row_idx += 1

    return canvas


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="VCT compact visual timeline composite generator")
    parser.add_argument("--input", required=True, help="Path to source video or audio file")
    parser.add_argument("--out", required=True, help="Output PNG path")
    parser.add_argument("--start", type=float, default=0.0, help="Window start in seconds (default: 0)")
    parser.add_argument("--end", type=float, default=-1.0, help="Window end in seconds (default: media duration)")
    parser.add_argument("--frames", type=int, default=12, help="Number of filmstrip frames (default: 12)")
    parser.add_argument("--width", type=int, default=1600, help="Output composite width in pixels (default: 1600)")
    parser.add_argument("--words-json", default="", help="Optional words.json path from whisper_cut.py")
    parser.add_argument("--cuts-json", default="", help="Optional cuts.json path from whisper_cut.py")
    parser.add_argument("--ffmpeg-path", default="ffmpeg")
    parser.add_argument("--ffprobe-path", default="ffprobe")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        fail(f"Input media file not found: {input_path}")
    if args.frames <= 0 or args.frames > 60:
        fail("--frames must be in [1, 60].")
    if args.width < 320 or args.width > 4096:
        fail("--width must be in [320, 4096].")
    if args.start < 0:
        fail("--start must be non-negative.")

    try:
        import numpy as np  # noqa: F401  # type: ignore
        from PIL import Image  # noqa: F401  # type: ignore
    except ImportError as exc:
        fail(f"Missing visual timeline dependency ({exc.name}). Install with: pip install pillow numpy")

    total_dur = probe_duration(input_path, args.ffprobe_path)
    start_sec = min(args.start, max(0.0, total_dur - 0.05))
    end_sec = total_dur if args.end <= 0.0 else min(total_dur, args.end)
    if end_sec <= start_sec:
        fail("--end must be greater than --start and within media duration.")

    words = load_json_items(args.words_json, "words")
    cuts = load_json_items(args.cuts_json, "cuts")

    tile_w = max(48, args.width // args.frames)
    tile_h = 120
    frames = extract_filmstrip_frames(input_path, start_sec, end_sec, args.frames, tile_w, tile_h, args.ffmpeg_path)
    envelope = load_waveform_envelope(input_path, start_sec, end_sec, bins=min(args.width, 800), ffmpeg_bin=args.ffmpeg_path)
    img = render_timeline_composite(
        frames=frames,
        envelope=envelope,
        words=words,
        cuts=cuts,
        start_sec=start_sec,
        end_sec=end_sec,
        width=args.width,
        tile_h=tile_h,
    )

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))

    print(
        json.dumps(
            {
                "ok": True,
                "inputPath": str(input_path),
                "outputPath": str(out_path),
                "startSec": round(start_sec, 3),
                "endSec": round(end_sec, 3),
                "frames": len(frames),
                "wordsShown": sum(1 for w in words if float(w.get("endSec", 0)) > start_sec and float(w.get("startSec", 0)) < end_sec),
                "cutsShown": sum(1 for c in cuts if float(c.get("endSec", 0)) > start_sec and float(c.get("startSec", 0)) < end_sec),
                "width": img.width,
                "height": img.height,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
