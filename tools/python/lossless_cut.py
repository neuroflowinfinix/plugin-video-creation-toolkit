#!/usr/bin/env python3
"""Keyframe-aware lossless clip extraction and concat CLI powered by FFmpeg."""

from __future__ import annotations

import argparse
import bisect
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def fail(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(code)


def _slug(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-").lower()
    return cleaned or "clip"


def parse_timecode(raw: str | float | int) -> float:
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val < 0:
            fail(f"Timestamp must be non-negative: {raw}")
        return val
    txt = str(raw).strip()
    if not txt:
        fail("Empty timestamp.")
    parts = txt.split(":")
    try:
        if len(parts) == 1:
            val = float(parts[0])
        elif len(parts) == 2:
            val = int(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            val = int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        else:
            fail(f"Invalid timestamp format: {raw}")
    except ValueError:
        fail(f"Invalid timestamp value: {raw}")
    if val < 0:
        fail(f"Timestamp must be non-negative: {raw}")
    return round(val, 4)


def parse_segments_spec(spec: str) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for idx, chunk in enumerate(spec.split(",")):
        item = chunk.strip()
        if not item:
            continue
        if "-" not in item:
            fail(f"Segment '{item}' must use 'start-end' format (e.g. '0:02-0:08').")
        start_s, end_s = item.split("-", 1)
        start = parse_timecode(start_s)
        end = parse_timecode(end_s)
        if end <= start:
            fail(f"Segment end ({end}s) must exceed start ({start}s).")
        segments.append({"start": start, "end": end, "label": f"seg_{idx + 1:02d}"})
    if not segments:
        fail("No valid segments provided.")
    return segments


def load_edl_segments(edl_path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(edl_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"Could not read EDL JSON {edl_path}: {exc}")

    rows: Any
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = data.get("segments") or data.get("keepSegments") or data.get("shots")
    else:
        rows = None
    if not isinstance(rows, list) or not rows:
        fail(f"EDL JSON {edl_path} must contain a non-empty list of segments.")

    out: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            fail(f"EDL entry #{idx + 1} must be an object.")
        s_raw = row.get("start", row.get("startSec", row.get("s")))
        e_raw = row.get("end", row.get("endSec", row.get("e")))
        if s_raw is None or e_raw is None:
            fail(f"EDL entry #{idx + 1} missing start/end timestamps.")
        start = parse_timecode(s_raw)
        end = parse_timecode(e_raw)
        if end <= start:
            fail(f"EDL entry #{idx + 1} end ({end}s) must exceed start ({start}s).")
        label = _slug(str(row.get("label") or row.get("tag") or f"seg_{idx + 1:02d}"))
        out.append({"start": start, "end": end, "label": label})
    return out


def probe_media_and_keyframes(input_path: Path, ffprobe_bin: str) -> dict[str, Any]:
    fmt_cmd = [
        ffprobe_bin, "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(input_path),
    ]
    try:
        fmt_proc = subprocess.run(fmt_cmd, capture_output=True, text=True, check=True, timeout=30)
    except FileNotFoundError:
        fail(f"Required binary '{ffprobe_bin}' not found in PATH.")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        fail(f"ffprobe failed on {input_path}: {exc}")

    info = json.loads(fmt_proc.stdout or "{}")
    duration = round(float((info.get("format") or {}).get("duration") or 0.0), 4)
    streams = info.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        fail(f"No video stream found in {input_path}.")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    kf_cmd = [
        ffprobe_bin, "-v", "quiet", "-select_streams", "v:0",
        "-skip_frame", "nokey",
        "-show_entries", "frame=best_effort_timestamp_time,pts_time",
        "-of", "json", str(input_path),
    ]
    try:
        kf_proc = subprocess.run(kf_cmd, capture_output=True, text=True, check=True, timeout=120)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        fail(f"ffprobe keyframe scan failed on {input_path}: {exc}")

    kf_data = json.loads(kf_proc.stdout or "{}")
    keyframes: list[float] = []
    for frame in kf_data.get("frames") or []:
        t_raw = frame.get("best_effort_timestamp_time")
        if t_raw in (None, "N/A"):
            t_raw = frame.get("pts_time")
        if t_raw in (None, "N/A"):
            continue
        t_val = round(float(t_raw), 4)
        if not keyframes or t_val > keyframes[-1]:
            keyframes.append(t_val)
    if not keyframes:
        keyframes = [0.0]

    gaps = [round(keyframes[i + 1] - keyframes[i], 4) for i in range(len(keyframes) - 1)]
    return {
        "ok": True,
        "inputPath": str(input_path),
        "durationSec": duration,
        "videoCodec": v_stream.get("codec_name"),
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "hasAudio": has_audio,
        "keyframeCount": len(keyframes),
        "maxGopSec": max(gaps) if gaps else round(duration, 4),
        "avgGopSec": round(sum(gaps) / len(gaps), 4) if gaps else round(duration, 4),
        "keyframesSec": keyframes,
    }


def snap_range_to_keyframes(start: float, end: float, keyframes: list[float], duration: float) -> tuple[float, float]:
    if not keyframes:
        return start, min(end, duration) if duration > 0 else end
    si = max(0, bisect.bisect_right(keyframes, start + 1e-4) - 1)
    snapped_start = keyframes[si]
    ei = bisect.bisect_left(keyframes, end - 1e-4)
    if ei < len(keyframes):
        snapped_end = keyframes[ei]
    else:
        snapped_end = duration if duration > snapped_start else end
    if duration > 0:
        snapped_end = min(snapped_end, duration)
    if snapped_end <= snapped_start:
        snapped_end = min(duration, end) if duration > 0 else end
    return round(snapped_start, 4), round(snapped_end, 4)


def _run_ffmpeg(cmd: list[str], label: str) -> None:
    with tempfile.TemporaryFile() as err_f:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_f)
        rc = proc.wait()
        err_f.seek(0)
        if rc != 0:
            fail(f"FFmpeg {label} failed ({rc}): {err_f.read().decode('utf-8', errors='replace')[:400]}")


def _escape_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")


def cut_segments(
    input_path: Path,
    segments: list[dict[str, Any]],
    out_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    *,
    snap_keyframes: bool = False,
    smart_cut: bool = False,
    merge_out: Path | None = None,
    crf: int = 14,
) -> dict[str, Any]:
    meta = probe_media_and_keyframes(input_path, ffprobe_bin)
    duration = float(meta["durationSec"])
    keyframes = list(meta["keyframesSec"])
    ext = input_path.suffix or ".mp4"
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: list[dict[str, Any]] = []
    out_files: list[Path] = []
    for idx, seg in enumerate(segments):
        req_s = float(seg["start"])
        req_e = min(float(seg["end"]), duration) if duration > 0 else float(seg["end"])
        if req_e <= req_s:
            fail(f"Segment {seg['label']} [{req_s}..{req_e}s] is outside media duration ({duration}s).")
        if snap_keyframes and not smart_cut:
            use_s, use_e = snap_range_to_keyframes(req_s, req_e, keyframes, duration)
        else:
            use_s, use_e = round(req_s, 4), round(req_e, 4)

        out_file = out_dir / f"{idx + 1:02d}_{seg['label']}{ext}"
        if smart_cut:
            cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{use_s:.4f}", "-i", str(input_path),
                "-t", f"{use_e - use_s:.4f}",
                "-map", "0:v:0", "-map", "0:a?",
                "-c:v", "libx264", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-movflags", "+faststart", str(out_file),
            ]
            mode = "smart_reencode"
        else:
            cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{use_s:.4f}", "-i", str(input_path),
                "-t", f"{use_e - use_s:.4f}",
                "-map", "0:v:0", "-map", "0:a?",
                "-c", "copy", "-avoid_negative_ts", "make_zero",
                "-movflags", "+faststart", str(out_file),
            ]
            mode = "lossless_copy"
        _run_ffmpeg(cmd, f"cut {seg['label']}")
        out_files.append(out_file)
        exported.append({
            "label": seg["label"],
            "requestedStartSec": req_s,
            "requestedEndSec": req_e,
            "startSec": use_s,
            "endSec": use_e,
            "durationSec": round(use_e - use_s, 4),
            "mode": mode,
            "path": str(out_file),
        })

    merged_path: str | None = None
    if merge_out is not None:
        merge_out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as list_f:
            list_path = Path(list_f.name)
            for f in out_files:
                list_f.write(f"file '{_escape_concat_path(f)}'\n")
        try:
            merge_cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_path),
                "-c", "copy", "-movflags", "+faststart", str(merge_out),
            ]
            _run_ffmpeg(merge_cmd, "concat merge")
            merged_path = str(merge_out)
        finally:
            list_path.unlink(missing_ok=True)

    return {
        "ok": True,
        "inputPath": str(input_path),
        "outDir": str(out_dir),
        "mergedPath": merged_path,
        "segmentCount": len(exported),
        "snapKeyframes": bool(snap_keyframes and not smart_cut),
        "smartCut": bool(smart_cut),
        "sourceMaxGopSec": meta["maxGopSec"],
        "segments": exported,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="VCT keyframe-aware lossless segment extractor and merger")
    sub = parser.add_subparsers(dest="command", required=True)

    p_kf = sub.add_parser("keyframes", help="Inspect video I-frame timestamps and GOP spacing")
    p_kf.add_argument("--input", required=True, help="Path to source video file")
    p_kf.add_argument("--ffprobe-path", default="ffprobe")

    p_cut = sub.add_parser("cut", help="Extract (and optionally merge) segments without generational loss")
    p_cut.add_argument("--input", required=True, help="Path to source video file")
    p_cut.add_argument("--segments", default="", help="Comma-separated ranges, e.g. '0:02-0:08,0:14-0:19'")
    p_cut.add_argument("--edl", default="", help="JSON EDL file (supports segments, keepSegments, or shots)")
    p_cut.add_argument("--out-dir", required=True, help="Directory for extracted segment clips")
    p_cut.add_argument("--snap-keyframes", action="store_true", help="Snap start/end bounds to enclosing I-frames")
    p_cut.add_argument("--smart-cut", action="store_true", help="Re-encode segment bounds for frame-exact cuts")
    p_cut.add_argument("--merge", default="", help="Optional lossless concat output MP4 path")
    p_cut.add_argument("--crf", type=int, default=14, help="CRF when --smart-cut is set (default: 14)")
    p_cut.add_argument("--ffmpeg-path", default="ffmpeg")
    p_cut.add_argument("--ffprobe-path", default="ffprobe")

    args = parser.parse_args()
    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        fail(f"Input video not found: {input_path}")

    if args.command == "keyframes":
        print(json.dumps(probe_media_and_keyframes(input_path, args.ffprobe_path), indent=2))
        return

    if bool(args.segments) == bool(args.edl):
        fail("Provide exactly one of --segments or --edl.")
    segments = parse_segments_spec(args.segments) if args.segments else load_edl_segments(Path(args.edl).resolve())
    merge_out = Path(args.merge).resolve() if args.merge else None
    result = cut_segments(
        input_path,
        segments,
        Path(args.out_dir).resolve(),
        ffmpeg_bin=args.ffmpeg_path,
        ffprobe_bin=args.ffprobe_path,
        snap_keyframes=bool(args.snap_keyframes),
        smart_cut=bool(args.smart_cut),
        merge_out=merge_out,
        crf=int(args.crf),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
