#!/usr/bin/env python3
"""Velocity montage & vertical framing engine: optical-flow slow-mo, duplicate-frame audit, eased transitions, and tunnel finale."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any


def fail(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(code)


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def ease_out_expo(t: float) -> float:
    t = clamp(t)
    return 1.0 if t >= 1.0 else 1.0 - math.pow(2.0, -9.2 * t)


def ease_in_cubic(t: float) -> float:
    t = clamp(t)
    return t * t * t


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - math.pow(-2.0 * t + 2.0, 3.0) / 2.0


def twixtor_velocity_curve(n_out: int, min_vel: float = 0.42, max_vel: float = 1.00) -> Any:
    """Smooth U-shaped velocity ramp that hits beat boundaries crisp and slows the core (never > max_vel)."""
    import numpy as np  # type: ignore

    if n_out <= 0:
        raise ValueError("n_out must be positive.")
    if min_vel <= 0.0 or max_vel > 1.0 or min_vel > max_vel:
        raise ValueError("Expected 0 < min_vel <= max_vel <= 1.0.")
    u = np.linspace(0.0, 1.0, max(2, n_out), dtype=np.float64)
    base = np.clip(0.42 + 0.58 * np.exp(-9.0 * u) + 0.48 * np.exp(-10.0 * (1.0 - u)), 0.42, 1.00)
    if min_vel == 0.42 and max_vel == 1.00:
        return base[:n_out]
    norm = (base - 0.42) / 0.58
    return np.clip(min_vel + norm * (max_vel - min_vel), min_vel, max_vel)[:n_out]


def scale_velocity_for_fps(vel_curve: Any, src_fps: float, out_fps: float) -> Any:
    """Convert real-time speed multipliers (<= 1.00x) into source-frames-per-output-frame increments."""
    if src_fps <= 0.0 or out_fps <= 0.0:
        raise ValueError("FPS values must be positive.")
    return vel_curve * min(1.0, float(src_fps) / float(out_fps))


def detect_duplicate_frame_ratio(frame_diffs: list[float], threshold: float = 0.25) -> float:
    if not frame_diffs:
        return 0.0
    dupes = sum(1 for d in frame_diffs if float(d) < threshold)
    return round(dupes / len(frame_diffs), 4)


def verify_unique_montage_shots(shots: list[dict[str, Any]], out_fps: float) -> list[dict[str, Any]]:
    """Reject overlapping source windows and verify velocity curves never exceed 1.00x."""
    used: dict[str, list[tuple[float, float, str]]] = {}
    verified: list[dict[str, Any]] = []
    for sh in shots:
        if sh.get("mode", "montage") != "montage":
            verified.append(dict(sh))
            continue
        dur = float(sh["e"]) - float(sh["s"])
        if dur <= 0.0:
            raise ValueError(f"Shot '{sh.get('tag', 'shot')}' must have e > s.")
        n_out = max(2, int(round(dur * out_fps)))
        vel = twixtor_velocity_curve(
            n_out,
            min_vel=float(sh.get("min_vel", 0.42)),
            max_vel=float(sh.get("max_vel", 1.00)),
        )
        assert float(vel.max()) <= 1.0001
        ss = float(sh["ss"])
        se = ss + float(dur * float(vel.mean()))
        if "se_max" in sh:
            se = min(se, float(sh["se_max"]))
        src = str(sh["src"])
        tag = str(sh.get("tag") or src)
        for a, b, prev_tag in used.get(src, []):
            if not (se <= a - 0.10 or ss >= b + 0.10):
                raise ValueError(f"Overlapping/duplicate source window: {tag} overlaps {prev_tag} on {src}.")
        used.setdefault(src, []).append((ss, se, tag))
        item = dict(sh)
        item["se_calc"] = round(se, 4)
        item["avg_speed"] = round(float(vel.mean()), 4)
        verified.append(item)
    return verified


def analyze_clip(input_path: Path, start_sec: float = 0.0, sample_frames: int = 30) -> dict[str, Any]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        fail(f"Failed to open video: {input_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = round(total_frames / fps, 3) if fps > 0 else 0.0
    if start_sec > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

    frames: list[Any] = []
    for _ in range(max(2, sample_frames)):
        ok, frm = cap.read()
        if not ok:
            break
        frames.append(frm)
    cap.release()
    if not frames:
        fail(f"No readable frames in {input_path} starting at {start_sec}s.")

    diffs = [
        float(np.mean(np.abs(frames[i + 1].astype(np.float32) - frames[i].astype(np.float32))))
        for i in range(len(frames) - 1)
    ]
    dupe_ratio = detect_duplicate_frame_ratio(diffs)
    mid = frames[len(frames) // 2]
    gray = cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY)
    row_means = gray.mean(axis=1)
    active_rows = np.where(row_means > 8.0)[0]
    active_y = [int(active_rows[0]), int(active_rows[-1])] if active_rows.size else [0, max(0, height - 1)]
    laplacian_var = round(float(cv2.Laplacian(gray[active_y[0] : active_y[1] + 1, :], cv2.CV_64F).var()), 2)

    return {
        "ok": True,
        "inputPath": str(input_path),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "durationSec": duration,
        "framesSampled": len(frames),
        "duplicateFrameRatio": dupe_ratio,
        "likelyFakeHighFps": bool(fps >= 48.0 and dupe_ratio >= 0.35),
        "activeRows": active_y,
        "activeHeight": active_y[1] - active_y[0] + 1,
        "sharpnessScore": laplacian_var,
    }


def ease_in_quart(t: float) -> float:
    x = clamp(t)
    return x * x * x * x


def ease_out_quart(t: float) -> float:
    x = 1.0 - clamp(t)
    return 1.0 - x * x * x * x


def dedupe_frames(frames: list[Any], thresh: float = 0.35) -> tuple[list[Any], list[int]]:
    """Strip near-identical frozen frames before optical flow while preserving temporal index mapping."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    if len(frames) <= 2 or thresh <= 0.0:
        return list(frames), list(range(len(frames)))

    unique: list[Any] = [frames[0]]
    keep_positions: list[int] = [0]
    prev_small = cv2.resize(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)

    for i in range(1, len(frames)):
        cur_small = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        mad = float(np.mean(np.abs(cur_small - prev_small)))
        if mad >= thresh:
            unique.append(frames[i])
            keep_positions.append(i)
            prev_small = cur_small

    if len(unique) == 1:
        unique.append(frames[-1])
        keep_positions.append(len(frames) - 1)

    src_idx = np.arange(len(frames), dtype=np.float64)
    mapped = np.interp(src_idx, np.asarray(keep_positions, dtype=np.float64), np.arange(len(unique), dtype=np.float64))
    return unique, [int(round(v)) for v in mapped]


# Directional vector metadata for static seam verification (HyperFrames motion-doctrine).
SEAM_VECTORS: dict[str, tuple[str, int, int]] = {
    "whip_left": ("x", -1, 0),
    "cut_the_curve_left": ("x", -1, 0),
    "whip_right": ("x", 1, 0),
    "cut_the_curve_right": ("x", 1, 0),
    "whip_up": ("y", -1, 0),
    "cut_the_curve_up": ("y", -1, 0),
    "cut_the_curve_down": ("y", 1, 0),
    "zoom_through": ("z", 0, 1),
    "smooth_zoom_cross": ("z", 0, 1),
    "inverse_zoom_through": ("z", 0, -1),
}


def validate_vector_ledger(shots: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate transition direction continuity and Z-sign discipline across a shot timeline."""
    ledger: list[dict[str, Any]] = []
    warnings: list[str] = []
    prev_vec: tuple[str, int, int] | None = None
    prev_trans: str | None = None

    for idx in range(1, len(shots)):
        sh = shots[idx]
        ttype = str(sh.get("trans", "none") or "none")
        motivated = bool(sh.get("chapterBreak") or sh.get("cause"))
        vec = SEAM_VECTORS.get(ttype)
        row: dict[str, Any] = {
            "seamIndex": idx,
            "cutSec": round(float(sh.get("s", 0.0)), 4),
            "tag": sh.get("tag", f"shot_{idx}"),
            "trans": ttype,
            "axis": vec[0] if vec else "none",
            "dir": vec[1] if vec else 0,
            "zSign": vec[2] if vec else 0,
            "motivated": motivated,
        }
        ledger.append(row)

        if vec is not None and prev_vec is not None and not motivated:
            axis, direction, z_sign = vec
            p_axis, p_dir, p_z = prev_vec
            if axis in ("x", "y") and axis == p_axis and direction == -p_dir:
                warnings.append(
                    f"Seam #{idx} ({row['tag']} @ {row['cutSec']}s): ping-pong flip {prev_trans} -> {ttype} without chapterBreak/cause."
                )
            elif axis == "z" and p_axis == "z" and z_sign != 0 and p_z != 0 and z_sign == -p_z:
                warnings.append(
                    f"Seam #{idx} ({row['tag']} @ {row['cutSec']}s): Z-sign flip {prev_trans} -> {ttype} without chapterBreak/cause."
                )

        if ttype not in ("none", "smooth_zoom_cross", "cut_the_curve_left", "cut_the_curve_right", "cut_the_curve_up", "cut_the_curve_down"):
            if prev_trans == ttype and not motivated:
                warnings.append(
                    f"Seam #{idx} ({row['tag']} @ {row['cutSec']}s): repeated accent transition '{ttype}' back-to-back."
                )

        if vec is not None:
            prev_vec = vec
        elif motivated:
            prev_vec = None
        prev_trans = ttype

    return {"ok": len(warnings) == 0, "seamCount": len(ledger), "warningCount": len(warnings), "warnings": warnings, "ledger": ledger}


def trans_duration(ttype: str) -> float:
    return {
        "whip_soft": 0.34,
        "spin_zoom": 0.30,
        "whip_left": 0.26,
        "whip_right": 0.26,
        "whip_up": 0.26,
        "zoom_glitch": 0.26,
        "smooth_zoom_cross": 0.26,
        "cut_the_curve_left": 0.34,
        "cut_the_curve_right": 0.34,
        "cut_the_curve_up": 0.34,
        "cut_the_curve_down": 0.34,
        "zoom_through": 0.36,
        "inverse_zoom_through": 0.40,
    }.get(ttype, 0.0)


def _apply_rgb_split(frame_bgr: Any, shift_px: int) -> Any:
    if shift_px <= 0:
        return frame_bgr
    out = frame_bgr.copy()
    out[:, shift_px:, 2] = frame_bgr[:, :-shift_px, 2]
    out[:, :-shift_px, 0] = frame_bgr[:, shift_px:, 0]
    return out


def apply_transition(frame_a: Any, frame_b: Any, ttype: str, p: float, seed: int = 0) -> Any:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    h, w = frame_a.shape[:2]
    p = clamp(p)

    # HyperFrames cut-the-curve: ~12% partial travel, mirrored power4.in/out, opaque #000 ground (no white flash).
    if ttype in ("cut_the_curve_left", "cut_the_curve_right", "cut_the_curve_up", "cut_the_curve_down"):
        horiz = ttype in ("cut_the_curve_left", "cut_the_curve_right")
        sign = -1.0 if ttype in ("cut_the_curve_left", "cut_the_curve_up") else 1.0
        travel = (w if horiz else h) * 0.12
        stage = np.zeros_like(frame_a)
        if p < 0.5:
            q = p * 2.0
            disp = sign * travel * ease_in_quart(q)
            opacity = max(0.0, 1.0 - 0.85 * q)
            blur_px = int(round(18.0 * q))
            src = frame_a
        else:
            q = (p - 0.5) * 2.0
            disp = -sign * travel * (1.0 - ease_out_quart(q))
            opacity = 0.15 + 0.85 * ease_out_expo(q)
            blur_px = int(round(18.0 * (1.0 - ease_out_expo(q))))
            src = frame_b
        m = np.float32([[1.0, 0.0, disp if horiz else 0.0], [0.0, 1.0, 0.0 if horiz else disp]])
        warped = cv2.warpAffine(src, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        out = cv2.addWeighted(warped, opacity, stage, 1.0 - opacity, 0)
        k = max(1, blur_px | 1)
        if k > 1:
            out = cv2.blur(out, (k, 1) if horiz else (1, k))
        return out

    # HyperFrames Z-axis velocity-matched cuts preserving d(scale)/dt sign on both sides over #000 ground.
    if ttype in ("zoom_through", "inverse_zoom_through"):
        push = ttype == "zoom_through"
        stage = np.zeros_like(frame_a)
        if p < 0.5:
            q = p * 2.0
            e = q * q * q
            scale = (1.0 + 0.20 * e) if push else (1.0 - 0.20 * e)
            opacity = max(0.15, 1.0 - 0.85 * q)
            blur_px = int(round(18.0 * q))
            src = frame_a
        else:
            q = (p - 0.5) * 2.0
            e = ease_out_expo(q)
            scale = (0.75 + 0.25 * e) if push else (1.25 - 0.25 * e)
            opacity = 0.15 + 0.85 * e
            blur_px = int(round(18.0 * (1.0 - e)))
            src = frame_b
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, scale)
        warped = cv2.warpAffine(src, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        out = cv2.addWeighted(warped, opacity, stage, 1.0 - opacity, 0)
        k = max(1, blur_px | 1)
        if k > 1:
            out = cv2.GaussianBlur(out, (k, k), 0)
        return out

    if ttype == "smooth_zoom_cross":
        e = 0.5 - 0.5 * math.cos(p * math.pi)
        ma = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, 1.0 + 0.09 * e)
        mb = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, 1.09 - 0.09 * e)
        wa = cv2.warpAffine(frame_a, ma, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        wb = cv2.warpAffine(frame_b, mb, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return cv2.addWeighted(wa, 1.0 - e, wb, e, 0)

    if ttype == "whip_soft":
        e = ease_in_out_cubic(p)
        shift = int(round(e * w * 0.18))
        a_s = np.roll(frame_a, -shift, axis=1)
        b_s = np.roll(frame_b, int(round((1.0 - e) * w * 0.18)), axis=1)
        out = cv2.addWeighted(a_s, 1.0 - e, b_s, e, 0)
        kx = max(1, int(1 + 20 * math.sin(p * math.pi)) | 1)
        return cv2.blur(out, (kx, 1)) if kx > 1 else out

    if ttype == "spin_zoom":
        e = ease_in_out_cubic(p)
        bell = math.sin(p * math.pi)
        ma = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 11.0 * ease_in_cubic(p), 1.0 + 0.72 * ease_in_cubic(p))
        mb = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -11.0 * ease_in_cubic(1.0 - p), 1.0 + 0.72 * ease_in_cubic(1.0 - p))
        wa = cv2.warpAffine(frame_a, ma, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        wb = cv2.warpAffine(frame_b, mb, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        out = cv2.addWeighted(wa, 1.0 - e, wb, e, 0)
        if bell > 0.25:
            ks = max(1, int(1 + 9 * bell) | 1)
            out = cv2.GaussianBlur(out, (ks, ks), 0)
        return out

    if ttype == "zoom_glitch":
        e = 0.5 - 0.5 * math.cos(p * math.pi)
        s = math.sin(p * math.pi)
        ma = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, 1.0 + 0.12 * e)
        mb = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, 1.12 - 0.12 * e)
        wa = cv2.warpAffine(frame_a, ma, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        wb = cv2.warpAffine(frame_b, mb, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        out = cv2.addWeighted(wa, 1.0 - e, wb, e, 0)
        rng = np.random.default_rng(seed + int(p * 8))
        for _ in range(int(2 + 3 * s)):
            y0 = int(rng.integers(0, max(1, h - 70)))
            sh = min(h - y0, int(rng.integers(14, 58)))
            dx = int(rng.integers(-int(36 * s), int(36 * s) + 1))
            out[y0 : y0 + sh] = np.roll(out[y0 : y0 + sh], dx, axis=1)
        return _apply_rgb_split(out, int(round(8 * s)))

    if ttype in ("whip_left", "whip_right"):
        e = ease_in_out_cubic(p)
        shift = int(round(e * w))
        canvas = np.empty_like(frame_a)
        if ttype == "whip_left":
            if w - shift > 0:
                canvas[:, : w - shift] = frame_a[:, shift:]
            if shift > 0:
                canvas[:, w - shift :] = frame_b[:, :shift]
        else:
            if shift > 0:
                canvas[:, :shift] = frame_b[:, w - shift :]
            if w - shift > 0:
                canvas[:, shift:] = frame_a[:, : w - shift]
        kx = max(1, int(1 + 32 * math.sin(p * math.pi)) | 1)
        return cv2.blur(canvas, (kx, 1)) if kx > 1 else canvas

    if ttype == "whip_up":
        e = ease_in_out_cubic(p)
        shift = int(round(e * h))
        canvas = np.empty_like(frame_a)
        if h - shift > 0:
            canvas[: h - shift, :] = frame_a[shift:, :]
        if shift > 0:
            canvas[h - shift :, :] = frame_b[:shift, :]
        ky = max(1, int(1 + 40 * math.sin(p * math.pi)) | 1)
        return cv2.blur(canvas, (1, ky)) if ky > 1 else canvas

    return frame_a if p < 0.5 else frame_b


def build_clean_lut() -> Any:
    import numpy as np  # type: ignore

    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    g = np.power(x, 0.84)
    sc = g * g * (3.0 - 2.0 * g)
    base = np.clip((0.55 * g + 0.45 * sc - 0.008) / 0.992, 0.0, 1.0)
    sw = np.exp(-np.square(base / 0.34))
    hw = np.exp(-np.square((base - 0.68) / 0.32))
    b = np.clip(base + sw * 0.026 - hw * 0.012, 0.0, 1.0)
    gr = np.clip(base + sw * 0.012 + hw * 0.008, 0.0, 1.0)
    r = np.clip(base - sw * 0.016 + hw * 0.028, 0.0, 1.0)
    return np.dstack([np.round(b * 255.0).astype(np.uint8), np.round(gr * 255.0).astype(np.uint8), np.round(r * 255.0).astype(np.uint8)])


def apply_halation(img_bgr: Any, thresh: int = 202, amount: float = 0.14) -> Any:
    """Apply subtle warm-gold 35mm highlight bloom above luminance threshold."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    if amount <= 0.0:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = np.clip((gray.astype(np.float32) - float(thresh)) / max(1.0, 255.0 - float(thresh)), 0.0, 1.0)
    hi = img_bgr.astype(np.float32) * mask[:, :, None]
    glow = cv2.GaussianBlur(hi, (0, 0), 14.0)
    glow[:, :, 0] *= 0.68
    glow[:, :, 1] *= 0.90
    glow[:, :, 2] *= 1.18
    return np.clip(img_bgr.astype(np.float32) + glow * float(amount), 0.0, 255.0).astype(np.uint8)


def apply_crisp_cc(img_bgr: Any, lut_bgr: Any, soft_cc: bool = False, halation_amount: float = 0.0, halation_thresh: int = 202) -> Any:
    import cv2  # type: ignore

    b_fine = cv2.GaussianBlur(img_bgr, (0, 0), 0.75)
    b_mid = cv2.GaussianBlur(img_bgr, (0, 0), 2.10)
    if soft_cc:
        sharp = cv2.addWeighted(img_bgr, 1.95, b_fine, -0.80, 0)
        sharp = cv2.addWeighted(sharp, 1.0, b_mid, -0.15, 0)
    else:
        sharp = cv2.addWeighted(img_bgr, 2.45, b_fine, -1.18, 0)
        sharp = cv2.addWeighted(sharp, 1.0, b_mid, -0.27, 0)
    out = cv2.LUT(sharp, lut_bgr)
    ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 1] = cv2.convertScaleAbs(ycrcb[:, :, 1], alpha=0.97, beta=3.8)
    ycrcb[:, :, 2] = cv2.convertScaleAbs(ycrcb[:, :, 2], alpha=0.95, beta=6.4)
    graded = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return apply_halation(graded, thresh=halation_thresh, amount=halation_amount) if halation_amount > 0.0 else graded


def build_odd_mosaic(tile_frames: list[Any], out_w: int, out_h: int, grid: int = 5) -> Any:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    g = grid if grid % 2 == 1 else grid + 1
    tw, th = out_w // g, out_h // g
    wall = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    n = max(1, len(tile_frames))
    mid = g // 2
    idx = 0
    for r in range(g):
        for c in range(g):
            use_i = (n // 2) if (r == mid and c == mid) else (idx % n)
            tile = cv2.convertScaleAbs(cv2.resize(tile_frames[use_i], (tw, th), interpolation=cv2.INTER_AREA), alpha=0.86, beta=0)
            y0, x0 = r * th, c * tw
            wall[y0 : y0 + th, x0 : x0 + tw] = tile
            idx += 1
    return wall


def radial_zoom_blur(img: Any, strength: float) -> Any:
    """5-pass half-res doubling radial blur to prevent concentric ring banding."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    if strength <= 0.005:
        return img
    h, w = img.shape[:2]
    hw, hh = max(1, w // 2), max(1, h // 2)
    work = cv2.resize(img, (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    max_s = strength * 0.44
    for step_idx in range(5):
        ds = max_s * (0.5 ** (4 - step_idx))
        m1 = cv2.getRotationMatrix2D((hw * 0.5, hh * 0.5), 0.0, 1.0 + ds * 0.45)
        m2 = cv2.getRotationMatrix2D((hw * 0.5, hh * 0.5), 0.0, 1.0 + ds)
        s1 = cv2.warpAffine(work, m1, (hw, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        s2 = cv2.warpAffine(work, m2, (hw, hh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        work = 0.46 * work + 0.32 * s1 + 0.22 * s2
    up = cv2.resize(np.clip(work, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(up, (0, 0), 0.7)


def _load_plan(plan_path: Path) -> dict[str, Any]:
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("shots"), list) or not data["shots"]:
        fail("Plan JSON must be an object containing a non-empty 'shots' array.")
    return data


def _resolve_media(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    if not p.is_file():
        fail(f"Referenced media file not found: {p}")
    return p


def eval_camera_path(path_pts: list[list[float]], lt: float) -> tuple[float, float, float, float] | None:
    """Evaluate a C1 Catmull-Rom spline camera path [[t, cx, cy, zoom, rotDeg], ...] at normalized time lt."""
    if not path_pts:
        return None
    pts = sorted([[float(v) for v in p[:5]] + ([0.0] * max(0, 5 - len(p))) for p in path_pts], key=lambda p: p[0])
    t = clamp(lt)
    if len(pts) == 1 or t <= pts[0][0]:
        return (pts[0][1], pts[0][2], pts[0][3], pts[0][4])
    if t >= pts[-1][0]:
        return (pts[-1][1], pts[-1][2], pts[-1][3], pts[-1][4])
    idx = 0
    for i in range(len(pts) - 1):
        if pts[i][0] <= t <= pts[i + 1][0]:
            idx = i
            break
    p0 = pts[max(0, idx - 1)]
    p1 = pts[idx]
    p2 = pts[idx + 1]
    p3 = pts[min(len(pts) - 1, idx + 2)]
    span = max(1e-6, p2[0] - p1[0])
    u = clamp((t - p1[0]) / span)
    u2, u3 = u * u, u * u * u
    out: list[float] = []
    for k in range(1, 5):
        v0, v1, v2, v3 = p0[k], p1[k], p2[k], p3[k]
        val = 0.5 * ((2.0 * v1) + (-v0 + v2) * u + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * u2 + (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * u3)
        out.append(float(val))
    return (clamp(out[0]), clamp(out[1]), max(0.85, out[2]), out[3])


def detect_ai_backends() -> dict[str, Any]:
    """Portably probe optional AI enhancement binaries and Python packages."""
    import importlib.util
    import os
    import shutil

    yunet_candidates = [
        Path(os.environ["VCT_YUNET_MODEL"]).expanduser() if os.environ.get("VCT_YUNET_MODEL") else None,
        Path.cwd() / ".vct" / "models" / "face_detection_yunet_2023mar.onnx",
        Path.home() / ".cache" / "vct" / "models" / "face_detection_yunet_2023mar.onnx",
    ]
    yunet_path = next((str(p) for p in yunet_candidates if p and p.is_file() and p.stat().st_size > 10_000), None)
    return {
        "ok": True,
        "opencvDisOpticalFlow": importlib.util.find_spec("cv2") is not None,
        "yunetFaceDetector": {"available": yunet_path is not None, "modelPath": yunet_path},
        "rifeNcnnVulkan": {"available": shutil.which("rife-ncnn-vulkan") is not None, "path": shutil.which("rife-ncnn-vulkan")},
        "realesrganNcnnVulkan": {"available": shutil.which("realesrgan-ncnn-vulkan") is not None, "path": shutil.which("realesrgan-ncnn-vulkan")},
        "rembgMatting": importlib.util.find_spec("rembg") is not None,
        "pySceneDetect": importlib.util.find_spec("scenedetect") is not None,
        "fasterWhisper": importlib.util.find_spec("faster_whisper") is not None,
    }


def _discover_font(role: str, size: int, explicit_path: str = "") -> Any:
    from PIL import ImageFont  # type: ignore

    role_candidates = {
        "display": [
            "/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf",
            "/usr/share/fonts/opentype/bebas-neue/BebasNeue-Regular.otf",
            "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "C:/Windows/Fonts/impact.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "lead": [
            "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
            "/usr/share/fonts/truetype/lato/Lato-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "script": [
            "/usr/share/fonts/truetype/freefont/FreeSerifBoldItalic.ttf",
            "/System/Library/Fonts/Supplemental/Georgia Bold Italic.ttf",
            "C:/Windows/Fonts/georgiaz.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
        ],
    }
    candidates = ([explicit_path] if explicit_path else []) + role_candidates.get(role, role_candidates["lead"])
    for c in candidates:
        if c and Path(c).is_file():
            try:
                return ImageFont.truetype(c, size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_tracked(draw: Any, txt: str, y: int, fnt: Any, tracking: int, fill: Any, cw: int) -> None:
    if not txt:
        return
    tw = sum(draw.textlength(ch, font=fnt) for ch in txt) + tracking * max(0, len(txt) - 1)
    x = (cw - tw) * 0.5
    for ch in txt:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + tracking


def _render_caption_rgba(
    width: int,
    lead: str,
    mid: str,
    script: str,
    mid_rgb: tuple[int, int, int],
    *,
    font_path: str = "",
) -> Any:
    import numpy as np  # type: ignore
    from PIL import Image, ImageDraw, ImageFilter  # type: ignore

    scale = max(0.35, width / 1080.0)
    ch = max(140, int(round(320 * scale)))
    f_lead = _discover_font("lead", max(12, int(round(30 * scale))))
    mid_px = max(20, int(round((84 if (not lead and not script) else 58) * scale)))
    f_mid = _discover_font("display", mid_px, explicit_path=font_path)
    f_scr = _discover_font("script", max(18, int(round(56 * scale))))
    canvas = np.zeros((ch, width, 4), dtype=np.float32)

    def draw_line(txt: str, y: int, fnt: Any, tracking: int, rgb: tuple[int, int, int], glow: bool) -> None:
        if not txt:
            return
        m = Image.new("L", (width, ch), 0)
        _draw_tracked(ImageDraw.Draw(m), txt, y, fnt, tracking, 255, width)
        sh = np.roll(np.roll(np.asarray(m.filter(ImageFilter.GaussianBlur(max(2.0, 6.0 * scale))), dtype=np.float32) / 255.0, max(2, int(round(4 * scale))), axis=0), 2, axis=1)
        canvas[:, :, 3] = np.clip(canvas[:, :, 3] + sh * 0.86 * (1.0 - canvas[:, :, 3]), 0.0, 1.0)
        if glow:
            g_wide = np.asarray(m.filter(ImageFilter.GaussianBlur(max(3.0, 10.0 * scale))), dtype=np.float32) / 255.0
            g_tight = np.asarray(m.filter(ImageFilter.GaussianBlur(max(1.5, 3.5 * scale))), dtype=np.float32) / 255.0
            ga = np.clip(g_wide * 0.44 + g_tight * 0.52, 0.0, 1.0) * 0.80
            for ci, val in enumerate(rgb):
                canvas[:, :, ci] = canvas[:, :, ci] * (1.0 - ga) + (val / 255.0) * ga
            canvas[:, :, 3] = np.clip(canvas[:, :, 3] + ga * (1.0 - canvas[:, :, 3]), 0.0, 1.0)
        mf = np.asarray(m, dtype=np.float32) / 255.0
        for ci, val in enumerate(rgb):
            canvas[:, :, ci] = canvas[:, :, ci] * (1.0 - mf) + (val / 255.0) * mf
        canvas[:, :, 3] = np.clip(canvas[:, :, 3] + mf, 0.0, 1.0)

    if lead:
        draw_line(lead, int(round(48 * scale)), f_lead, max(1, int(round(6 * scale))), (248, 250, 252), False)
    if mid:
        y_mid = (ch - mid_px) // 2 - int(round(8 * scale)) if (not lead and not script) else int(round(92 * scale))
        draw_line(mid, y_mid, f_mid, max(1, int(round(2 * scale))), mid_rgb, True)
    if script:
        draw_line(script, int(round((94 * scale) + mid_px)), f_scr, 1, (246, 206, 120), True)
    return np.clip(canvas * 255.0, 0, 255).astype(np.uint8)


def _blend_rgba_center(dst_bgr: Any, ov_rgba: Any, center_y: int, opacity: float) -> None:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    if opacity <= 0.01:
        return
    oh, ow = ov_rgba.shape[:2]
    h, w = dst_bgr.shape[:2]
    y0 = max(0, center_y - oh // 2)
    y1 = min(h, y0 + oh)
    sub = ov_rgba[: y1 - y0, : min(w, ow)]
    bgr = sub[:, :, [2, 1, 0]].astype(np.float32)
    a = (sub[:, :, 3:4].astype(np.float32) / 255.0) * clamp(opacity)
    roi = dst_bgr[y0:y1, : sub.shape[1]].astype(np.float32)
    dst_bgr[y0:y1, : sub.shape[1]] = np.clip(roi * (1.0 - a) + bgr * a, 0, 255).astype(np.uint8)


def _write_qa_sheet(video_path: Path, out_sheet: Path, duration_sec: float) -> None:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    cols, rows = 4, 3
    tw, th = 270, 480
    sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    ts_list = np.linspace(0.05, max(0.06, duration_sec - 0.08), cols * rows)
    for i, ts in enumerate(ts_list):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
        ok, frm = cap.read()
        if not ok:
            continue
        r, c = divmod(i, cols)
        tile = cv2.resize(frm, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (tw, 26), (10, 12, 16), -1)
        cv2.putText(tile, f"{ts:05.2f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 235, 255), 1, cv2.LINE_AA)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cap.release()
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_sheet), sheet)


def render_from_plan(
    plan_path: Path,
    out_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    *,
    upload_out: Path | None = None,
    sheet_out: Path | None = None,
) -> dict[str, Any]:
    import tempfile

    import cv2  # type: ignore
    import numpy as np  # type: ignore

    plan = _load_plan(plan_path)
    base_dir = plan_path.parent
    out_w = int(plan.get("width", 1080))
    out_h = int(plan.get("height", 1920))
    out_fps = int(plan.get("fps", 60))
    crf = int(plan.get("crf", 11))
    total_dur = float(plan.get("durationSec") or max(float(s["e"]) for s in plan["shots"]))
    kicks = np.array(plan.get("kicksSec") or [], dtype=np.float64)
    shots = verify_unique_montage_shots(plan["shots"], float(out_fps))
    audio_path = _resolve_media(str(plan["audioPath"]), base_dir) if plan.get("audioPath") else None
    lut = build_clean_lut()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid_cache: dict[tuple[int, int], tuple[Any, Any]] = {}

    def interp_flow(f0: Any, f1: Any, fl_f: Any, fl_b: Any, frac: float) -> Any:
        if frac < 0.22:
            return f0
        if frac > 0.78:
            return f1
        hh, ww = f0.shape[:2]
        g = grid_cache.get((hh, ww))
        if g is None:
            yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
            g = (xx, yy)
            grid_cache[(hh, ww)] = g
        xx, yy = g
        w0 = cv2.remap(f0, xx - fl_f[:, :, 0] * frac, yy - fl_f[:, :, 1] * frac, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w1 = cv2.remap(f1, xx - fl_b[:, :, 0] * (1.0 - frac), yy - fl_b[:, :, 1] * (1.0 - frac), interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        bl = cv2.addWeighted(w0, 1.0 - frac, w1, frac, 0)
        return cv2.addWeighted(bl, 1.32, cv2.GaussianBlur(bl, (0, 0), 0.7), -0.32, 0)

    dedupe_thresh = float(plan.get("dedupeThresh", 0.35))
    halation_amount = float(plan.get("halationAmount", 0.0))
    halation_thresh = int(plan.get("halationThresh", 202))
    frames_raw_total = 0
    frames_unique_total = 0

    loaded: list[list[Any]] = []
    for sh in shots:
        vp = _resolve_media(str(sh["src"]), base_dir)
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            fail(f"Failed to open source clip: {vp}")
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or out_fps)
        ss = float(sh["ss"])
        dur = float(sh["e"]) - float(sh["s"])
        se = float(sh.get("se_calc", ss + dur)) + 0.14
        if "se_max" in sh:
            se = min(se, float(sh["se_max"]))
        crop_y = sh.get("crop_y")
        crop_rect = sh.get("crop_rect")
        cap.set(cv2.CAP_PROP_POS_MSEC, ss * 1000.0)
        raw: list[Any] = []
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            cur_t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if crop_rect and len(crop_rect) == 4:
                x0, y0, x1, y1 = [int(v) for v in crop_rect]
                frm = frm[y0:y1, x0:x1]
            elif crop_y and len(crop_y) == 2:
                frm = frm[int(crop_y[0]) : int(crop_y[1]), :]
            raw.append(frm)
            if cur_t >= se or len(raw) >= 240:
                break
        cap.release()
        if not raw:
            fail(f"Decoded 0 frames from {vp} [{ss:.2f}..{se:.2f}s].")

        pad_n = 14
        base_n = max(2, int(round(dur * out_fps)))
        if sh.get("mode", "montage") != "montage":
            pos = np.linspace(0.0, len(raw) - 1, base_n + pad_n)
            loaded.append([raw[min(len(raw) - 1, int(round(p)))] for p in pos])
            continue

        shot_thresh = float(sh.get("dedupeThresh", dedupe_thresh))
        unique_raw, raw_to_unique = dedupe_frames(raw, thresh=shot_thresh)
        frames_raw_total += len(raw)
        frames_unique_total += len(unique_raw)
        vel_base = scale_velocity_for_fps(
            twixtor_velocity_curve(base_n, float(sh.get("min_vel", 0.42)), float(sh.get("max_vel", 1.00))),
            src_fps,
            float(out_fps),
        )
        vel = np.concatenate([vel_base, np.full(pad_n, float(vel_base[-1]), dtype=np.float64)])
        raw_pos = np.clip(np.concatenate([[0.0], np.cumsum(vel[:-1])]), 0.0, len(raw) - 1.001)
        pos = np.interp(raw_pos, np.arange(len(raw), dtype=np.float64), np.asarray(raw_to_unique, dtype=np.float64))
        pos = np.clip(pos, 0.0, len(unique_raw) - 1.001)
        need_pairs = sorted({int(math.floor(p)) for p in pos if 0.22 <= (p - math.floor(p)) <= 0.78})
        grays: dict[int, Any] = {}
        flows: dict[int, tuple[Any, Any]] = {}
        for k in need_pairs:
            if k + 1 >= len(unique_raw):
                continue
            grays.setdefault(k, cv2.cvtColor(unique_raw[k], cv2.COLOR_BGR2GRAY))
            grays.setdefault(k + 1, cv2.cvtColor(unique_raw[k + 1], cv2.COLOR_BGR2GRAY))
            flows[k] = (dis.calc(grays[k], grays[k + 1], None), dis.calc(grays[k + 1], grays[k], None))
        out_f = [
            interp_flow(unique_raw[int(math.floor(p))], unique_raw[int(math.floor(p)) + 1], flows[int(math.floor(p))][0], flows[int(math.floor(p))][1], float(p - math.floor(p)))
            if (int(math.floor(p)) in flows and int(math.floor(p)) + 1 < len(unique_raw))
            else unique_raw[min(len(unique_raw) - 1, int(round(p)))]
            for p in pos
        ]
        loaded.append(out_f)

    def frame_shot(idx: int, t: float) -> Any:
        sh = shots[idx]
        frs = loaded[idx]
        dur = max(1e-4, float(sh["e"]) - float(sh["s"]))
        lt = clamp((t - float(sh["s"])) / dur)
        base_n = max(2, int(round(dur * out_fps)))
        fi = min(len(frs) - 1, int(round(lt * (base_n - 1))))
        src = frs[fi]
        if sh.get("mode", "montage") != "montage":
            sh_h, sh_w = src.shape[:2]
            th = int(round(sh_h * (out_w / sh_w)))
            band = cv2.resize(src, (out_w, th), interpolation=cv2.INTER_LANCZOS4)
            band = apply_crisp_cc(band, lut, soft_cc=True)
            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            y0 = max(0, (out_h - th) // 2)
            copy_h = min(th, out_h - y0)
            canvas[y0 : y0 + copy_h, :] = band[:copy_h, :]
            return canvas

        spline_val = eval_camera_path(sh.get("cameraPath") or [], lt)
        if spline_val is not None:
            cx_n, cy_n, z_sp, rot_sp = spline_val
            zoom = z_sp
            ang_base = rot_sp
        else:
            cx_n = float(sh.get("cx", 0.5))
            cy_n = float(sh.get("cy", 0.5))
            z0, z1 = float(sh.get("z0", 1.05)), float(sh.get("z1", 1.00))
            zoom = z0 + (z1 - z0) * ease_out_expo(min(1.0, lt * 1.30))
            ang_base = 0.0

        bp = float(math.exp(-float(np.min(np.abs(kicks - t))) * 16.0)) if kicks.size else 0.0
        shk = float(sh.get("shake", 0.44))
        pan_x = shk * 14.0 * math.sin(t * 72.0 + idx * 1.7) * bp
        pan_y = shk * 14.0 * math.cos(t * 58.0 + idx * 2.3) * bp
        ang = ang_base + shk * 1.2 * math.sin(t * 46.0 + idx) * bp
        sw_h, sw_w = src.shape[:2]
        sc = max(out_w / sw_w, out_h / sw_h) * 1.02 * (zoom + 0.022 * bp)
        scx = cx_n * sw_w
        scy = cy_n * sw_h
        half_vw, half_vh = (out_w * 0.5) / sc, (out_h * 0.5) / sc
        if sw_w > 2 * half_vw:
            scx = clamp(scx, half_vw, sw_w - half_vw)
        if sw_h > 2 * half_vh:
            scy = clamp(scy, half_vh, sw_h - half_vh)
        m = cv2.getRotationMatrix2D((scx, scy), ang, sc)
        m[0, 2] += (out_w * 0.5 - scx) + pan_x
        m[1, 2] += (out_h * 0.5 - scy) + pan_y
        warped = cv2.warpAffine(src, m, (out_w, out_h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
        out_frm = apply_crisp_cc(warped, lut, soft_cc=False, halation_amount=halation_amount, halation_thresh=halation_thresh)
        if sh.get("flash") and (t - float(sh["s"])) < 0.08:
            fa = (1.0 - (t - float(sh["s"])) / 0.08) * 0.28
            out_frm = cv2.addWeighted(out_frm, 1.0 - fa, np.full_like(out_frm, 255), fa, 0)
        return out_frm

    captions = [
        {
            "s": float(c["s"]),
            "e": float(c["e"]),
            "rgba": _render_caption_rgba(
                out_w,
                str(c.get("lead") or ""),
                str(c.get("mid") or ""),
                str(c.get("script") or ""),
                tuple(int(v) for v in (c.get("rgb") or [244, 184, 72])[:3]),  # type: ignore[arg-type]
                font_path=str(c.get("fontPath") or ""),
            ),
            "y": int(round(float(c.get("yRatio", 0.635)) * out_h)),
        }
        for c in (plan.get("captions") or [])
    ]

    finale_cfg = plan.get("finale") or {}
    finale_start = float(finale_cfg["startSec"]) if finale_cfg.get("startSec") is not None else total_dur + 1.0
    fade_out_sec = float(finale_cfg.get("fadeOutSec", 1.10))
    mosaic = build_odd_mosaic([frame_shot(i, (float(s["s"]) + float(s["e"])) * 0.5) for i, s in enumerate(shots)], out_w, out_h) if finale_start < total_dur else None

    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    nx = (xx - out_w * 0.5) / (out_w * 0.5)
    ny = (yy - out_h * 0.5) / (out_h * 0.5)
    r2 = nx * nx + ny * ny

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff_cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{out_w}x{out_h}", "-r", str(out_fps),
        "-i", "-",
    ]
    if audio_path is not None:
        ff_cmd += ["-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-shortest"]
    ff_cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-movflags", "+faststart",
        str(out_path),
    ]

    total_frames = max(1, int(round(total_dur * out_fps)))
    with tempfile.TemporaryFile() as err_f:
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
        assert proc.stdin is not None
        for i in range(total_frames):
            t = i / out_fps
            if mosaic is not None and t >= finale_start:
                ft = t - finale_start
                tp = clamp(ft / max(0.2, float(finale_cfg.get("tunnelSec", 1.3))))
                scale = (1.0 - 0.34 * math.sin(tp * math.pi * 0.85) * r2) / max(0.5, 1.0 + 1.55 * ease_in_cubic(tp))
                mx = np.clip(nx * scale * out_w * 0.5 + out_w * 0.5, 0, out_w - 1).astype(np.float32)
                my = np.clip(ny * scale * out_h * 0.5 + out_h * 0.5, 0, out_h - 1).astype(np.float32)
                frm = cv2.remap(mosaic, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                frm = radial_zoom_blur(frm, clamp((ft - 0.08) / 0.72) * 0.90)
            else:
                idx = len(shots) - 1
                for si, sh in enumerate(shots):
                    if float(sh["s"]) <= t < float(sh["e"]):
                        idx = si
                        break
                frm = frame_shot(idx, t)
                td = trans_duration(str(shots[idx].get("trans", "none")))
                if idx > 0 and td > 0.0 and (t - float(shots[idx]["s"])) < td * 0.5:
                    frm = apply_transition(frame_shot(idx - 1, t), frm, str(shots[idx]["trans"]), 0.5 + (t - float(shots[idx]["s"])) / td, seed=idx * 31)
                if idx < len(shots) - 1:
                    nt = str(shots[idx + 1].get("trans", "none"))
                    nd = trans_duration(nt)
                    if nd > 0.0 and (float(shots[idx + 1]["s"]) - t) < nd * 0.5:
                        frm = apply_transition(frm, frame_shot(idx + 1, t), nt, 0.5 - (float(shots[idx + 1]["s"]) - t) / nd, seed=(idx + 1) * 31)
                for cap_item in captions:
                    if cap_item["s"] <= t < cap_item["e"]:
                        fade = min(clamp((t - cap_item["s"]) / 0.14), clamp((cap_item["e"] - t) / 0.18))
                        _blend_rgba_center(frm, cap_item["rgba"], cap_item["y"], fade)

            if fade_out_sec > 0.0 and t >= total_dur - fade_out_sec:
                fo = ease_in_out_cubic((t - (total_dur - fade_out_sec)) / fade_out_sec)
                frm = cv2.convertScaleAbs(frm, alpha=1.0 - fo, beta=0)
            proc.stdin.write(frm.tobytes())

        proc.stdin.close()
        rc = proc.wait()
        err_f.seek(0)
        err_bytes = err_f.read()
    if rc != 0:
        fail(f"FFmpeg exited {rc}: {err_bytes.decode('utf-8', errors='replace')[:400]}")

    if upload_out is not None:
        upload_out.parent.mkdir(parents=True, exist_ok=True)
        up_cmd = [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(out_path),
            "-c:v", "libx264", "-preset", "slow", "-crf", "14",
            "-profile:v", "high", "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", "-c:a", "copy",
            str(upload_out),
        ]
        with tempfile.TemporaryFile() as up_err:
            uproc = subprocess.Popen(up_cmd, stdout=subprocess.DEVNULL, stderr=up_err)
            urc = uproc.wait()
            up_err.seek(0)
            if urc != 0:
                fail(f"Upload encode failed ({urc}): {up_err.read().decode('utf-8', errors='replace')[:300]}")

    if sheet_out is not None:
        _write_qa_sheet(out_path, sheet_out, total_dur)

    return {
        "ok": True,
        "outputPath": str(out_path),
        "uploadPath": str(upload_out) if upload_out else None,
        "sheetPath": str(sheet_out) if sheet_out else None,
        "width": out_w,
        "height": out_h,
        "fps": out_fps,
        "durationSec": round(total_dur, 3),
        "shotCount": len(shots),
        "framesEncoded": total_frames,
        "framesRaw": frames_raw_total,
        "framesUnique": frames_unique_total,
        "framesRemoved": max(0, frames_raw_total - frames_unique_total),
        "seamCheck": validate_vector_ledger(shots),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="VCT optical-flow velocity montage and vertical framing CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("backends", help="Check available local AI interpolation, upscaling, matting, and face backends")

    p_an = sub.add_parser("analyze-clip", help="Audit source FPS, letterbox rows, duplicate-frame ratio, and sharpness")
    p_an.add_argument("--input", required=True, help="Path to source video file")
    p_an.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    p_an.add_argument("--frames", type=int, default=30, help="Frames to sample (default: 30)")

    p_cs = sub.add_parser("check-seams", help="Validate directional flow and Z-sign discipline across a montage plan")
    p_cs.add_argument("--plan", required=True, help="Path to montage JSON plan")
    p_cs.add_argument("--strict", action="store_true", help="Exit non-zero if any seam warnings are detected")

    p_ren = sub.add_parser("render", help="Render a montage timeline from a JSON plan")
    p_ren.add_argument("--plan", required=True, help="Path to montage JSON plan")
    p_ren.add_argument("--out", required=True, help="Output MP4 path")
    p_ren.add_argument("--upload-out", default="", help="Optional CRF 14 slow +faststart upload MP4 path")
    p_ren.add_argument("--sheet", default="", help="Optional visual QA contact sheet PNG path")
    p_ren.add_argument("--ffmpeg-path", default="ffmpeg")

    args = parser.parse_args()
    if args.command == "backends":
        print(json.dumps(detect_ai_backends(), indent=2))
        return

    if args.command == "check-seams":
        plan_path = Path(args.plan).resolve()
        if not plan_path.is_file():
            fail(f"Plan JSON not found: {plan_path}")
        plan = _load_plan(plan_path)
        report = validate_vector_ledger(plan.get("shots") or [])
        print(json.dumps(report, indent=2))
        if args.strict and not report["ok"]:
            sys.exit(1)
        return

    if args.command == "analyze-clip":
        input_path = Path(args.input).resolve()
        if not input_path.is_file():
            fail(f"Input video file not found: {input_path}")
        if args.start < 0:
            fail("--start must be non-negative.")
        if args.frames < 2 or args.frames > 300:
            fail("--frames must be in [2, 300].")
        try:
            import cv2  # noqa: F401  # type: ignore
            import numpy as np  # noqa: F401  # type: ignore
        except ImportError as exc:
            fail(f"Missing montage dependency ({exc.name}). Install with: pip install opencv-python-headless numpy")
        print(json.dumps(analyze_clip(input_path, start_sec=args.start, sample_frames=args.frames), indent=2))
        return

    if args.command == "render":
        plan_path = Path(args.plan).resolve()
        if not plan_path.is_file():
            fail(f"Plan JSON not found: {plan_path}")
        try:
            import cv2  # noqa: F401  # type: ignore
            import numpy as np  # noqa: F401  # type: ignore
            from PIL import Image  # noqa: F401  # type: ignore
        except ImportError as exc:
            fail(f"Missing montage dependency ({exc.name}). Install with: pip install opencv-python-headless pillow numpy")
        up_p = Path(args.upload_out).resolve() if args.upload_out else None
        sh_p = Path(args.sheet).resolve() if args.sheet else None
        print(json.dumps(render_from_plan(plan_path, Path(args.out).resolve(), args.ffmpeg_path, upload_out=up_p, sheet_out=sh_p), indent=2))


if __name__ == "__main__":
    main()
