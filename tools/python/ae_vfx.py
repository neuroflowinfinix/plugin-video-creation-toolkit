#!/usr/bin/env python3
"""After Effects–grade velocity curve, RSMB motion blur, Twitch shake, Ghost echo,
Ripple wave, Deep Glow, split-tone clarity grade, and mixed-font kinetic title engine."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


VELOCITY_CURVES: dict[str, str] = {
    "steep_s": "Fast whip-in -> silky slow-mo held core -> steep whip-out (8x-15x burst-to-hold ratio)",
    "snap_tail": "Explosive entry hit -> deep slow-mo crawl -> crisp snap-out tail",
    "smooth_u": "Balanced symmetric U-curve slow motion",
}

GRADE_PRESETS: dict[str, dict[str, Any]] = {
    "warm_noir": {
        "description": "Cool crushed shadows, rich warm-gold highlights, high local clarity, subtle Deep Glow",
        "gamma": 0.94,
        "contrast": 1.12,
        "sat": 1.06,
        "shadow_tint_bgr": [5.0, 1.0, -3.5],
        "highlight_tint_bgr": [-8.0, 2.0, 14.0],
        "clarity_fine": 0.85,
        "clarity_mid": 0.25,
        "glow": 0.16,
    },
    "crisp_dark": {
        "description": "Punchy dark steel contrast, cool neutral highlights, aggressive crisp clarity",
        "gamma": 0.90,
        "contrast": 1.18,
        "sat": 0.96,
        "shadow_tint_bgr": [6.0, 2.0, -4.0],
        "highlight_tint_bgr": [2.0, 1.0, 3.0],
        "clarity_fine": 0.95,
        "clarity_mid": 0.30,
        "glow": 0.12,
    },
    "neutral_hd": {
        "description": "Balanced clean sharpening and gentle micro-contrast without stylized tint",
        "gamma": 0.98,
        "contrast": 1.05,
        "sat": 1.03,
        "shadow_tint_bgr": [0.0, 0.0, 0.0],
        "highlight_tint_bgr": [0.0, 0.0, 0.0],
        "clarity_fine": 0.55,
        "clarity_mid": 0.16,
        "glow": 0.08,
    },
}


def fail(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(code)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def anticipation_snap_times(kick_times_sec: list[float], anticipation_ms: float = 65.0) -> list[float]:
    """Shift cut targets 3-5 frames before sub-bass kicks so transitions land perceptually ON the hit."""
    lead = max(0.0, float(anticipation_ms) / 1000.0)
    return [round(max(0.0, float(t) - lead), 4) for t in kick_times_sec]


def ae_graph_velocity(n_out: int, curve: str = "steep_s", min_vel: float = 0.22, max_vel: float = 1.00) -> list[float]:
    """Generate AE Speed-Graph time-remap velocity multipliers strictly clamped <= max_vel."""
    if n_out <= 0:
        return []
    if n_out == 1:
        return [round(float(max_vel), 5)]
    vals: list[float] = []
    for i in range(n_out):
        p = i / float(n_out - 1)
        if curve == "snap_tail":
            if p < 0.18:
                u = (1.0 - p / 0.18) ** 2.6
            elif p > 0.84:
                u = ((p - 0.84) / 0.16) ** 2.2 * 0.85
            else:
                u = 0.0
        elif curve == "smooth_u":
            u = abs(p * 2.0 - 1.0) ** 2.0
        else:
            # steep_s: sharp whip-in, deep silky held slow-mo core, sharp whip-out
            if p < 0.5:
                u = max(0.0, 1.0 - p / 0.26) ** 2.8
            else:
                u = max(0.0, (p - 0.74) / 0.26) ** 2.8
        v = min_vel + (max_vel - min_vel) * _clamp(u)
        vals.append(round(float(min(max_vel, v)), 5))
    return vals


def rsmb_blur(frame_bgr: Any, flow_xy: Any, shutter: float = 0.65, samples: int = 5) -> Any:
    """Apply true per-pixel optical-flow shutter motion blur (RSMB-equivalent) along (vx, vy) vectors."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    if shutter <= 0.0 or samples < 3:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    fh, fw = flow_xy.shape[:2]
    if (fh, fw) != (h, w):
        flow_xy = cv2.resize(flow_xy, (w, h), interpolation=cv2.INTER_LINEAR)
        flow_xy[:, :, 0] *= w / float(fw)
        flow_xy[:, :, 1] *= h / float(fh)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fx = flow_xy[:, :, 0] * float(shutter)
    fy = flow_xy[:, :, 1] * float(shutter)
    acc = np.zeros_like(frame_bgr, dtype=np.float32)
    offsets = np.linspace(-0.5, 0.5, int(samples), dtype=np.float32)
    for alpha in offsets:
        mx = xx + fx * alpha
        my = yy + fy * alpha
        acc += cv2.remap(frame_bgr, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    return np.clip(acc / float(len(offsets)), 0.0, 255.0).astype(np.uint8)


def twitch_shake(
    frame_bgr: Any,
    intensity: float,
    t_sec: float,
    *,
    seed: int = 0,
    amp_px: float = 22.0,
    rot_deg: float = 2.2,
    rgb_split_px: int = 7,
    exposure_boost: float = 0.22,
) -> Any:
    """Apply decaying stochastic AE Twitch-style X/Y/rotation shake with mirror edges, RGB split, and luma pulse."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    k = _clamp(intensity)
    if k <= 0.01:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    s = float(seed) * 1.37
    dx = (math.sin(t_sec * 83.0 + s) * 0.65 + math.sin(t_sec * 137.0 + s * 2.1) * 0.35) * amp_px * k
    dy = (math.cos(t_sec * 71.0 + s * 1.4) * 0.65 + math.sin(t_sec * 119.0 + s * 0.8) * 0.35) * amp_px * k
    ang = math.sin(t_sec * 59.0 + s * 1.9) * rot_deg * k
    scale = 1.0 + 0.045 * k
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, scale)
    mat[0, 2] += dx
    mat[1, 2] += dy
    out = cv2.warpAffine(frame_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    sh = int(round(rgb_split_px * k))
    if sh > 0 and sh < w:
        split = out.copy()
        split[:, sh:, 2] = out[:, :-sh, 2]
        split[:, :-sh, 0] = out[:, sh:, 0]
        out = split
    if exposure_boost > 0.0:
        alpha = 1.0 + exposure_boost * k
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=0)
    return out


def ghost_echo(frame_bgr: Any, intensity: float, scale: float = 1.10, opacity: float = 0.38) -> Any:
    """Layer a translucent scaled-up echo frame over the original for beat-reactive ghost hits."""
    import cv2  # type: ignore

    k = _clamp(intensity)
    if k <= 0.01:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    sc = 1.0 + (scale - 1.0) * k
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, sc)
    echo = cv2.warpAffine(frame_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    a = _clamp(opacity * k, 0.0, 0.65)
    return cv2.addWeighted(frame_bgr, 1.0 - a * 0.45, echo, a, 0)


def ripple_wave(frame_bgr: Any, intensity: float, phase: float = 0.0, amp_px: float = 12.0, freq: float = 24.0) -> Any:
    """Apply radial shockwave ripple distortion matching AE Wave Warp / Ripple beat hits."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    k = _clamp(intensity)
    if k <= 0.01:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5
    nx = (xx - cx) / max(1.0, min(w, h) * 0.5)
    ny = (yy - cy) / max(1.0, min(w, h) * 0.5)
    rad = np.sqrt(nx * nx + ny * ny) + 1e-4
    disp = np.sin(rad * float(freq) - float(phase)) * np.exp(-rad * 1.45) * float(amp_px) * k
    mx = xx + (nx / rad) * disp
    my = yy + (ny / rad) * disp
    return cv2.remap(frame_bgr, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def deep_glow(frame_bgr: Any, thresh: int = 185, intensity: float = 0.28, radii: tuple[float, float, float] = (4.0, 12.0, 28.0)) -> Any:
    """Apply multi-radius exponential-falloff bloom simulating AE Deep Glow."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    if intensity <= 0.005:
        return frame_bgr
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mask = np.clip((gray.astype(np.float32) - float(thresh)) / max(1.0, 255.0 - float(thresh)), 0.0, 1.0)
    hi = frame_bgr.astype(np.float32) * mask[:, :, None]
    bloom = np.zeros_like(hi)
    weights = (0.50, 0.32, 0.18)
    for r, wt in zip(radii, weights):
        bloom += cv2.GaussianBlur(hi, (0, 0), float(r)) * float(wt)
    # Screen-like additive blend without crushing shadows.
    base = frame_bgr.astype(np.float32)
    return np.clip(base + bloom * float(intensity), 0.0, 255.0).astype(np.uint8)


def impact_flash(frame_bgr: Any, progress: float, color_bgr: tuple[int, int, int] = (255, 255, 255), peak_alpha: float = 0.55) -> Any:
    """Apply exponential-decay strobe flash (progress 0 -> peak, 1 -> settled)."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    p = _clamp(progress)
    alpha = float(peak_alpha) * math.exp(-p * 4.8) * (1.0 - p)
    if alpha <= 0.005:
        return frame_bgr
    overlay = np.full_like(frame_bgr, color_bgr, dtype=np.uint8)
    return cv2.addWeighted(frame_bgr, 1.0 - alpha, overlay, alpha, 0)


def dip_to_black(frame_bgr: Any, progress: float) -> Any:
    """Apply brief V-shaped dip-to-black beat accent (peak black at progress=0.5)."""
    import cv2  # type: ignore

    p = _clamp(progress)
    dark = math.sin(p * math.pi)
    return cv2.convertScaleAbs(frame_bgr, alpha=max(0.0, 1.0 - dark), beta=0)


def clarity_split_grade(frame_bgr: Any, preset: str = "warm_noir") -> Any:
    """Apply measured split-tone color grade, dual-band micro-clarity sharpening, and subtle Deep Glow."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cfg = GRADE_PRESETS.get(preset)
    if cfg is None:
        fail(f"Unknown grade preset '{preset}'. Available: {', '.join(sorted(GRADE_PRESETS))}")

    f = frame_bgr.astype(np.float32) / 255.0
    gamma = float(cfg["gamma"])
    contrast = float(cfg["contrast"])
    f = np.power(np.clip(f, 0.0, 1.0), gamma)
    f = np.clip((f - 0.5) * contrast + 0.5, 0.0, 1.0)
    gray = 0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]
    sw = np.exp(-np.square(gray / 0.36))[:, :, None]
    hw = np.exp(-np.square((gray - 0.72) / 0.34))[:, :, None]
    s_tint = np.asarray(cfg["shadow_tint_bgr"], dtype=np.float32) / 255.0
    h_tint = np.asarray(cfg["highlight_tint_bgr"], dtype=np.float32) / 255.0
    f = np.clip(f + sw * s_tint + hw * h_tint, 0.0, 1.0)

    out = np.round(f * 255.0).astype(np.uint8)
    sat = float(cfg["sat"])
    if abs(sat - 1.0) > 1e-3:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0.0, 255.0)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    fine = cv2.GaussianBlur(out, (0, 0), 0.75)
    mid = cv2.GaussianBlur(out, (0, 0), 2.10)
    cf = float(cfg["clarity_fine"])
    cm = float(cfg["clarity_mid"])
    sharp = cv2.addWeighted(out, 1.0 + cf + cm, fine, -cf, 0)
    sharp = cv2.addWeighted(sharp, 1.0, mid, -cm, 0)
    glow = float(cfg["glow"])
    return deep_glow(sharp, thresh=192, intensity=glow) if glow > 0.0 else sharp


def _load_font(candidates: list[str], size: int) -> Any:
    from PIL import ImageFont  # type: ignore

    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_stacked_kinetic_title(
    out_path: Path,
    *,
    eyebrow: str = "",
    hero: str = "",
    script: str = "",
    width: int = 1080,
    height: int = 1920,
    hero_rgb: tuple[int, int, int] = (244, 184, 72),
    glow_radius: int = 16,
) -> Path:
    """Render a transparent RGBA multi-layer mixed-font kinetic title with dual-pass glow."""
    from PIL import Image, ImageDraw, ImageFilter  # type: ignore

    sans_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf",
        "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    script_paths = [
        "/usr/share/fonts/truetype/freefont/FreeSerifBoldItalic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
    ]
    f_eye = _load_font(sans_paths, max(18, int(round(width * 0.032))))
    f_hero = _load_font(sans_paths, max(42, int(round(width * 0.095))))
    f_scr = _load_font(script_paths, max(28, int(round(width * 0.056))))

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    glow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d_txt = ImageDraw.Draw(canvas)
    d_glow = ImageDraw.Draw(glow_layer)
    cy = height // 2

    def draw_tracked(draw: Any, text: str, y: int, font: Any, tracking: int, fill: Any) -> None:
        if not text:
            return
        total_w = sum(draw.textlength(ch, font=font) for ch in text) + tracking * max(0, len(text) - 1)
        x = (width - total_w) * 0.5
        for ch in text:
            draw.text((x, y), ch, font=font, fill=fill)
            x += draw.textlength(ch, font=font) + tracking

    if eyebrow:
        ey_y = cy - int(round(height * 0.068))
        draw_tracked(d_txt, eyebrow.upper(), ey_y, f_eye, max(2, width // 140), (242, 244, 248, 235))
    if hero:
        hr_y = cy - int(round(height * 0.028))
        draw_tracked(d_glow, hero.upper(), hr_y, f_hero, max(1, width // 280), (*hero_rgb, 210))
        draw_tracked(d_txt, hero.upper(), hr_y, f_hero, max(1, width // 280), (*hero_rgb, 255))
    if script:
        sc_y = cy + int(round(height * 0.040))
        bb = d_txt.textbbox((0, 0), script, font=f_scr)
        sx = (width - (bb[2] - bb[0])) * 0.5
        d_glow.text((sx, sc_y), script, font=f_scr, fill=(*hero_rgb, 185))
        d_txt.text((sx, sc_y), script, font=f_scr, fill=(255, 250, 238, 255))

    blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=glow_radius))
    out = Image.alpha_composite(blurred, canvas)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(out_path))
    return out_path


def _parse_times(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def apply_clip_vfx(
    input_path: Path,
    out_path: Path,
    *,
    grade: str = "warm_noir",
    rsmb_shutter: float = 0.0,
    twitch_at: list[float] | None = None,
    ghost_at: list[float] | None = None,
    ripple_at: list[float] | None = None,
    flash_at: list[float] | None = None,
    glow_override: float | None = None,
    crf: int = 14,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    import cv2  # type: ignore

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        fail(f"Failed to open input clip: {input_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) if rsmb_shutter > 0.0 else None
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ff_cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
        "-i", str(input_path),
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-c:a", "copy", "-movflags", "+faststart", str(out_path),
    ]
    prev_gray = None
    count = 0
    with tempfile.TemporaryFile() as err_f:
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
        assert proc.stdin is not None
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            t = count / max(fps, 1e-6)
            out = frm
            if dis is not None:
                gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    flow = dis.calc(prev_gray, gray, None)
                    out = rsmb_blur(out, flow, shutter=rsmb_shutter, samples=5)
                prev_gray = gray
            if grade != "none":
                out = clarity_split_grade(out, preset=grade)
            if glow_override is not None and glow_override > 0.0:
                out = deep_glow(out, thresh=185, intensity=glow_override)
            for idx, ht in enumerate(twitch_at or []):
                dt = t - ht
                if 0.0 <= dt < 0.24:
                    out = twitch_shake(out, 1.0 - dt / 0.24, t, seed=idx + 1)
            for ht in ghost_at or []:
                dt = t - ht
                if 0.0 <= dt < 0.22:
                    out = ghost_echo(out, 1.0 - dt / 0.22)
            for ht in ripple_at or []:
                dt = t - ht
                if 0.0 <= dt < 0.30:
                    out = ripple_wave(out, 1.0 - dt / 0.30, phase=dt * 28.0)
            for ht in flash_at or []:
                dt = t - ht
                if 0.0 <= dt < 0.14:
                    out = impact_flash(out, dt / 0.14)
            proc.stdin.write(out.tobytes())
            count += 1
        cap.release()
        proc.stdin.close()
        rc = proc.wait()
        err_f.seek(0)
        if rc != 0:
            fail(f"FFmpeg encode failed ({rc}): {err_f.read().decode('utf-8', errors='replace')[:360]}")

    return {"ok": True, "inputPath": str(input_path), "outputPath": str(out_path), "frames": count, "fps": round(fps, 3), "grade": grade, "rsmbShutter": rsmb_shutter}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="VCT After Effects–grade velocity VFX and kinetic title CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("presets", help="List available velocity curves and split-tone clarity grade presets")

    p_sn = sub.add_parser("snap-cuts", help="Shift beat/kick timestamps forward by 3-5 frames for perceptual sync")
    p_sn.add_argument("--kicks", default="", help="Comma-separated kick timestamps in seconds")
    p_sn.add_argument("--beat-json", default="", help="Optional beat_sync.py JSON supplying kickTimesSec")
    p_sn.add_argument("--anticipation-ms", type=float, default=65.0)

    p_ti = sub.add_parser("title", help="Render stacked mixed-font kinetic RGBA title overlay")
    p_ti.add_argument("--eyebrow", default="")
    p_ti.add_argument("--hero", default="")
    p_ti.add_argument("--script", default="")
    p_ti.add_argument("--width", type=int, default=1080)
    p_ti.add_argument("--height", type=int, default=1920)
    p_ti.add_argument("--out", required=True)

    p_ap = sub.add_parser("apply-clip", help="Apply RSMB blur, clarity split grade, Twitch shake, Ghost echo, Ripple, and flashes")
    p_ap.add_argument("--input", required=True)
    p_ap.add_argument("--out", required=True)
    p_ap.add_argument("--grade", default="warm_noir", choices=("none", *sorted(GRADE_PRESETS.keys())))
    p_ap.add_argument("--rsmb", type=float, default=0.0, help="Optical-flow shutter blur (e.g. 0.65)")
    p_ap.add_argument("--twitch-at", default="")
    p_ap.add_argument("--ghost-at", default="")
    p_ap.add_argument("--ripple-at", default="")
    p_ap.add_argument("--flash-at", default="")
    p_ap.add_argument("--deep-glow", type=float, default=0.0)
    p_ap.add_argument("--crf", type=int, default=14)
    p_ap.add_argument("--ffmpeg-path", default="ffmpeg")

    args = parser.parse_args()
    if args.command == "presets":
        print(json.dumps({"ok": True, "velocityCurves": VELOCITY_CURVES, "gradePresets": {k: v["description"] for k, v in GRADE_PRESETS.items()}}, indent=2))
        return

    if args.command == "snap-cuts":
        if args.kicks.strip():
            kicks = _parse_times(args.kicks)
        elif args.beat_json:
            bd = json.loads(Path(args.beat_json).resolve().read_text(encoding="utf-8"))
            kicks = [float(x) for x in (bd.get("kickTimesSec") or [])]
        else:
            fail("Provide --kicks or --beat-json.")
        snapped = anticipation_snap_times(kicks, args.anticipation_ms)
        print(json.dumps({"ok": True, "anticipationMs": args.anticipation_ms, "kicksSec": kicks, "snappedCutsSec": snapped}, indent=2))
        return

    if args.command == "title":
        out_p = render_stacked_kinetic_title(
            Path(args.out).resolve(),
            eyebrow=args.eyebrow,
            hero=args.hero,
            script=args.script,
            width=args.width,
            height=args.height,
        )
        print(json.dumps({"ok": True, "outputPath": str(out_p), "width": args.width, "height": args.height}))
        return

    ip = Path(args.input).resolve()
    if not ip.is_file():
        fail(f"Input video not found: {ip}")
    res = apply_clip_vfx(
        ip,
        Path(args.out).resolve(),
        grade=args.grade,
        rsmb_shutter=float(args.rsmb),
        twitch_at=_parse_times(args.twitch_at),
        ghost_at=_parse_times(args.ghost_at),
        ripple_at=_parse_times(args.ripple_at),
        flash_at=_parse_times(args.flash_at),
        glow_override=float(args.deep_glow) if float(args.deep_glow) > 0.0 else None,
        crf=int(args.crf),
        ffmpeg_bin=args.ffmpeg_path,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
