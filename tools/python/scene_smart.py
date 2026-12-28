#!/usr/bin/env python3
"""Smart scene segmentation, YuNet face/landmark framing, static watermark detection, SSIM/PSNR diff, and one-shot montage planner."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request
from typing import Any

YUNET_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
VARIETY_TRANSITIONS = (
    "whip_left",
    "smooth_zoom_cross",
    "spin_zoom",
    "whip_up",
    "zoom_glitch",
    "whip_right",
)


def fail(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(code)


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def resolve_yunet_model(explicit_path: str = "") -> Path | None:
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser().resolve())
    env_p = os.environ.get("VCT_YUNET_MODEL", "").strip()
    if env_p:
        candidates.append(Path(env_p).expanduser().resolve())
    candidates.append(Path.cwd() / ".vct" / "models" / YUNET_FILENAME)
    candidates.append(Path.home() / ".cache" / "vct" / "models" / YUNET_FILENAME)
    for c in candidates:
        if c.is_file() and c.stat().st_size > 10_000:
            return c
    return None


def download_yunet_model(target_dir: Path | None = None) -> Path:
    dest_dir = (target_dir or (Path.home() / ".cache" / "vct" / "models")).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / YUNET_FILENAME
    urllib.request.urlretrieve(YUNET_URL, str(dest))
    if not dest.is_file() or dest.stat().st_size < 100_000:
        fail(f"Downloaded YuNet model looks incomplete at {dest}.")
    return dest


def pick_varied_transitions(count: int) -> list[str]:
    """Assign smooth transitions with no consecutive duplicates for rhythmic momentum."""
    out: list[str] = []
    for i in range(max(0, count)):
        if i == 0:
            out.append("none")
            continue
        t = VARIETY_TRANSITIONS[(i - 1) % len(VARIETY_TRANSITIONS)]
        if out and t == out[-1]:
            t = VARIETY_TRANSITIONS[i % len(VARIETY_TRANSITIONS)]
        out.append(t)
    return out


def compute_safe_crop_rect(
    frame_w: int,
    frame_h: int,
    faces: list[dict[str, Any]],
    *,
    pad_x: float = 0.28,
    pad_top: float = 0.48,
    pad_bottom: float = 0.85,
) -> tuple[int, int, int, int]:
    """Compute a pixel rectangle enclosing all detected faces with natural headroom and shoulder margin."""
    if not faces or frame_w <= 0 or frame_h <= 0:
        return (0, 0, max(1, frame_w), max(1, frame_h))
    x0 = min(float(f["x"]) for f in faces)
    y0 = min(float(f["y"]) for f in faces)
    x1 = max(float(f["x"]) + float(f["w"]) for f in faces)
    y1 = max(float(f["y"]) + float(f["h"]) for f in faces)
    bw = max(16.0, x1 - x0)
    bh = max(16.0, y1 - y0)
    rx0 = max(0, int(round(x0 - bw * pad_x)))
    rx1 = min(frame_w, int(round(x1 + bw * pad_x)))
    ry0 = max(0, int(round(y0 - bh * pad_top)))
    ry1 = min(frame_h, int(round(y1 + bh * pad_bottom)))
    return (rx0, ry0, max(rx0 + 16, rx1), max(ry0 + 16, ry1))


def face_frontal_score(face: dict[str, Any]) -> float:
    """Estimate frontalness (0..1) from YuNet 5-landmark eye/nose geometry (rejects profiles & back-of-head)."""
    score = float(face.get("confidence", 0.0))
    lms = face.get("landmarks") or []
    if len(lms) < 3:
        return round(clamp(score), 4)
    re_x, re_y = float(lms[0][0]), float(lms[0][1])
    le_x, le_y = float(lms[1][0]), float(lms[1][1])
    nose_x = float(lms[2][0])
    eye_span = max(1.0, abs(le_x - re_x))
    mid_x = (re_x + le_x) * 0.5
    yaw_asym = min(1.0, abs(nose_x - mid_x) / (eye_span * 0.65))
    eye_tilt = min(1.0, abs(le_y - re_y) / (eye_span * 0.70))
    geom = max(0.0, 1.0 - 0.55 * yaw_asym - 0.25 * eye_tilt)
    return round(clamp(score * (0.45 + 0.55 * geom)), 4)


def detect_active_rows(frames_bgr: list[Any], luma_thresh: float = 8.0) -> tuple[int, int]:
    import numpy as np  # type: ignore

    if not frames_bgr:
        return (0, 0)
    h = frames_bgr[0].shape[0]
    row_max = np.zeros(h, dtype=np.float32)
    for f in frames_bgr:
        g = f.mean(axis=2).mean(axis=1)
        row_max = np.maximum(row_max, g)
    active = np.where(row_max > luma_thresh)[0]
    if active.size == 0:
        return (0, h - 1)
    return (int(active[0]), int(active[-1]))


def detect_static_watermarks(frames_bgr: list[Any], active_rows: tuple[int, int] | None = None) -> dict[str, Any]:
    """Identify low-temporal-variance, high-edge-density corner/edge regions likely to be static logos or bugs."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    if len(frames_bgr) < 3:
        h, w = frames_bgr[0].shape[:2]
        return {"boxes": [], "safeCropRect": [0, 0, w, h]}

    h, w = frames_bgr[0].shape[:2]
    y_min, y_max = active_rows if active_rows else (0, h - 1)
    y_max = min(h - 1, max(y_min + 16, y_max))
    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames_bgr], axis=0)
    std_map = np.std(stack, axis=0)
    mean_img = np.mean(stack, axis=0).astype(np.uint8)
    edges = cv2.Canny(mean_img, 80, 180) > 0

    static_edge = (std_map < 6.0) & edges
    # Inspect the 4 corner bands and top/bottom edge bands (each 12% tall, 18% wide for corners)
    band_h = max(12, int(round((y_max - y_min + 1) * 0.12)))
    band_w = max(16, int(round(w * 0.18)))
    regions = [
        ("top_left", 0, y_min, band_w, y_min + band_h),
        ("top_right", w - band_w, y_min, w, y_min + band_h),
        ("bottom_left", 0, y_max - band_h, band_w, y_max + 1),
        ("bottom_right", w - band_w, y_max - band_h, w, y_max + 1),
    ]
    found: list[dict[str, Any]] = []
    safe_y0, safe_y1 = y_min, y_max + 1
    for name, x0, y0, x1, y1 in regions:
        patch = static_edge[y0:y1, x0:x1]
        density = float(np.mean(patch))
        if density >= 0.032:
            ys, xs = np.where(patch)
            bx0, bx1 = x0 + int(xs.min()), x0 + int(xs.max())
            by0, by1 = y0 + int(ys.min()), y0 + int(ys.max())
            found.append(
                {
                    "corner": name,
                    "box": [bx0, by0, bx1, by1],
                    "staticEdgeDensity": round(density, 4),
                }
            )
            if name.startswith("top_") and (by1 - y_min) <= band_h:
                safe_y0 = max(safe_y0, min(y_min + band_h, by1 + 4))
            elif name.startswith("bottom_") and (y_max - by0) <= band_h:
                safe_y1 = min(safe_y1, max(y_max - band_h, by0 - 4))
    return {"boxes": found, "safeCropRect": [0, int(safe_y0), w, int(max(safe_y0 + 32, safe_y1))]}


def _detect_faces_in_frame(frame_bgr: Any, detector: Any | None, conf_thresh: float = 0.60) -> list[dict[str, Any]]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    h, w = frame_bgr.shape[:2]
    if detector is not None:
        max_dim = 640
        scale = min(1.0, max_dim / max(w, h))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        small = cv2.resize(frame_bgr, (sw, sh)) if scale < 1.0 else frame_bgr
        detector.setInputSize((sw, sh))
        detector.setScoreThreshold(conf_thresh)
        _, raw = detector.detect(small)
        faces: list[dict[str, Any]] = []
        if raw is not None:
            inv = 1.0 / scale
            for row in raw:
                fx, fy, fw, fh = [float(v) * inv for v in row[:4]]
                conf = float(row[14]) if len(row) > 14 else 0.7
                lms = [[round(float(row[4 + k * 2]) * inv, 1), round(float(row[5 + k * 2]) * inv, 1)] for k in range(5)]
                item = {
                    "x": round(fx, 1),
                    "y": round(fy, 1),
                    "w": round(fw, 1),
                    "h": round(fh, 1),
                    "cx": round(clamp((fx + fw * 0.5) / w), 4),
                    "cy": round(clamp((fy + fh * 0.5) / h), 4),
                    "confidence": round(conf, 4),
                    "areaRatio": round((fw * fh) / max(1.0, w * h), 4),
                    "landmarks": lms,
                }
                item["frontalScore"] = face_frontal_score(item)
                faces.append(item)
        faces.sort(key=lambda f: f["frontalScore"] * (0.5 + 0.5 * min(1.0, f["areaRatio"] * 12.0)), reverse=True)
        return faces

    # Lightweight non-ML fallback using Sobel saliency centroid when YuNet model is absent
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    col_e = np.mean(grad, axis=0)
    row_e = np.mean(grad, axis=1)
    cx = float(np.sum(np.arange(w) * col_e) / max(1e-5, np.sum(col_e))) / max(1, w)
    cy = float(np.sum(np.arange(h) * row_e) / max(1e-5, np.sum(row_e))) / max(1, h)
    return [{"x": round(w * 0.35, 1), "y": round(h * 0.2, 1), "w": round(w * 0.3, 1), "h": round(h * 0.4, 1),
             "cx": round(clamp(cx), 4), "cy": round(clamp(cy), 4), "confidence": 0.0, "areaRatio": 0.12,
             "landmarks": [], "frontalScore": 0.0, "fallback": True}]


def detect_scenes(
    input_path: Path,
    *,
    threshold: float = 0.42,
    min_scene_sec: float = 0.45,
    sample_step: int = 2,
) -> dict[str, Any]:
    """Detect hard scene cuts via HSV + luminance histogram correlation delta."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        fail(f"Failed to open video: {input_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0.0

    prev_hist = None
    cut_times: list[float] = [0.0]
    min_gap = max(0.20, min_scene_sec)
    idx = 0
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        if idx % max(1, sample_step) == 0:
            small = cv2.resize(frm, (160, 90))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                diff = 1.0 - corr
                t = idx / fps
                if diff >= threshold and (t - cut_times[-1]) >= min_gap:
                    cut_times.append(t)
            prev_hist = hist
        idx += 1
    cap.release()
    end_dur = idx / fps if fps > 0 else duration
    if end_dur - cut_times[-1] >= 0.08:
        cut_times.append(end_dur)

    scenes: list[dict[str, Any]] = []
    for i in range(len(cut_times) - 1):
        s, e = cut_times[i], cut_times[i + 1]
        if e - s >= min_scene_sec:
            scenes.append(
                {
                    "index": len(scenes),
                    "startSec": round(s, 3),
                    "endSec": round(e, 3),
                    "durationSec": round(e - s, 3),
                }
            )
    return {
        "ok": True,
        "inputPath": str(input_path),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "durationSec": round(end_dur, 3),
        "sceneCount": len(scenes),
        "scenes": scenes,
    }


def _create_yunet(model_path: Path | None) -> Any | None:
    if model_path is None:
        return None
    import cv2  # type: ignore

    if not hasattr(cv2, "FaceDetectorYN"):
        return None
    return cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), 0.55, 0.30, 5000)


def analyze_faces_in_video(
    input_path: Path,
    *,
    start_sec: float = 0.0,
    end_sec: float = -1.0,
    samples: int = 5,
    yunet_model: Path | None = None,
) -> dict[str, Any]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    detector = _create_yunet(yunet_model)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        fail(f"Failed to open video: {input_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_dur = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps if fps > 0 else 0.0
    s_sec = max(0.0, start_sec)
    e_sec = total_dur if end_sec <= 0.0 else min(total_dur, end_sec)
    if e_sec <= s_sec:
        e_sec = min(total_dur, s_sec + 0.5)

    times = np.linspace(s_sec, max(s_sec, e_sec - 0.04), max(1, samples))
    frames_bgr: list[Any] = []
    per_sample: list[dict[str, Any]] = []
    all_faces: list[dict[str, Any]] = []
    camera_path: list[list[float]] = []

    for i, ts in enumerate(times):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(ts) * 1000.0)
        ok, frm = cap.read()
        if not ok:
            continue
        frames_bgr.append(frm)
        faces = _detect_faces_in_frame(frm, detector)
        all_faces.extend(faces)
        best = faces[0] if faces else None
        per_sample.append(
            {
                "t": round(float(ts), 3),
                "faceCount": sum(1 for f in faces if not f.get("fallback")),
                "bestFace": best,
            }
        )
        lt = round(i / max(1, len(times) - 1), 3)
        if best:
            camera_path.append([lt, best["cx"], min(0.55, max(0.32, best["cy"] + 0.04)), 1.04, 0.0])
    cap.release()

    if not frames_bgr:
        fail(f"No readable frames from {input_path} [{s_sec:.2f}..{e_sec:.2f}s].")

    active_y = detect_active_rows(frames_bgr)
    wm = detect_static_watermarks(frames_bgr, active_y)
    real_faces = [f for f in all_faces if not f.get("fallback")]
    gray_mid = cv2.cvtColor(frames_bgr[len(frames_bgr) // 2], cv2.COLOR_BGR2GRAY)
    crop_g = gray_mid[active_y[0] : active_y[1] + 1, :]
    sharpness = float(cv2.Laplacian(crop_g, cv2.CV_64F).var())
    mean_luma = float(np.mean(crop_g)) / 255.0
    std_luma = float(np.std(crop_g)) / 255.0
    exposure_ok = 0.14 <= mean_luma <= 0.84 and std_luma >= 0.08
    avg_frontal = float(np.mean([f["frontalScore"] for f in real_faces])) if real_faces else 0.0
    safe_rect = list(compute_safe_crop_rect(w, h, real_faces)) if real_faces else wm["safeCropRect"]

    # Composite hero shot quality score (0..100)
    sh_norm = min(1.0, sharpness / 120.0)
    luma_score = 1.0 if exposure_ok else 0.25
    quality = round(100.0 * (0.58 * avg_frontal + 0.24 * sh_norm + 0.18 * luma_score), 1)

    best_faces = [s["bestFace"] for s in per_sample if s.get("bestFace") and not s["bestFace"].get("fallback")]
    hero_faces = best_faces or [f for f in real_faces]
    fallback_cx = next((s["bestFace"]["cx"] for s in per_sample if s.get("bestFace")), 0.5)
    fallback_cy = next((s["bestFace"]["cy"] for s in per_sample if s.get("bestFace")), 0.45)

    return {
        "ok": True,
        "inputPath": str(input_path),
        "detector": "yunet" if detector is not None else "saliency-fallback",
        "width": w,
        "height": h,
        "startSec": round(s_sec, 3),
        "endSec": round(e_sec, 3),
        "activeRows": list(active_y),
        "watermarkCheck": wm,
        "faceSamplesWithFace": sum(1 for s in per_sample if s["faceCount"] > 0),
        "maxFacesInFrame": max((s["faceCount"] for s in per_sample), default=0),
        "avgFrontalScore": round(avg_frontal, 4),
        "sharpnessScore": round(sharpness, 2),
        "meanLuma": round(mean_luma, 3),
        "exposureOk": exposure_ok,
        "recommendedCx": round(float(np.median([f["cx"] for f in hero_faces])), 4) if hero_faces else round(float(fallback_cx), 4),
        "recommendedCy": round(float(np.median([f["cy"] for f in hero_faces])), 4) if hero_faces else round(float(fallback_cy), 4),
        "safeCropRect": safe_rect,
        "cameraPath": camera_path,
        "qualityScore": quality,
    }


def diff_reference(rendered_path: Path, ref_path: Path, ffmpeg_bin: str = "ffmpeg") -> dict[str, Any]:
    """Measure quantitative SSIM and PSNR against a reference video (no stderr pipe deadlock)."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-i",
        str(rendered_path),
        "-i",
        str(ref_path),
        "-lavfi",
        "[0:v][1:v]ssim;[0:v][1:v]psnr",
        "-f",
        "null",
        "-",
    ]
    with tempfile.TemporaryFile() as err_f:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_f)
        rc = proc.wait(timeout=180)
        err_f.seek(0)
        text = err_f.read().decode("utf-8", errors="replace")
    if rc != 0:
        fail(f"FFmpeg SSIM/PSNR exited {rc}: {text[:400]}")
    ssim_m = re.search(r"SSIM .*?All:([0-9.]+)", text)
    psnr_m = re.search(r"PSNR .*?average:([0-9.inf]+)", text)
    return {
        "ok": True,
        "renderedPath": str(rendered_path),
        "referencePath": str(ref_path),
        "ssimAll": float(ssim_m.group(1)) if ssim_m else None,
        "psnrAvgDb": None if (not psnr_m or psnr_m.group(1) == "inf") else float(psnr_m.group(1)),
    }


def auto_plan_montage(
    clip_paths: list[Path],
    audio_path: Path | None,
    out_plan: Path,
    out_sheet: Path | None,
    *,
    count: int = 12,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    yunet_model: Path | None = None,
) -> dict[str, Any]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    beat_data: dict[str, Any] = {}
    if audio_path is not None and audio_path.is_file():
        bs_script = Path(__file__).resolve().parent / "beat_sync.py"
        raw = subprocess.check_output([sys.executable, str(bs_script), "--input", str(audio_path), "--fps", str(fps)], text=True, timeout=120)
        beat_data = json.loads(raw)

    drop_t = float(beat_data.get("primaryDropSec") or 0.0)
    all_beats = [float(b) for b in (beat_data.get("beatsSec") or []) if float(b) >= drop_t - 0.05]
    if len(all_beats) >= count + 1:
        kicks = [round(b - all_beats[0], 3) for b in all_beats[: count + 1]]
    else:
        kicks = [round(i * 0.60, 3) for i in range(count + 1)]

    # Scan each clip for scenes and score hero shots
    candidates: list[dict[str, Any]] = []
    for cp in clip_paths:
        sc_res = detect_scenes(cp, min_scene_sec=0.80, sample_step=3)
        for sc in sc_res["scenes"]:
            if sc["durationSec"] < 0.85:
                continue
            mid_s = sc["startSec"] + 0.12
            mid_e = min(sc["endSec"] - 0.08, mid_s + 1.2)
            an = analyze_faces_in_video(cp, start_sec=mid_s, end_sec=mid_e, samples=3, yunet_model=yunet_model)
            candidates.append(
                {
                    "src": str(cp),
                    "ss": round(mid_s, 3),
                    "se_max": round(sc["endSec"] - 0.06, 3),
                    "cx": an["recommendedCx"],
                    "cy": an["recommendedCy"],
                    "crop_y": an["watermarkCheck"]["safeCropRect"][1::2],
                    "qualityScore": an["qualityScore"],
                    "faceSamples": an["faceSamplesWithFace"],
                    "avgFrontalScore": an["avgFrontalScore"],
                    "cameraPath": an["cameraPath"],
                }
            )

    candidates.sort(key=lambda c: (c["faceSamples"] > 0, c["qualityScore"]), reverse=True)
    # Round-robin pick across distinct source files when possible to keep montage varied
    chosen: list[dict[str, Any]] = []
    by_src: dict[str, list[dict[str, Any]]] = {}
    for c in candidates:
        by_src.setdefault(c["src"], []).append(c)
    while len(chosen) < count and any(by_src.values()):
        for src_k in list(by_src.keys()):
            if by_src[src_k] and len(chosen) < count:
                chosen.append(by_src[src_k].pop(0))

    if not chosen:
        fail("No usable montage scenes found in provided clips.")

    transitions = pick_varied_transitions(len(chosen))
    shots: list[dict[str, Any]] = []
    for i, c in enumerate(chosen):
        s_t = kicks[i]
        e_t = kicks[i + 1] if i + 1 < len(kicks) else s_t + 0.60
        shots.append(
            {
                "s": round(s_t, 3),
                "e": round(e_t, 3),
                "src": c["src"],
                "ss": c["ss"],
                "se_max": c["se_max"],
                "crop_y": c["crop_y"],
                "cx": c["cx"],
                "cy": min(0.55, max(0.36, c["cy"])),
                "trans": transitions[i],
                "z0": 1.05,
                "z1": 1.00,
                "shake": 0.44,
                "cameraPath": c["cameraPath"],
                "tag": f"shot_{i+1:02d}",
                "qualityScore": c["qualityScore"],
            }
        )

    plan = {
        "width": width,
        "height": height,
        "fps": fps,
        "crf": 11,
        "durationSec": round(shots[-1]["e"] + 1.8, 3),
        "audioPath": str(audio_path) if audio_path else None,
        "primaryDropSec": beat_data.get("primaryDropSec"),
        "kicksSec": kicks,
        "shots": shots,
        "finale": {"startSec": round(shots[-1]["e"], 3), "tunnelSec": 1.25, "fadeOutSec": 1.05},
    }
    out_plan.parent.mkdir(parents=True, exist_ok=True)
    out_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    if out_sheet is not None:
        cols = 4
        rows = max(1, (len(shots) + cols - 1) // cols)
        tw, th = 270, 480
        sheet = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
        for i, sh in enumerate(shots):
            cap = cv2.VideoCapture(sh["src"])
            cap.set(cv2.CAP_PROP_POS_MSEC, sh["ss"] * 1000.0)
            ok, frm = cap.read()
            cap.release()
            if not ok:
                continue
            y0, y1 = int(sh["crop_y"][0]), int(sh["crop_y"][1])
            frm = frm[y0:y1, :]
            fh, fw = frm.shape[:2]
            cw = min(fw, int(round(fh * (tw / th))))
            x0 = int(clamp(sh["cx"] * fw - cw * 0.5, 0, fw - cw))
            tile = cv2.resize(frm[:, x0 : x0 + cw], (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (tw, 28), (10, 12, 16), -1)
            cv2.putText(tile, f"{sh['tag']}|q={sh['qualityScore']:.0f}|cx={sh['cx']:.2f}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (90, 235, 255), 1, cv2.LINE_AA)
            r, cc = divmod(i, cols)
            sheet[r * th : (r + 1) * th, cc * tw : (cc + 1) * tw] = tile
        out_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_sheet), sheet)

    return {
        "ok": True,
        "planPath": str(out_plan),
        "sheetPath": str(out_sheet) if out_sheet else None,
        "shotCount": len(shots),
        "candidatesScored": len(candidates),
        "primaryDropSec": beat_data.get("primaryDropSec"),
        "yunetUsed": yunet_model is not None,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="VCT smart scene, face, watermark, SSIM/PSNR diff, and auto-plan CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-models", help="Download optional MIT YuNet ONNX face detector into user cache")
    p_dl.add_argument("--out-dir", default="", help="Optional target directory (default: ~/.cache/vct/models)")

    p_sc = sub.add_parser("detect-scenes", help="Detect hard scene cuts inside a video")
    p_sc.add_argument("--input", required=True)
    p_sc.add_argument("--threshold", type=float, default=0.42)
    p_sc.add_argument("--min-scene-sec", type=float, default=0.45)

    p_fa = sub.add_parser("analyze-faces", help="Detect faces, 5-landmark frontal score, watermarks, and safe crop")
    p_fa.add_argument("--input", required=True)
    p_fa.add_argument("--start", type=float, default=0.0)
    p_fa.add_argument("--end", type=float, default=-1.0)
    p_fa.add_argument("--samples", type=int, default=5)
    p_fa.add_argument("--yunet-model", default="")

    p_wm = sub.add_parser("detect-watermarks", help="Detect static corner logos and letterbox rows")
    p_wm.add_argument("--input", required=True)
    p_wm.add_argument("--samples", type=int, default=6)

    p_df = sub.add_parser("diff-ref", help="Measure FFmpeg SSIM and PSNR against a reference video")
    p_df.add_argument("--rendered", required=True)
    p_df.add_argument("--reference", required=True)
    p_df.add_argument("--ffmpeg-path", default="ffmpeg")

    p_ap = sub.add_parser("auto-plan", help="Generate a face-centered, logo-safe, beat-locked montage plan.json")
    p_ap.add_argument("--clips", nargs="+", required=True)
    p_ap.add_argument("--audio", default="")
    p_ap.add_argument("--out-plan", required=True)
    p_ap.add_argument("--out-sheet", default="")
    p_ap.add_argument("--count", type=int, default=12)
    p_ap.add_argument("--width", type=int, default=1080)
    p_ap.add_argument("--height", type=int, default=1920)
    p_ap.add_argument("--fps", type=int, default=60)
    p_ap.add_argument("--yunet-model", default="")

    p_ps = sub.add_parser("profile-style", help="Forensically measure pacing, optical-flow burst ratio, flashes, split-tone tint, and cut-to-kick offset")
    p_ps.add_argument("--input", required=True, help="Reference video path")
    p_ps.add_argument("--sheet", default="", help="Optional 4x4 contact sheet PNG output path")
    p_ps.add_argument("--ffmpeg-path", default="ffmpeg")

    args = parser.parse_args()

    if args.command == "download-models":
        out_dir = Path(args.out_dir).resolve() if args.out_dir else None
        dest = download_yunet_model(out_dir)
        print(json.dumps({"ok": True, "yunetModel": str(dest), "sizeBytes": dest.stat().st_size}))
        return

    if args.command == "diff-ref":
        r_p = Path(args.rendered).resolve()
        ref_p = Path(args.reference).resolve()
        if not r_p.is_file():
            fail(f"Rendered video not found: {r_p}")
        if not ref_p.is_file():
            fail(f"Reference video not found: {ref_p}")
        print(json.dumps(diff_reference(r_p, ref_p, args.ffmpeg_path), indent=2))
        return

    if args.command == "profile-style":
        ip = Path(args.input).resolve()
        if not ip.is_file():
            fail(f"Input video not found: {ip}")
        sh_p = Path(args.sheet).resolve() if args.sheet else None
        print(json.dumps(profile_reference_style(ip, sheet_out=sh_p, ffmpeg_bin=args.ffmpeg_path), indent=2))
        return

    if args.command == "detect-scenes":
        ip = Path(args.input).resolve()
        if not ip.is_file():
            fail(f"Input video not found: {ip}")
        print(json.dumps(detect_scenes(ip, threshold=args.threshold, min_scene_sec=args.min_scene_sec), indent=2))
        return

    if args.command == "analyze-faces":
        ip = Path(args.input).resolve()
        if not ip.is_file():
            fail(f"Input video not found: {ip}")
        ym = resolve_yunet_model(args.yunet_model)
        print(json.dumps(analyze_faces_in_video(ip, start_sec=args.start, end_sec=args.end, samples=args.samples, yunet_model=ym), indent=2))
        return

    if args.command == "detect-watermarks":
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        ip = Path(args.input).resolve()
        if not ip.is_file():
            fail(f"Input video not found: {ip}")
        cap = cv2.VideoCapture(str(ip))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = np.linspace(0, max(0, total_f - 2), max(3, args.samples), dtype=int)
        frms = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if ok:
                frms.append(f)
        cap.release()
        active_y = detect_active_rows(frms)
        print(json.dumps({"ok": True, "inputPath": str(ip), "activeRows": list(active_y), **detect_static_watermarks(frms, active_y)}, indent=2))
        return

    if args.command == "auto-plan":
        clips = [Path(c).resolve() for c in args.clips]
        for c in clips:
            if not c.is_file():
                fail(f"Clip not found: {c}")
        audio_p = Path(args.audio).resolve() if args.audio else None
        if audio_p is not None and not audio_p.is_file():
            fail(f"Audio not found: {audio_p}")
        ym = resolve_yunet_model(args.yunet_model)
        sheet_p = Path(args.out_sheet).resolve() if args.out_sheet else None
        res = auto_plan_montage(clips, audio_p, Path(args.out_plan).resolve(), sheet_p, count=args.count, width=args.width, height=args.height, fps=args.fps, yunet_model=ym)
        print(json.dumps(res, indent=2))


def profile_reference_style(video_path: Path, sheet_out: Path | None = None, ffmpeg_bin: str = "ffmpeg") -> dict[str, Any]:
    """Measure pacing, blurred-cut peaks, optical-flow burst ratio, flashes, split-tone tint, and beat anticipation."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        fail(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = n_fr / max(fps, 1e-6)

    step = 1 if n_fr <= 1800 else 2
    mads: list[float] = []
    lumas: list[float] = []
    sats: list[float] = []
    sharps: list[float] = []
    flow_mags: list[float] = []
    rb_hi: list[float] = []
    rb_lo: list[float] = []
    dup_cnt = 0
    prev_g = None
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % step != 0:
            idx += 1
            continue
        sh_h = max(16, int(round(180 * h / max(w, 1))))
        sm = cv2.resize(fr, (180, sh_h), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV).astype(np.float32)
        lumas.append(float(g.mean()))
        sats.append(float(hsv[:, :, 1].mean()))
        sharps.append(float(cv2.Laplacian(g, cv2.CV_32F).var()))
        hi = g > 190
        lo = g < 60
        if np.any(hi):
            rb_hi.append(float(sm[hi, 2].mean() - sm[hi, 0].mean()))
        if np.any(lo):
            rb_lo.append(float(sm[lo, 2].mean() - sm[lo, 0].mean()))
        if prev_g is not None:
            mad = float(np.mean(np.abs(g - prev_g)))
            mads.append(mad)
            if mad < 0.35:
                dup_cnt += 1
            if idx % (step * 2) == 0:
                fl = cv2.calcOpticalFlowFarneback(prev_g, g, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                flow_mags.append(float(np.mean(np.hypot(fl[:, :, 0], fl[:, :, 1]))))
        prev_g = g
        idx += 1
    cap.release()

    mads_np = np.array(mads, dtype=np.float32) if mads else np.zeros(1, dtype=np.float32)
    lumas_np = np.array(lumas, dtype=np.float32) if lumas else np.zeros(1, dtype=np.float32)
    thr = max(18.0, float(np.percentile(mads_np, 95)))
    cut_peaks: list[float] = []
    for i in range(1, max(1, len(mads_np) - 1)):
        if mads_np[i] >= thr and mads_np[i] >= mads_np[i - 1] and mads_np[i] >= mads_np[i + 1]:
            t_s = round((i * step) / fps, 3)
            if not cut_peaks or (t_s - cut_peaks[-1]) > 0.28:
                cut_peaks.append(t_s)
    gaps = [round(cut_peaks[i + 1] - cut_peaks[i], 3) for i in range(len(cut_peaks) - 1)]

    flashes: list[float] = []
    for i in range(2, max(2, len(lumas_np) - 2)):
        loc = float(np.median(lumas_np[max(0, i - 4) : min(len(lumas_np), i + 5)]))
        if float(lumas_np[i]) - loc > 22.0:
            flashes.append(round((i * step) / fps, 3))

    p50 = float(np.percentile(flow_mags, 50)) if flow_mags else 0.0
    p90 = float(np.percentile(flow_mags, 90)) if flow_mags else 0.0
    p_max = float(np.max(flow_mags)) if flow_mags else 0.0
    audio_info: dict[str, Any] = {}
    beat_py = Path(__file__).resolve().parent / "beat_sync.py"
    if beat_py.is_file():
        b_proc = subprocess.run(
            [sys.executable, str(beat_py), "--input", str(video_path), "--fps", f"{fps:.3f}", "--ffmpeg-path", ffmpeg_bin],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
        )
        if b_proc.returncode == 0:
            try:
                bd = json.loads(b_proc.stdout.strip().splitlines()[-1])
                audio_info = {
                    "bpm": bd.get("bpm"),
                    "primaryDropSec": bd.get("primaryDropSec"),
                    "kickCount": bd.get("kickCount"),
                }
                kicks = bd.get("kickTimesSec") or []
                if kicks and cut_peaks:
                    k_arr = np.array(kicks, dtype=np.float64)
                    offs = [float(np.min(np.abs(k_arr - p))) * 1000.0 for p in cut_peaks]
                    audio_info["cutToKickOffsetMs"] = {
                        "median": round(float(np.median(offs)), 1),
                        "p75": round(float(np.percentile(offs, 75)), 1),
                        "min": round(float(np.min(offs)), 1),
                    }
            except (json.JSONDecodeError, IndexError):
                audio_info = {}

    if sheet_out is not None and dur > 0:
        sheet_out.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video_path))
        tw, th = 270, max(64, int(round(270 * h / max(w, 1))))
        tiles = []
        for k in range(16):
            t = (k + 0.5) * dur / 16.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, fr = cap.read()
            if not ok:
                fr = np.zeros((max(1, h), max(1, w), 3), dtype=np.uint8)
            sm = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(sm, (0, 0), (tw, 24), (0, 0, 0), -1)
            cv2.putText(sm, f"{t:.2f}s", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(sm)
        cap.release()
        cv2.imwrite(str(sheet_out), np.vstack([np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(4)]))

    return {
        "ok": True,
        "inputPath": str(video_path),
        "sheetPath": str(sheet_out) if sheet_out else None,
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "durationSec": round(dur, 3),
        "duplicateRatio": round(dup_cnt / max(len(mads), 1), 4),
        "lumaMean": round(float(lumas_np.mean()), 2),
        "lumaStd": round(float(lumas_np.std()), 2),
        "saturationMean": round(float(np.mean(sats)) if sats else 0.0, 2),
        "sharpnessMedian": round(float(np.median(sharps)) if sharps else 0.0, 2),
        "shadowTintRB": round(float(np.mean(rb_lo)) if rb_lo else 0.0, 2),
        "highlightTintRB": round(float(np.mean(rb_hi)) if rb_hi else 0.0, 2),
        "flowMagP50": round(p50, 3),
        "flowMagP90": round(p90, 3),
        "flowMagMax": round(p_max, 3),
        "flowBurstRatio": round(p90 / max(p50, 1e-3), 2),
        "cutPeaksCount": len(cut_peaks),
        "cutPeaksSec": cut_peaks,
        "medianCutGapSec": round(float(np.median(gaps)), 3) if gaps else None,
        "flashSpikeCount": len(flashes),
        "flashSpikesSec": flashes,
        "audio": audio_info,
    }


if __name__ == "__main__":
    main()
