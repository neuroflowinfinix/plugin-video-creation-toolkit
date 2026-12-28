import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { findPython3 } from "./helpers/fake_ffmpeg.js";

const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const PY_TOOLS_DIR = path.join(REPO_ROOT, "tools", "python");
const WHISPER_CUT_PY = path.join(PY_TOOLS_DIR, "whisper_cut.py");
const BEAT_SYNC_PY = path.join(PY_TOOLS_DIR, "beat_sync.py");
const YT_RESEARCH_PY = path.join(PY_TOOLS_DIR, "yt_research.py");

function runPython(py, args) {
  return spawnSync(py.cmd, [...py.prefixArgs, "-B", ...args], {
    cwd: PY_TOOLS_DIR,
    encoding: "utf8",
    timeout: 20000,
    env: {
      ...process.env,
      PYTHONUTF8: "1",
      PYTHONIOENCODING: "utf-8",
      PYTHONDONTWRITEBYTECODE: "1"
    }
  });
}

test("whisper_cut.py - pure unit tests (silence, retakes, merge/keeps, SRT, filter_complex, Hindi/Urdu tokens, empty words)", () => {
  const pyBin = findPython3();
  assert.ok(pyBin, "Python >= 3.9 is required to run Python pipeline unit tests");

  const pyScript = `
import json
import sys
sys.path.insert(0, ${JSON.stringify(PY_TOOLS_DIR)})
import whisper_cut as wc

# 1. Empty words
assert wc.normalize_tokens([]) == []
assert wc.detect_silence_cuts([], 10.0, 0.5) == []
assert wc.detect_retake_cuts([]) == []

# 2. Multilingual Hindi (Devanagari) & Urdu (Arabic script) normalize_tokens
hi_ur_words = [
    {"word": "नमस्ते,"},
    {"word": "दुनिया!"},
    {"word": "سلام،"},
    {"word": "پاکستان؟"},
    {"word": "Hello,"},
    {"word": "World!"},
    {"word": "..."},
]
tokens = wc.normalize_tokens(hi_ur_words)
assert tokens == ["नमस्ते", "दुनिया", "سلام", "پاکستان", "hello", "world"], tokens

# 3. detect_silence_cuts (leading, middle, below-threshold, trailing)
sil_words = [
    {"word": "hi", "startSec": 0.8, "endSec": 1.0},
    {"word": "there", "startSec": 1.8, "endSec": 2.1},
    {"word": "friend", "startSec": 2.4, "endSec": 2.7},
]
sil_cuts = wc.detect_silence_cuts(sil_words, total_duration=4.0, min_silence_sec=0.5)
assert len(sil_cuts) == 3, sil_cuts
assert [(c["startSec"], c["endSec"], c["reason"]) for c in sil_cuts] == [
    (0.0, 0.8, "silence"),
    (1.0, 1.8, "silence"),
    (2.7, 4.0, "silence"),
]

# 4. detect_retake_cuts (exact repeat, prefix restart, near duplicate, >4s gap ignored)
retake_words = [
    {"word": "hello", "startSec": 0.0, "endSec": 0.4},
    {"word": "world", "startSec": 0.45, "endSec": 0.8},
    {"word": "hello", "startSec": 1.2, "endSec": 1.5},
    {"word": "world", "startSec": 1.55, "endSec": 1.9},
    {"word": "we", "startSec": 3.0, "endSec": 3.2},
    {"word": "need", "startSec": 3.25, "endSec": 3.5},
    {"word": "we", "startSec": 4.0, "endSec": 4.2},
    {"word": "need", "startSec": 4.25, "endSec": 4.5},
    {"word": "more", "startSec": 4.55, "endSec": 4.8},
    {"word": "alpha", "startSec": 6.0, "endSec": 6.2},
    {"word": "beta", "startSec": 6.25, "endSec": 6.5},
    {"word": "gamma", "startSec": 6.55, "endSec": 6.8},
    {"word": "delta", "startSec": 7.2, "endSec": 7.4},
    {"word": "alpha", "startSec": 7.45, "endSec": 7.7},
    {"word": "beta", "startSec": 7.75, "endSec": 8.0},
    {"word": "gamma", "startSec": 8.05, "endSec": 8.3},
    {"word": "one", "startSec": 10.0, "endSec": 10.2},
    {"word": "two", "startSec": 10.25, "endSec": 10.5},
    {"word": "one", "startSec": 15.0, "endSec": 15.2},
    {"word": "two", "startSec": 15.25, "endSec": 15.5},
]
retakes = wc.detect_retake_cuts(retake_words)
assert len(retakes) == 3, retakes
assert [r["confidence"] for r in retakes] == [0.92, 0.86, 0.75]

# 5. merge_cuts_and_compute_keeps
raw_cuts = [
    {"reason": "silence", "startSec": 0.5, "endSec": 1.2, "confidence": 0.95, "text": ""},
    {"reason": "retake", "startSec": 1.22, "endSec": 2.0, "confidence": 0.86, "text": "um try"},
    {"reason": "silence", "startSec": 3.0, "endSec": 3.0, "confidence": 0.95, "text": ""},
]
merged, keeps = wc.merge_cuts_and_compute_keeps(raw_cuts, total_duration=5.0)
assert len(merged) == 1, merged
assert merged[0]["reason"] == "retake"
assert merged[0]["startSec"] == 0.5 and merged[0]["endSec"] == 2.0
assert merged[0]["durationSec"] == 1.5
assert keeps == [
    {"index": 0, "startSec": 0.0, "endSec": 0.5, "durationSec": 0.5},
    {"index": 1, "startSec": 2.0, "endSec": 5.0, "durationSec": 3.0},
], keeps

# 6. build_srt (including whitespace-only segments without cue numbering gaps)
assert wc.build_srt([]) == ""
srt = wc.build_srt([
    {"startSec": 0.25, "endSec": 1.5, "text": "First line"},
    {"startSec": 3661.5, "endSec": 3663.0, "text": "Hour mark"},
])
assert srt == "1\\n00:00:00,250 --> 00:00:01,500\\nFirst line\\n\\n2\\n01:01:01,500 --> 01:01:03,000\\nHour mark\\n", srt
srt_ws = wc.build_srt([
    {"startSec": 0.25, "endSec": 1.5, "text": "  First line  "},
    {"startSec": 1.5, "endSec": 2.0, "text": "   \\t\\n  "},
    {"startSec": 2.0, "endSec": 2.5, "text": ""},
    {"startSec": 3661.5, "endSec": 3663.0, "text": "Hour mark"},
])
assert srt_ws == "1\\n00:00:00,250 --> 00:00:01,500\\nFirst line\\n\\n2\\n01:01:01,500 --> 01:01:03,000\\nHour mark\\n", srt_ws

# 7. build_filter_complex (empty, has_video=True, has_video=False, 30ms anti-pop afade)
assert wc.build_filter_complex([], True) == "# No keep segments detected.\\n"
fc_video = wc.build_filter_complex(keeps, has_video=True)
assert "[0:v]trim=start=0.000:end=0.500,setpts=PTS-STARTPTS[v0];" in fc_video
assert "[0:a]atrim=start=2.000:end=5.000,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.030,afade=t=out:st=2.970:d=0.030[a1];" in fc_video
assert "[v0][a0][v1][a1]concat=n=2:v=1:a=1[outv][outa]" in fc_video

fc_audio = wc.build_filter_complex(keeps, has_video=False)
assert "[0:v]" not in fc_audio
assert "[a0][a1]concat=n=2:v=0:a=1[outa]" in fc_audio

# 8. detect_filler_cuts, apply_cut_padding, and build_short_srt
filler_words = [
    {"word": "Um,", "startSec": 0.2, "endSec": 0.5},
    {"word": "we", "startSec": 0.6, "endSec": 0.8},
    {"word": "uh", "startSec": 0.9, "endSec": 1.1},
    {"word": "ship", "startSec": 1.2, "endSec": 1.5},
    {"word": "now", "startSec": 1.55, "endSec": 1.9},
]
fillers = wc.detect_filler_cuts(filler_words)
assert [(f["reason"], f["startSec"], f["endSec"]) for f in fillers] == [
    ("filler", 0.2, 0.5),
    ("filler", 0.9, 1.1),
], fillers
padded = wc.apply_cut_padding([{"reason": "silence", "startSec": 0.0, "endSec": 0.5}, {"reason": "filler", "startSec": 1.0, "endSec": 1.2}], total_duration=3.0, pad_sec=0.025)
assert padded[0]["startSec"] == 0.0 and padded[0]["endSec"] == 0.475, padded
assert padded[1]["startSec"] == 1.025 and padded[1]["endSec"] == 1.175, padded
short_srt = wc.build_short_srt(filler_words, words_per_cue=2, uppercase=True)
assert "UM, WE" in short_srt and "UH SHIP" in short_srt and "NOW" in short_srt, short_srt
print(json.dumps({"ok": True}))
`;

  const res = runPython(pyBin, ["-c", pyScript]);
  assert.equal(res.status, 0, res.stderr);
  assert.equal(JSON.parse(res.stdout.trim()).ok, true);
});

test("whisper_cut.py & beat_sync.py - CLI negative paths (missing files, invalid model, min-silence-ms, fps, sensitivity)", () => {
  const pyBin = findPython3();
  assert.ok(pyBin, "Python >= 3.9 is required to run Python pipeline CLI tests");

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "vct-py-cli-neg-"));
  try {
    const dummyMedia = path.join(tmpRoot, "dummy.mp4");
    const dummyAudio = path.join(tmpRoot, "dummy.wav");
    fs.writeFileSync(dummyMedia, "x", "utf8");
    fs.writeFileSync(dummyAudio, "x", "utf8");

    // whisper_cut.py CLI negative paths
    const missingIn = runPython(pyBin, [WHISPER_CUT_PY, "--input", path.join(tmpRoot, "missing.mp4")]);
    assert.notEqual(missingIn.status, 0);
    assert.match(missingIn.stderr, /Input media file not found:/);

    const badModel = runPython(pyBin, [WHISPER_CUT_PY, "--input", dummyMedia, "--model", "giant"]);
    assert.notEqual(badModel.status, 0);
    assert.match(badModel.stderr, /Invalid --model 'giant'/);

    for (const badSilence of ["0", "-100"]) {
      const badSilRun = runPython(pyBin, [WHISPER_CUT_PY, "--input", dummyMedia, "--min-silence-ms", badSilence]);
      assert.notEqual(badSilRun.status, 0);
      assert.match(badSilRun.stderr, /--min-silence-ms must be a positive integer/);
    }

    // beat_sync.py CLI negative paths
    const missingAudioFlag = runPython(pyBin, [BEAT_SYNC_PY]);
    assert.notEqual(missingAudioFlag.status, 0);
    assert.match(missingAudioFlag.stderr, /required: --input/);

    const missingAudioFile = runPython(pyBin, [BEAT_SYNC_PY, "--input", path.join(tmpRoot, "missing.wav")]);
    assert.notEqual(missingAudioFile.status, 0);
    assert.match(missingAudioFile.stderr, /Audio input file not found:/);

    for (const badFps of ["0", "-5", "241"]) {
      const badFpsRun = runPython(pyBin, [BEAT_SYNC_PY, "--input", dummyAudio, "--fps", badFps]);
      assert.notEqual(badFpsRun.status, 0);
      assert.match(badFpsRun.stderr, /--fps must be in \(0, 240\]/);
    }

    for (const badSens of ["0", "-0.2", "1.5"]) {
      const badSensRun = runPython(pyBin, [BEAT_SYNC_PY, "--input", dummyAudio, "--sensitivity", badSens]);
      assert.notEqual(badSensRun.status, 0);
      assert.match(badSensRun.stderr, /--sensitivity must be between 0\.0 \(exclusive\) and 1\.0 \(inclusive\)/);
    }
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("yt_channel.py & yt_research.py - pure unit tests (compute_channel_outliers, parse_subtitle_file)", () => {
  const pyBin = findPython3();
  assert.ok(pyBin, "Python >= 3.9 is required to run Python research unit tests");

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "vct-py-yt-unit-"));
  try {
    const vttPath = path.join(tmpRoot, "captions.vtt");
    fs.writeFileSync(
      vttPath,
      [
        "WEBVTT",
        "Kind: captions",
        "Language: en",
        "",
        "NOTE comment block",
        "",
        "00:00:01.000 --> 00:00:03.250",
        "<c>Hello</c> &amp; &lt;welcome&gt; &#39;creators&#39;",
        "",
        "00:00:03.250 --> 00:00:05.000",
        "Hello &amp; &lt;welcome&gt; &#39;creators&#39;",
        "",
        "00:00:05.500 --> 00:00:08.000",
        "Second cue line"
      ].join("\n"),
      "utf8"
    );

    const srtPath = path.join(tmpRoot, "captions.srt");
    fs.writeFileSync(
      srtPath,
      [
        "1",
        "00:01:02,500 --> 00:01:04,750",
        "Line one &quot;quoted&quot;",
        "Line two",
        "",
        "2",
        "00:01:05,000 --> 00:01:07,000",
        "Final line"
      ].join("\n"),
      "utf8"
    );

    const pyScript = `
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
sys.path.insert(0, ${JSON.stringify(PY_TOOLS_DIR)})
import yt_channel as yc
import yt_research as yr

now_utc = datetime.now(timezone.utc)
recent_utc = (now_utc - timedelta(days=5)).isoformat().replace("+00:00", "Z")
recent_naive = (now_utc - timedelta(days=2)).replace(tzinfo=None).isoformat()
old_utc = (now_utc - timedelta(days=90)).isoformat().replace("+00:00", "Z")

items = [
    {"id": "old", "viewCount": 999999, "publishedAt": old_utc},
    {"id": "v1", "viewCount": 100, "publishedAt": recent_utc},
    {"id": "v2", "viewCount": 200, "publishedAt": recent_naive},
    {"id": "v3", "viewCount": 1000, "publishedAt": "not-a-date"},
]
median_views, ranked = yc.compute_channel_outliers(items, days=30)
assert median_views == 200.0, median_views
assert [r["id"] for r in ranked] == ["v3", "v2", "v1"], ranked
assert [r["outlierScore"] for r in ranked] == [5.0, 1.0, 0.5], ranked

median_all, ranked_all = yc.compute_channel_outliers(
    [{"id": "old", "viewCount": 400, "publishedAt": old_utc}],
    days=0,
)
assert median_all == 400.0 and len(ranked_all) == 1

empty_med, empty_items = yc.compute_channel_outliers([], days=30)
assert empty_med == 0.0 and empty_items == []

vtt_segs, vtt_text = yr.parse_subtitle_file(Path(${JSON.stringify(vttPath)}))
assert len(vtt_segs) == 2, vtt_segs
assert vtt_segs[0] == {"startSec": 1.0, "endSec": 3.25, "text": "Hello & <welcome> 'creators'"}
assert vtt_segs[1] == {"startSec": 5.5, "endSec": 8.0, "text": "Second cue line"}
assert vtt_text == "Hello & <welcome> 'creators' Second cue line"

srt_segs, srt_text = yr.parse_subtitle_file(Path(${JSON.stringify(srtPath)}))
assert len(srt_segs) == 2, srt_segs
assert srt_segs[0] == {"startSec": 62.5, "endSec": 64.75, "text": 'Line one "quoted" Line two'}
assert srt_text == 'Line one "quoted" Line two Final line'
print(json.dumps({"ok": True}))
`;

    const res = runPython(pyBin, ["-c", pyScript]);
    assert.equal(res.status, 0, res.stderr);
    assert.match(res.stderr, /Warning: ignoring cutoff filter for unparseable publishedAt 'not-a-date'/);
    assert.equal(JSON.parse(res.stdout.trim()).ok, true);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("yt_research.py - CLI negative paths (video 0/>3 URLs, channel days/max-items, transcript url, script_check empty/wpm)", () => {
  const pyBin = findPython3();
  assert.ok(pyBin, "Python >= 3.9 is required to run Python research CLI tests");

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "vct-py-yt-cli-"));
  try {
    const zeroUrls = runPython(pyBin, [YT_RESEARCH_PY, "--mode", "video"]);
    assert.notEqual(zeroUrls.status, 0);
    assert.match(zeroUrls.stderr, /Mode 'video' requires at least one --url or --urls value/);

    const fourUrls = runPython(pyBin, [
      YT_RESEARCH_PY,
      "--mode",
      "video",
      "--urls",
      "https://youtu.be/a",
      "https://youtu.be/b",
      "https://youtu.be/c",
      "https://youtu.be/d"
    ]);
    assert.notEqual(fourUrls.status, 0);
    assert.match(fourUrls.stderr, /Mode 'video' supports at most 3 URLs per invocation \(received 4\)/);

    const negDays = runPython(pyBin, [
      YT_RESEARCH_PY,
      "--mode",
      "channel",
      "--url",
      "https://youtube.com/@sample",
      "--days",
      "-1"
    ]);
    assert.notEqual(negDays.status, 0);
    assert.match(negDays.stderr, /--days must be a non-negative integer/);

    for (const badMax of ["0", "101"]) {
      const maxRun = runPython(pyBin, [
        YT_RESEARCH_PY,
        "--mode",
        "channel",
        "--url",
        "https://youtube.com/@sample",
        "--max-items",
        badMax
      ]);
      assert.notEqual(maxRun.status, 0);
      assert.match(maxRun.stderr, /--max-items must be between 1 and 100/);
    }

    const noTranscriptUrl = runPython(pyBin, [YT_RESEARCH_PY, "--mode", "transcript"]);
    assert.notEqual(noTranscriptUrl.status, 0);
    assert.match(noTranscriptUrl.stderr, /Mode 'transcript' requires --url/);

    const emptyScript = runPython(pyBin, [YT_RESEARCH_PY, "--mode", "script_check", "--text", "   "]);
    assert.notEqual(emptyScript.status, 0);
    assert.match(emptyScript.stderr, /Mode 'script_check' requires non-empty --script-path or --text/);

    const zeroWpm = runPython(pyBin, [
      YT_RESEARCH_PY,
      "--mode",
      "script_check",
      "--text",
      "Valid spoken line.",
      "--wpm",
      "0"
    ]);
    assert.notEqual(zeroWpm.status, 0);
    assert.match(zeroWpm.stderr, /--wpm must be a positive number/);

    const missingScriptFile = runPython(pyBin, [
      YT_RESEARCH_PY,
      "--mode",
      "script_check",
      "--script-path",
      path.join(tmpRoot, "missing.txt")
    ]);
    assert.notEqual(missingScriptFile.status, 0);
    assert.match(missingScriptFile.stderr, /Script file not found:/);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("color_grade.py, timeline_view.py, and twixtor_edit.py - unit & CLI negative-path checks", () => {
  const pyBin = findPython3();
  assert.ok(pyBin, "Python >= 3.9 is required to run Python media utility tests");

  const colorGradePy = path.join(PY_TOOLS_DIR, "color_grade.py");
  const timelineViewPy = path.join(PY_TOOLS_DIR, "timeline_view.py");
  const twixtorEditPy = path.join(PY_TOOLS_DIR, "twixtor_edit.py");

  const pyScript = `
import json, sys
sys.path.insert(0, ${JSON.stringify(PY_TOOLS_DIR)})
import color_grade as cg
import twixtor_edit as te

# color_grade.py pure unit checks
assert "crisp_clean" in cg.GRADE_PRESETS
assert "unsharp" in cg.get_preset_filter("neutral_punch")
flt, adj = cg.compute_auto_grade_from_stats(0.32, 0.14, 0.20, sharpen=True)
assert flt.startswith("eq=contrast=") and "unsharp=" in flt, flt
assert adj["brightness"] > 0 and adj["contrast"] > 1.0, adj
try:
    cg.get_preset_filter("nonexistent")
    raise AssertionError("Expected KeyError")
except KeyError:
    pass

# twixtor_edit.py pure unit checks (stdlib-compatible)
assert te.detect_duplicate_frame_ratio([0.01, 0.02, 5.0, 0.0]) == 0.75
assert te.detect_duplicate_frame_ratio([]) == 0.0
assert te.scale_velocity_for_fps(1.0, 23.976, 60.0) < 0.41
assert te.scale_velocity_for_fps(1.0, 60.0, 60.0) == 1.0
assert te.trans_duration("whip_soft") == 0.34
assert te.trans_duration("spin_zoom") == 0.30
assert te.trans_duration("smooth_zoom_cross") == 0.26
print(json.dumps({"ok": True}))
`;
  const unitRes = runPython(pyBin, ["-c", pyScript]);
  assert.equal(unitRes.status, 0, unitRes.stderr);
  assert.equal(JSON.parse(unitRes.stdout.trim()).ok, true);

  // CLI list / preset / negative paths
  const listRes = runPython(pyBin, [colorGradePy, "list"]);
  assert.equal(listRes.status, 0, listRes.stderr);
  assert.ok(JSON.parse(listRes.stdout).presets.crisp_clean);

  const badPreset = runPython(pyBin, [colorGradePy, "preset", "does-not-exist"]);
  assert.notEqual(badPreset.status, 0);
  assert.match(badPreset.stderr, /Unknown grade preset/);

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "vct-py-edit-neg-"));
  try {
    const missingMp4 = path.join(tmpRoot, "missing.mp4");
    const tlMissing = runPython(pyBin, [timelineViewPy, "--input", missingMp4, "--out", path.join(tmpRoot, "out.png")]);
    assert.notEqual(tlMissing.status, 0);
    assert.match(tlMissing.stderr, /Input media file not found:/);

    const twMissing = runPython(pyBin, [twixtorEditPy, "analyze-clip", "--input", missingMp4]);
    assert.notEqual(twMissing.status, 0);
    assert.match(twMissing.stderr, /Input video file not found:/);

    const twPlanMissing = runPython(pyBin, [twixtorEditPy, "render", "--plan", path.join(tmpRoot, "nope.json"), "--out", path.join(tmpRoot, "out.mp4")]);
    assert.notEqual(twPlanMissing.status, 0);
    assert.match(twPlanMissing.stderr, /Plan JSON not found:/);

    // scene_smart.py unit & CLI checks
    const sceneSmartPy = path.join(PY_TOOLS_DIR, "scene_smart.py");
    const ssScript = `
import json, sys
sys.path.insert(0, ${JSON.stringify(PY_TOOLS_DIR)})
import scene_smart as ss
import twixtor_edit as te

# Multi-speaker safe crop keeps both faces inside frame with margin
rect = ss.compute_safe_crop_rect(1080, 608, [
    {"x": 200, "y": 100, "w": 120, "h": 140},
    {"x": 460, "y": 110, "w": 110, "h": 130},
])
assert rect[0] < 200 and rect[2] > 570 and rect[1] < 100 and rect[3] > 240, rect

# 5-landmark frontal score penalizes extreme yaw asymmetry
frontal = ss.face_frontal_score({"confidence": 0.95, "landmarks": [[100, 100], [160, 100], [130, 125]]})
turned = ss.face_frontal_score({"confidence": 0.95, "landmarks": [[100, 100], [160, 100], [178, 125]]})
assert frontal > turned, (frontal, turned)

# Transition variety never repeats consecutively
trs = ss.pick_varied_transitions(12)
assert trs[0] == "none" and all(trs[i] != trs[i - 1] for i in range(1, len(trs))), trs

# C1 Catmull-Rom spline camera stays clamped and smooth
sp0 = te.eval_camera_path([[0.0, 0.2, 0.4, 1.0, 0.0], [1.0, 0.6, 0.5, 1.08, 1.0]], 0.5)
assert 0.35 < sp0[0] < 0.45 and 1.03 < sp0[2] < 1.05, sp0
assert te.eval_camera_path([], 0.5) is None
print(json.dumps({"ok": True}))
`;
    const ssUnit = runPython(pyBin, ["-c", ssScript]);
    assert.equal(ssUnit.status, 0, ssUnit.stderr);
    assert.equal(JSON.parse(ssUnit.stdout.trim()).ok, true);

    const backendsRes = runPython(pyBin, [twixtorEditPy, "backends"]);
    assert.equal(backendsRes.status, 0, backendsRes.stderr);
    assert.equal(JSON.parse(backendsRes.stdout).ok, true);

    const scMissing = runPython(pyBin, [sceneSmartPy, "detect-scenes", "--input", missingMp4]);
    assert.notEqual(scMissing.status, 0);
    assert.match(scMissing.stderr, /Input video not found:/);

    const diffMissing = runPython(pyBin, [sceneSmartPy, "diff-ref", "--rendered", missingMp4, "--reference", missingMp4]);
    assert.notEqual(diffMissing.status, 0);
    assert.match(diffMissing.stderr, /Rendered video not found:/);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("lossless_cut.py, sfx_master.py, twixtor_edit.py seam/dedupe/halation, and whisper_cut.py caption roles", () => {
  const pyBin = findPython3();
  assert.ok(pyBin, "Python >= 3.9 is required");
  const losslessCutPy = path.join(PY_TOOLS_DIR, "lossless_cut.py");
  const sfxMasterPy = path.join(PY_TOOLS_DIR, "sfx_master.py");
  const twixtorEditPy = path.join(PY_TOOLS_DIR, "twixtor_edit.py");
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "vct-studio-upgrade-"));

  try {
    // 1. Pure unit tests for twixtor_edit (dedupe, cut-the-curve, zoom-through, halation, vector ledger),
    //    lossless_cut (timecode/segment/snap), and whisper_cut (speaker turns + drop/rail/embed roles).
    const unitScript = `
import json, sys
import numpy as np
sys.path.insert(0, r"${PY_TOOLS_DIR}")
import lossless_cut as lc
import twixtor_edit as te
import whisper_cut as wc

# lossless_cut helpers
assert lc.parse_timecode("01:02.5") == 62.5
assert lc.parse_timecode("00:00:10") == 10.0
segs = lc.parse_segments_spec("0:01-0:04, 0:06-0:09")
assert len(segs) == 2 and segs[0]["start"] == 1.0 and segs[1]["end"] == 9.0
assert lc.snap_range_to_keyframes(1.3, 4.2, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 6.0) == (1.0, 5.0)

# whisper_cut speaker turns + HyperFrames drop/rail/embed roles
words = [
    {"word": "um", "startSec": 0.0, "endSec": 0.2, "speaker": "SPEAKER_00"},
    {"word": "HOLD!", "startSec": 0.3, "endSec": 0.6, "speaker": "SPEAKER_00"},
    {"word": "FAST!", "startSec": 0.7, "endSec": 1.0, "speaker": "SPEAKER_00"},
    {"word": "hello", "startSec": 1.8, "endSec": 2.0, "speaker": "SPEAKER_01"},
    {"word": "YES!", "startSec": 2.5, "endSec": 2.8, "speaker": "SPEAKER_01"},
]
roles = wc.classify_caption_roles(words, min_embed_gap_sec=1.6)
assert [w["captionRole"] for w in roles] == ["drop", "embed", "rail", "rail", "embed"], roles
turns = wc.build_speaker_turns(words, max_gap_sec=0.65)
assert len(turns) == 2 and turns[0]["speaker"] == "SPEAKER_00" and turns[1]["speaker"] == "SPEAKER_01", turns

# twixtor_edit dedupe_frames removes repeated frozen frames while mapping indices
f0 = np.zeros((72, 128, 3), dtype=np.uint8)
f1 = np.full((72, 128, 3), 80, dtype=np.uint8)
f2 = np.full((72, 128, 3), 160, dtype=np.uint8)
uniq, mapping = te.dedupe_frames([f0, f0.copy(), f1, f1.copy(), f1.copy(), f2], thresh=0.35)
assert len(uniq) == 3 and len(mapping) == 6 and mapping[0] == 0 and mapping[-1] == 2, (len(uniq), mapping)

# twixtor_edit HyperFrames transitions + halation
a = np.full((90, 160, 3), 60, dtype=np.uint8)
b = np.full((90, 160, 3), 190, dtype=np.uint8)
for tt in ("cut_the_curve_left", "cut_the_curve_right", "cut_the_curve_up", "cut_the_curve_down", "zoom_through", "inverse_zoom_through"):
    assert te.trans_duration(tt) > 0.3
    mid_out = te.apply_transition(a, b, tt, 0.25)
    mid_in = te.apply_transition(a, b, tt, 0.75)
    assert mid_out.shape == a.shape and mid_in.shape == b.shape
bright = np.full((64, 64, 3), 240, dtype=np.uint8)
hal = te.apply_halation(bright, thresh=200, amount=0.14)
assert hal.shape == bright.shape and float(hal.mean()) >= float(bright.mean())

# twixtor_edit vector ledger catches ping-pong & Z-sign flips
bad_pingpong = te.validate_vector_ledger([
    {"s": 0.0, "e": 1.0, "trans": "none", "tag": "a"},
    {"s": 1.0, "e": 2.0, "trans": "cut_the_curve_left", "tag": "b"},
    {"s": 2.0, "e": 3.0, "trans": "cut_the_curve_right", "tag": "c"},
])
assert not bad_pingpong["ok"] and bad_pingpong["warningCount"] == 1, bad_pingpong

bad_z = te.validate_vector_ledger([
    {"s": 0.0, "e": 1.0, "trans": "none", "tag": "a"},
    {"s": 1.0, "e": 2.0, "trans": "zoom_through", "tag": "b"},
    {"s": 2.0, "e": 3.0, "trans": "inverse_zoom_through", "tag": "c"},
])
assert not bad_z["ok"] and bad_z["warningCount"] == 1, bad_z

ok_flow = te.validate_vector_ledger([
    {"s": 0.0, "e": 1.0, "trans": "none", "tag": "a"},
    {"s": 1.0, "e": 2.0, "trans": "cut_the_curve_left", "tag": "b"},
    {"s": 2.0, "e": 3.0, "trans": "cut_the_curve_left", "tag": "c"},
    {"s": 3.0, "e": 4.0, "trans": "inverse_zoom_through", "tag": "d", "chapterBreak": True},
])
assert ok_flow["ok"] and ok_flow["warningCount"] == 0, ok_flow
print(json.dumps({"ok": True}))
`;
    const unitRes = runPython(pyBin, ["-c", unitScript]);
    assert.equal(unitRes.status, 0, unitRes.stderr);
    assert.equal(JSON.parse(unitRes.stdout.trim()).ok, true);

    // 2. CLI check-seams --strict exit behavior
    const badPlan = path.join(tmpRoot, "bad_plan.json");
    const goodPlan = path.join(tmpRoot, "good_plan.json");
    fs.writeFileSync(badPlan, JSON.stringify({ shots: [
      { s: 0, e: 1, trans: "none", tag: "s0" },
      { s: 1, e: 2, trans: "whip_left", tag: "s1" },
      { s: 2, e: 3, trans: "whip_right", tag: "s2" }
    ] }));
    fs.writeFileSync(goodPlan, JSON.stringify({ shots: [
      { s: 0, e: 1, trans: "none", tag: "s0" },
      { s: 1, e: 2, trans: "cut_the_curve_left", tag: "s1" },
      { s: 2, e: 3, trans: "cut_the_curve_left", tag: "s2" }
    ] }));
    assert.equal(runPython(pyBin, [twixtorEditPy, "check-seams", "--plan", badPlan, "--strict"]).status, 1);
    assert.equal(runPython(pyBin, [twixtorEditPy, "check-seams", "--plan", goodPlan, "--strict"]).status, 0);

    // 3. Real FFmpeg integration tests for lossless_cut.py and sfx_master.py when ffmpeg is available.
    const ffCheck = spawnSync("ffmpeg", ["-version"], { encoding: "utf8" });
    if (ffCheck.status === 0) {
      const srcMp4 = path.join(tmpRoot, "synth.mp4");
      const gen = spawnSync("ffmpeg", [
        "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=6:size=320x240:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=6:sample_rate=48000",
        "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", srcMp4
      ], { encoding: "utf8" });
      assert.equal(gen.status, 0, gen.stderr);

      const kfRes = runPython(pyBin, [losslessCutPy, "keyframes", "--input", srcMp4]);
      assert.equal(kfRes.status, 0, kfRes.stderr);
      const kfJson = JSON.parse(kfRes.stdout);
      assert.equal(kfJson.ok, true);
      assert.ok(kfJson.keyframeCount >= 4, `expected >=4 keyframes, got ${kfJson.keyframeCount}`);

      const cutDir = path.join(tmpRoot, "cuts");
      const mergedMp4 = path.join(tmpRoot, "merged.mp4");
      const cutRes = runPython(pyBin, [
        losslessCutPy, "cut", "--input", srcMp4,
        "--segments", "0:00-0:02,0:03-0:05",
        "--snap-keyframes", "--out-dir", cutDir, "--merge", mergedMp4
      ]);
      assert.equal(cutRes.status, 0, cutRes.stderr);
      const cutJson = JSON.parse(cutRes.stdout);
      assert.equal(cutJson.ok, true);
      assert.equal(cutJson.segmentCount, 2);
      assert.ok(fs.existsSync(mergedMp4) && fs.statSync(mergedMp4).size > 0);

      const musicWav = path.join(tmpRoot, "bed.wav");
      const genAud = spawnSync("ffmpeg", [
        "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=6:sample_rate=48000",
        "-af", "volume=-14dB", "-ac", "2", "-c:a", "pcm_s16le", musicWav
      ], { encoding: "utf8" });
      assert.equal(genAud.status, 0, genAud.stderr);

      const masteredWav = path.join(tmpRoot, "mastered.wav");
      const sfxRes = runPython(pyBin, [
        sfxMasterPy, "mix", "--input", musicWav, "--out", masteredWav,
        "--drop", "2.0", "--transitions", "2.8,3.6", "--finale", "4.2",
        "--fade-out", "1.0", "--sfx-tail-guard", "1.0"
      ]);
      assert.equal(sfxRes.status, 0, sfxRes.stderr);
      const sfxJson = JSON.parse(sfxRes.stdout);
      assert.equal(sfxJson.ok, true);
      assert.equal(sfxJson.events.drop, true);
      assert.equal(sfxJson.events.whooshes, 2);
      assert.equal(sfxJson.events.finale, true);
      assert.ok(typeof sfxJson.integratedLufs === "number");
      assert.ok(sfxJson.truePeakDbfs <= -1.0, `peak exceeded -1.0 dBFS: ${sfxJson.truePeakDbfs}`);
      assert.ok(fs.existsSync(masteredWav) && fs.statSync(masteredWav).size > 0);
    }
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test("ae_vfx.py VFX engine, beat_sync.py MP4 container fallback, scene_smart.py profile-style, and sfx_master.py --slowed-reverb", () => {
  const pyBin = findPython3();
  assert.ok(pyBin, "Python >= 3.9 is required");
  const aeVfxPy = path.join(PY_TOOLS_DIR, "ae_vfx.py");
  const sceneSmartPy = path.join(PY_TOOLS_DIR, "scene_smart.py");
  const sfxMasterPy = path.join(PY_TOOLS_DIR, "sfx_master.py");
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "vct-ae-vfx-"));

  try {
    const unitScript = `
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"${PY_TOOLS_DIR}")
import ae_vfx as vx

# Anticipation beat-lock pulls cuts 65ms before kick hits
snapped = vx.anticipation_snap_times([0.02, 1.00, 2.50], anticipation_ms=65.0)
assert snapped == [0.0, 0.935, 2.435], snapped

# AE speed-graph velocity curves stay strictly <= max_vel with steep burst-to-hold contrast
for c in ("steep_s", "snap_tail", "smooth_u"):
    curve = vx.ae_graph_velocity(30, curve=c, min_vel=0.22, max_vel=1.00)
    assert len(curve) == 30 and max(curve) <= 1.00 and min(curve) >= 0.22
    assert curve[0] > curve[len(curve) // 2], (c, curve[0], curve[len(curve) // 2])

# VFX operators preserve shape and dtype
base = np.full((120, 180, 3), 100, dtype=np.uint8)
base[40:80, 60:120] = 225
flow = np.zeros((120, 180, 2), dtype=np.float32)
flow[:, :, 0] = 6.0
for out in (
    vx.rsmb_blur(base, flow, shutter=0.65, samples=5),
    vx.twitch_shake(base, 0.8, 1.23, seed=2),
    vx.ghost_echo(base, 0.7),
    vx.ripple_wave(base, 0.8, phase=1.4),
    vx.deep_glow(base, thresh=180, intensity=0.28),
    vx.impact_flash(base, 0.12),
    vx.dip_to_black(base, 0.5),
    vx.clarity_split_grade(base, "warm_noir"),
    vx.clarity_split_grade(base, "crisp_dark"),
    vx.clarity_split_grade(base, "neutral_hd"),
):
    assert out.shape == base.shape and out.dtype == np.uint8

# Stacked mixed-font kinetic title renders transparent RGBA PNG
title_p = Path(r"${tmpRoot}") / "title.png"
vx.render_stacked_kinetic_title(title_p, eyebrow="ACT ONE", hero="IMPACT", script="clean finish", width=540, height=960)
assert title_p.is_file() and title_p.stat().st_size > 1000
print(json.dumps({"ok": True}))
`;
    const unitRes = runPython(pyBin, ["-c", unitScript]);
    assert.equal(unitRes.status, 0, unitRes.stderr);
    assert.equal(JSON.parse(unitRes.stdout.trim()).ok, true);

    const presetsRes = runPython(pyBin, [aeVfxPy, "presets"]);
    assert.equal(presetsRes.status, 0, presetsRes.stderr);
    assert.equal(JSON.parse(presetsRes.stdout).ok, true);

    const ffCheck = spawnSync("ffmpeg", ["-version"], { encoding: "utf8" });
    if (ffCheck.status === 0) {
      const srcMp4 = path.join(tmpRoot, "sample.mp4");
      const gen = spawnSync("ffmpeg", [
        "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc=duration=3:size=160x284:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=110:duration=3:sample_rate=48000",
        "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", srcMp4
      ], { encoding: "utf8" });
      assert.equal(gen.status, 0, gen.stderr);

      // beat_sync.py decodes MP4 containers via automatic FFmpeg WAV extraction
      const bsRes = runPython(pyBin, [BEAT_SYNC_PY, "--input", srcMp4, "--fps", "60"]);
      assert.equal(bsRes.status, 0, bsRes.stderr);
      const bsJson = JSON.parse(bsRes.stdout.trim().split("\n").at(-1));
      assert.equal(bsJson.ok, true);

      // scene_smart.py profile-style produces full forensic JSON + 4x4 sheet
      const sheetPng = path.join(tmpRoot, "prof_sheet.png");
      const psRes = runPython(pyBin, [sceneSmartPy, "profile-style", "--input", srcMp4, "--sheet", sheetPng]);
      assert.equal(psRes.status, 0, psRes.stderr);
      const psJson = JSON.parse(psRes.stdout);
      assert.equal(psJson.ok, true);
      assert.ok(fs.existsSync(sheetPng) && fs.statSync(sheetPng).size > 1000);

      // ae_vfx.py apply-clip processes video with RSMB + grade + Twitch/Ghost/Ripple/Flash
      const fxMp4 = path.join(tmpRoot, "fx.mp4");
      const fxRes = runPython(pyBin, [
        aeVfxPy, "apply-clip", "--input", srcMp4, "--out", fxMp4,
        "--grade", "warm_noir", "--rsmb", "0.5",
        "--twitch-at", "0.5", "--ghost-at", "0.5", "--ripple-at", "1.0", "--flash-at", "0.5"
      ]);
      assert.equal(fxRes.status, 0, fxRes.stderr);
      assert.equal(JSON.parse(fxRes.stdout).ok, true);
      assert.ok(fs.existsSync(fxMp4) && fs.statSync(fxMp4).size > 0);

      // sfx_master.py --slowed-reverb stretches duration and keeps peak safe
      const srWav = path.join(tmpRoot, "slowed.wav");
      const srRes = runPython(pyBin, [
        sfxMasterPy, "mix", "--input", srcMp4, "--out", srWav,
        "--slowed-reverb", "--speed-factor", "0.88", "--reverb-wet", "0.24",
        "--fade-out", "0.5", "--sfx-tail-guard", "0.5"
      ]);
      assert.equal(srRes.status, 0, srRes.stderr);
      const srJson = JSON.parse(srRes.stdout);
      assert.equal(srJson.ok, true);
      assert.equal(srJson.slowedReverb, true);
      assert.ok(srJson.durationSec > 3.1, `expected stretched duration > 3.1s, got ${srJson.durationSec}`);
      assert.ok(srJson.truePeakDbfs <= -1.0, `peak exceeded -1.0 dBFS: ${srJson.truePeakDbfs}`);
    }
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
