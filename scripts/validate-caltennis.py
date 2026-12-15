#!/usr/bin/env python3
"""Validate SanaHome Tennis Coach line calling against real Hugging Face `demalenk/caltennis` footage.

Streams a short 20-second slice from the public `demalenk/caltennis` dataset (1080p 60Hz
fence-mounted iPhone match play), extracts 5 human-verified ground-truth test sequences
(3 IN, 1 OUT long past the baseline, 1 UNCLEAR idle between points), and calls the live
`POST /tennis/line-call` endpoint on DGX Spark to validate accuracy and latency.

Usage:
  python3 scripts/validate-caltennis.py
  make validate-caltennis
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

HF_VIDEO_URL = (
    "https://huggingface.co/datasets/demalenk/caltennis/resolve/main/"
    "01_23_2026_17_00_court2/01_23_2026_16_59_47_000_court2_E_1_18_20_30_998.mp4"
)

# Ground-truth sequences from 00:10:00..00:10:20 @ 8 fps (1-based frame indices)
CALTENNIS_TEST_CASES = [
    ("caltennis_01_IN_midcourt", [8, 9, 10, 11, 12], "IN"),
    ("caltennis_02_OUT_past_baseline", [39, 40, 41, 42, 43], "OUT"),
    ("caltennis_03_UNCLEAR_between_points", [28, 29, 30, 31, 32], "UNCLEAR"),
    ("caltennis_04_IN_service_line", [90, 91, 92, 93, 94], "IN"),
    ("caltennis_05_IN_deep_baseline", [118, 119, 120, 121, 122], "IN"),
]


def ensure_caltennis_frames(work_dir: Path) -> Path:
    frames_dir = work_dir / "f8"
    if len(list(frames_dir.glob("f_*.jpg"))) >= 130:
        return frames_dir
    frames_dir.mkdir(parents=True, exist_ok=True)
    clip_path = work_dir / "clip_e1.mp4"
    if not clip_path.exists():
        print(f"Streaming 20s clip from Hugging Face demalenk/caltennis -> {clip_path} ...")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-ss",
                "00:10:00",
                "-i",
                HF_VIDEO_URL,
                "-t",
                "20",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-an",
                str(clip_path),
            ],
            check=True,
        )
    print(f"Extracting 8 fps 960px frames -> {frames_dir} ...")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(clip_path),
            "-vf",
            "fps=8,scale=960:-2",
            "-q:v",
            "3",
            str(frames_dir / "f_%03d.jpg"),
        ],
        check=True,
    )
    return frames_dir


def main() -> int:
    worker_url = os.environ.get("SANAHOME_WORKER_URL", "http://127.0.0.1:8095").rstrip("/")
    work_dir = Path(os.environ.get("CALTENNIS_CACHE_DIR", "/tmp/caltennis_eval"))
    frames_dir = ensure_caltennis_frames(work_dir)

    passed = 0
    total_time = 0.0
    print(f"\n=== Validating {worker_url}/tennis/line-call on demalenk/caltennis ===")
    for name, idxs, expected in CALTENNIS_TEST_CASES:
        frames_payload = []
        for k in idxs:
            img_path = frames_dir / f"f_{k:03d}.jpg"
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            frames_payload.append(
                {
                    "data_url": f"data:image/jpeg;base64,{b64}",
                    "label": f"t={k / 8.0:.2f}s",
                }
            )
        body = json.dumps(
            {
                "frames": frames_payload,
                "question": "Assess the yellow tennis ball directly against the real painted white court lines. Was it IN, OUT, or UNCLEAR?",
                "notify_watch": False,
                "auto_watch": True,
            }
        ).encode("utf-8")

        t0 = time.monotonic()
        req = urllib.request.Request(
            f"{worker_url}/tennis/line-call",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dt = time.monotonic() - t0
        total_time += dt
        got = str(data.get("verdict", "")).upper()
        ok = got == expected
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {name:34s} exp={expected:7s} got={got:7s} "
            f"conf={data.get('confidence', 0):.2f} line={str(data.get('line_name', ''))[:12]:12s} "
            f"xy={data.get('court_xy')} dt={dt:5.2f}s | {str(data.get('explanation', ''))[:80]}"
        )

    avg_dt = total_time / max(1, len(CALTENNIS_TEST_CASES))
    print(f"\nResult: {passed}/{len(CALTENNIS_TEST_CASES)} passed (avg latency: {avg_dt:.2f}s)")
    return 0 if passed == len(CALTENNIS_TEST_CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
