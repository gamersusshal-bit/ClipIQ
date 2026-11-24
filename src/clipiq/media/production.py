"""Validated, atomic rendering used by the new workflow and review UI."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import uuid


def probe(video: Path) -> dict:
    if not Path(video).is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe is missing. Install FFmpeg (Mac: brew install ffmpeg).")
    result = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams",
                             "-of", "json", str(video)], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"Cannot decode media: {result.stderr[-2000:]}")
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    duration = float(data.get("format", {}).get("duration", 0))
    if not videos or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Input must contain video with a finite positive duration")
    return {"duration": duration, "has_audio": any(s.get("codec_type") == "audio" for s in streams),
            "width": videos[0]["width"], "height": videos[0]["height"]}


def validate_interval(start: float, end: float, duration: float, maximum: float | None = None):
    if not all(math.isfinite(x) for x in (start, end, duration)) or not 0 <= start < end <= duration + 1e-6:
        raise ValueError(f"Invalid interval {start}..{end} for duration {duration}")
    if maximum is not None and end - start > maximum + 1e-6:
        raise ValueError(f"Clip exceeds maximum duration {maximum}s; split it before exporting")


def render(video: Path, start: float, end: float, output: Path, *,
           duration: float | None = None, maximum: float | None = None,
           portrait: bool = False, normalize: bool = True) -> dict:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is missing. Install it with: brew install ffmpeg")
    video, output = Path(video), Path(output)
    duration = probe(video)["duration"] if duration is None else duration
    validate_interval(start, end, duration, maximum)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}-{uuid.uuid4().hex}.mp4")
    # Fit the complete frame inside 9:16. No unverified subject crop.
    vf = ("scale=360:640:force_original_aspect_ratio=decrease:force_divisible_by=2,"
          "pad=360:640:(ow-iw)/2:(oh-ih)/2,setsar=1") if portrait else "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
               "-ss", str(start), "-i", str(video), "-t", str(end-start),
               "-map", "0:v:0", "-map", "0:a:0?", "-sn", "-vf", vf,
               "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "21",
               "-pix_fmt", "yuv420p", "-c:a", "aac"]
    if normalize:
        command += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
    command += ["-movflags", "+faststart", str(temporary)]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"FFmpeg failed: {result.stderr[-3000:]}")
        actual = probe(temporary)["duration"]
        if abs(actual - (end-start)) > .3:
            raise RuntimeError(f"Rendered duration {actual:.3f}s differs from requested {end-start:.3f}s")
        # Atomic no-clobber publication, including concurrent exports.
        os.link(temporary, output)
        return {"path": str(output.resolve()), "duration": actual, "portrait": portrait,
                "audio_normalization": "single-pass EBU R128" if normalize else "disabled"}
    finally:
        temporary.unlink(missing_ok=True)


def captions(segments: list[dict], start: float, end: float, output: Path) -> bool:
    def stamp(seconds):
        ms = round(seconds * 1000)
        return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}"
    lines = []
    for s in segments:
        lo, hi = max(start, s["start"]), min(end, s["end"])
        if hi > lo and s.get("text", "").strip():
            lines.append(f"{len(lines)+1}\n{stamp(lo-start)} --> {stamp(hi-start)}\n{s['text'].strip()}\n")
    if lines:
        with Path(output).open("x", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
    return bool(lines)
