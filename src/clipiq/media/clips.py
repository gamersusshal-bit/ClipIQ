import subprocess
from pathlib import Path


def extract_clip(video_path, start, end, output_path):
    """
    Extract a video segment using FFmpeg.
    """

    video_path = Path(video_path)
    output_path = Path(output_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if start < 0 or end <= start:
        raise ValueError("Invalid clip time range.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-y",
        "-ss", str(start),
        "-i", str(video_path),
        "-t", str(end - start),
        "-c:v", "libx264",
        "-c:a", "aac",
        "-preset", "fast",
        "-crf", "18",
        str(output_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Clip extraction failed: {result.stderr}"
        )

    if not output_path.exists():
        raise RuntimeError("FFmpeg produced no clip file.")

    return output_path
