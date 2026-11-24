"""Optional end-to-end FFmpeg integration test on a synthetic video."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from clipiq.boundaries import render_refined_clips, refine_candidates


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg not installed")
class TestVideoRendering(unittest.TestCase):
    def test_render_one_clip(self):
        with tempfile.TemporaryDirectory() as dirname:
            path = Path(dirname)
            video = path / "synthetic.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=160x96:r=12:d=3",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
            ], check=True, capture_output=True)
            rows = refine_candidates([{"candidate_id": 1, "start": .5, "end": 1.8}], [], 3)
            rendered = render_refined_clips(video, rows, path / "out", limit=1)
            self.assertEqual(len(rendered), 1)
            self.assertGreater(rendered[0].stat().st_size, 100)
            probe = subprocess.run([
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(rendered[0]),
            ], capture_output=True, text=True, check=True)
            self.assertAlmostEqual(float(probe.stdout.strip()), 1.3, delta=.25)


if __name__ == "__main__":
    unittest.main()
