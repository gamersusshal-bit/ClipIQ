import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, Mock

from clipiq.media.clips import extract_clip


class TestClipExtraction(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.video_path = self.root / "test_video.mp4"
        self.video_path.touch()

        self.output_path = self.root / "output" / "clip.mp4"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_missing_video(self):
        with self.assertRaises(FileNotFoundError):
            extract_clip(
                self.root / "missing.mp4",
                1.0,
                5.0,
                self.output_path
            )

    def test_invalid_time_range(self):
        invalid_ranges = [
            (-1.0, 5.0),
            (5.0, 5.0),
            (6.0, 3.0)
        ]

        for start, end in invalid_ranges:
            with self.subTest(start=start, end=end):
                with self.assertRaises(ValueError):
                    extract_clip(
                        self.video_path,
                        start,
                        end,
                        self.output_path
                    )

    @patch("clipiq.media.clips.subprocess.run")
    def test_successful_extraction(self, mock_run):
        mock_run.return_value = Mock(
            returncode=0,
            stderr=""
        )

        def create_output(*args, **kwargs):
            self.output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )
            self.output_path.touch()

            return mock_run.return_value

        mock_run.side_effect = create_output

        result = extract_clip(
            self.video_path,
            2.0,
            7.0,
            self.output_path
        )

        self.assertEqual(result, self.output_path)
        self.assertTrue(self.output_path.exists())

        command = mock_run.call_args.args[0]

        self.assertIn("-ss", command)
        self.assertIn("2.0", command)
        self.assertIn("-t", command)
        self.assertIn("5.0", command)

    @patch("clipiq.media.clips.subprocess.run")
    def test_ffmpeg_failure(self, mock_run):
        mock_run.return_value = Mock(
            returncode=1,
            stderr="FFmpeg error"
        )

        with self.assertRaises(RuntimeError):
            extract_clip(
                self.video_path,
                1.0,
                5.0,
                self.output_path
            )

    @patch("clipiq.media.clips.subprocess.run")
    def test_missing_output_file(self, mock_run):
        mock_run.return_value = Mock(
            returncode=0,
            stderr=""
        )

        with self.assertRaises(RuntimeError):
            extract_clip(
                self.video_path,
                1.0,
                5.0,
                self.output_path
            )


if __name__ == "__main__":
    unittest.main()
