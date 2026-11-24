import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import sys

from clipiq.cli import main


class TestCLI(unittest.TestCase):

    @patch("clipiq.cli.run_clipiq")
    def test_cli_with_default_arguments(self, mock_run):
        mock_run.return_value = {
            "output_dir": "output",
            "exported_clips": {
                "audio_speech": ["clip1.mp4"],
                "multimodal_activity": ["clip2.mp4", "clip3.mp4"]
            }
        }

        with patch.object(sys, "argv", ["clipiq", "video.mp4"]):
            output = StringIO()

            with redirect_stdout(output):
                main()

        mock_run.assert_called_once_with(
            video_path="video.mp4",
            output_dir="data/processed/clipiq_run",
            model_name=None,
            top_k=5
        )

        printed = output.getvalue()

        self.assertIn("ClipIQ processing completed.", printed)
        self.assertIn("Output directory: output", printed)
        self.assertIn("audio_speech: 1 clips exported", printed)
        self.assertIn("multimodal_activity: 2 clips exported", printed)

    @patch("clipiq.cli.run_clipiq")
    def test_cli_with_custom_arguments(self, mock_run):
        mock_run.return_value = {
            "output_dir": "custom_output",
            "exported_clips": {}
        }

        with patch.object(
            sys,
            "argv",
            [
                "clipiq",
                "video.mp4",
                "--output", "custom_output",
                "--top-k", "3",
                "--model", "base"
            ]
        ):
            with redirect_stdout(StringIO()):
                main()

        mock_run.assert_called_once_with(
            video_path="video.mp4",
            output_dir="custom_output",
            model_name="base",
            top_k=3
        )

    def test_cli_rejects_zero_top_k(self):
        with patch.object(
            sys,
            "argv",
            ["clipiq", "video.mp4", "--top-k", "0"]
        ):
            with self.assertRaises(SystemExit) as context:
                main()

        self.assertEqual(context.exception.code, 2)

    def test_cli_rejects_negative_top_k(self):
        with patch.object(
            sys,
            "argv",
            ["clipiq", "video.mp4", "--top-k", "-2"]
        ):
            with self.assertRaises(SystemExit) as context:
                main()

        self.assertEqual(context.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
