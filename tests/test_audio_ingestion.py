import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, Mock

from clipiq.ingestion.audio import extract_audio


class TestAudioIngestion(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.video_path = self.root / "test.mp4"
        self.video_path.touch()

        self.output_path = self.root / "audio" / "test.wav"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_missing_video(self):
        with self.assertRaises(FileNotFoundError):
            extract_audio(
                self.root / "missing.mp4",
                self.output_path
            )

    @patch("clipiq.ingestion.audio.subprocess.run")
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

        result = extract_audio(
            self.video_path,
            self.output_path,
            sample_rate=16000
        )

        self.assertEqual(result, self.output_path)
        self.assertTrue(self.output_path.exists())

        command = mock_run.call_args.args[0]

        self.assertIn("-vn", command)
        self.assertIn("-ac", command)
        self.assertIn("1", command)
        self.assertIn("-ar", command)
        self.assertIn("16000", command)

    @patch("clipiq.ingestion.audio.subprocess.run")
    def test_ffmpeg_failure(self, mock_run):
        mock_run.return_value = Mock(
            returncode=1,
            stderr="FFmpeg error"
        )

        with self.assertRaises(RuntimeError):
            extract_audio(
                self.video_path,
                self.output_path
            )

    @patch("clipiq.ingestion.audio.subprocess.run")
    def test_missing_output_file(self, mock_run):
        mock_run.return_value = Mock(
            returncode=0,
            stderr=""
        )

        with self.assertRaises(RuntimeError):
            extract_audio(
                self.video_path,
                self.output_path
            )


if __name__ == "__main__":
    unittest.main()
