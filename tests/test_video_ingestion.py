import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, Mock

from clipiq.ingestion.video import load_video, release_video


class TestVideoIngestion(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.video_path = self.root / "test.mp4"
        self.video_path.touch()

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("clipiq.ingestion.video.cv2.VideoCapture")
    def test_load_video_metadata(self, mock_capture):
        cap = Mock()
        cap.isOpened.return_value = True

        def get_property(prop):
            values = {
                5: 30.0,
                7: 300,
                3: 1920,
                4: 1080
            }
            return values.get(prop, 0)

        cap.get.side_effect = get_property
        mock_capture.return_value = cap

        result = load_video(self.video_path)

        self.assertEqual(result["fps"], 30.0)
        self.assertEqual(result["frame_count"], 300)
        self.assertEqual(result["width"], 1920)
        self.assertEqual(result["height"], 1080)
        self.assertEqual(result["duration"], 10.0)
        self.assertIs(result["capture"], cap)

    def test_missing_video(self):
        with self.assertRaises(FileNotFoundError):
            load_video(self.root / "missing.mp4")

    @patch("clipiq.ingestion.video.cv2.VideoCapture")
    def test_video_cannot_be_opened(self, mock_capture):
        cap = Mock()
        cap.isOpened.return_value = False
        mock_capture.return_value = cap

        with self.assertRaises(ValueError):
            load_video(self.video_path)

    @patch("clipiq.ingestion.video.cv2.VideoCapture")
    def test_zero_fps(self, mock_capture):
        cap = Mock()
        cap.isOpened.return_value = True

        def get_property(prop):
            values = {
                5: 0,
                7: 300,
                3: 1920,
                4: 1080
            }
            return values.get(prop, 0)

        cap.get.side_effect = get_property
        mock_capture.return_value = cap

        result = load_video(self.video_path)

        self.assertEqual(result["duration"], 0)

    def test_release_video(self):
        cap = Mock()

        release_video({"capture": cap})

        cap.release.assert_called_once()

    def test_release_missing_capture(self):
        release_video({"capture": None})


if __name__ == "__main__":
    unittest.main()
