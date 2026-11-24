import unittest
from unittest.mock import patch, MagicMock
import numpy as np

from clipiq.features.visual_features import (
    analyze_visuals,
    get_visual_activity_for_block
)


class TestVisualFeatures(unittest.TestCase):

    @patch("clipiq.features.visual_features.cv2.VideoCapture")
    def test_video_cannot_be_opened(self, mock_capture):
        cap = MagicMock()
        cap.isOpened.return_value = False
        mock_capture.return_value = cap

        with self.assertRaises(ValueError):
            analyze_visuals("missing.mp4")

    @patch("clipiq.features.visual_features.cv2")
    def test_successful_visual_analysis(self, mock_cv2):
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.side_effect = [2.0, 4.0]

        frames = [
            np.zeros((180, 320, 3), dtype=np.uint8),
            np.zeros((180, 320, 3), dtype=np.uint8),
            np.full((180, 320, 3), 255, dtype=np.uint8),
            np.full((180, 320, 3), 255, dtype=np.uint8),
            None
        ]

        cap.read.side_effect = [
            (True, frame) if frame is not None else (False, None)
            for frame in frames
        ]

        mock_cv2.VideoCapture.return_value = cap
        mock_cv2.COLOR_BGR2GRAY = 1

        mock_cv2.cvtColor.side_effect = lambda frame, code: frame[:, :, 0]
        mock_cv2.resize.side_effect = lambda frame, size: frame
        mock_cv2.absdiff.side_effect = lambda a, b: np.abs(
            a.astype(float) - b.astype(float)
        )

        result = analyze_visuals("test.mp4", sample_interval=1)

        self.assertEqual(result["visual_frames_analyzed"], 1)
        self.assertAlmostEqual(
            result["average_visual_difference"], 255.0
        )
        self.assertAlmostEqual(
            result["maximum_visual_difference"], 255.0
        )
        self.assertEqual(result["duration_analyzed"], 2.0)
        self.assertEqual(len(result["times"]), 1)
        cap.release.assert_called_once()

    @patch("clipiq.features.visual_features.cv2.VideoCapture")
    def test_insufficient_frames(self, mock_capture):
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.side_effect = [30.0, 30.0]
        cap.read.return_value = (False, None)
        mock_capture.return_value = cap

        with self.assertRaisesRegex(
            ValueError,
            "Not enough frames"
        ):
            analyze_visuals("short.mp4")

        cap.release.assert_called_once()

    @patch("clipiq.features.visual_features.cv2.VideoCapture")
    def test_zero_fps(self, mock_capture):
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.side_effect = [0.0, 10.0]
        cap.read.return_value = (False, None)
        mock_capture.return_value = cap

        with self.assertRaisesRegex(
            ValueError,
            "Not enough frames"
        ):
            analyze_visuals("zero_fps.mp4")

        cap.release.assert_called_once()

    def test_get_visual_activity_for_block(self):
        features = {
            "times": np.array([0.0, 1.0, 2.0, 3.0]),
            "visual_activity": np.array([10.0, 20.0, 30.0, 40.0])
        }

        result = get_visual_activity_for_block(
            features,
            start=1.0,
            end=2.0
        )

        self.assertEqual(result["average_visual_activity"], 25.0)
        self.assertEqual(result["maximum_visual_activity"], 30.0)

    def test_get_visual_activity_for_empty_block(self):
        features = {
            "times": np.array([0.0, 1.0]),
            "visual_activity": np.array([10.0, 20.0])
        }

        result = get_visual_activity_for_block(
            features,
            start=5.0,
            end=6.0
        )

        self.assertEqual(result["average_visual_activity"], 0.0)
        self.assertEqual(result["maximum_visual_activity"], 0.0)


if __name__ == "__main__":
    unittest.main()
