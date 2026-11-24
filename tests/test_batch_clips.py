import unittest
from unittest.mock import patch

import pandas as pd

from clipiq.media.batch_clips import export_top_clips


class TestBatchClipExport(unittest.TestCase):

    def setUp(self):
        self.candidates = pd.DataFrame([
            {"candidate_id": 0, "start": 1.0, "end": 5.0, "score": 0.9},
            {"candidate_id": 1, "start": 6.0, "end": 10.0, "score": 0.8},
            {"candidate_id": 2, "start": 11.0, "end": 15.0, "score": 0.7}
        ])

    @patch("clipiq.media.batch_clips.extract_clip")
    def test_exports_top_k_candidates(self, mock_extract):
        result = export_top_clips(
            "test_video.mp4",
            self.candidates,
            "test_output",
            top_k=2
        )

        self.assertEqual(mock_extract.call_count, 2)
        self.assertEqual(len(result), 2)

        self.assertEqual(
            mock_extract.call_args_list[0].kwargs["start"],
            1.0
        )

        self.assertEqual(
            mock_extract.call_args_list[1].kwargs["start"],
            6.0
        )

    @patch("clipiq.media.batch_clips.extract_clip")
    def test_empty_candidates(self, mock_extract):
        result = export_top_clips(
            "test_video.mp4",
            pd.DataFrame(),
            "test_output"
        )

        self.assertEqual(result, [])
        mock_extract.assert_not_called()

    @patch("clipiq.media.batch_clips.extract_clip")
    def test_invalid_top_k(self, mock_extract):
        with self.assertRaises(ValueError):
            export_top_clips(
                "test_video.mp4",
                self.candidates,
                "test_output",
                top_k=0
            )

        mock_extract.assert_not_called()

    @patch("clipiq.media.batch_clips.extract_clip")
    def test_missing_required_columns(self, mock_extract):
        invalid_candidates = pd.DataFrame([
            {"candidate_id": 0, "start": 1.0}
        ])

        with self.assertRaises(ValueError):
            export_top_clips(
                "test_video.mp4",
                invalid_candidates,
                "test_output"
            )

        mock_extract.assert_not_called()


if __name__ == "__main__":
    unittest.main()
