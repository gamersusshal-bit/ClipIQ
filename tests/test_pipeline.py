import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from clipiq.pipeline import process_video


class TestVideoPipeline(unittest.TestCase):

    @patch("clipiq.pipeline.load_video")
    def test_missing_video(self, mock_load_video):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = Path(temp_dir) / "missing.mp4"

            with self.assertRaises(FileNotFoundError):
                process_video(missing_path, Path(temp_dir) / "output")

            mock_load_video.assert_not_called()

    @patch("clipiq.pipeline.rank_candidates")
    @patch("clipiq.pipeline.extract_candidate_features")
    @patch("clipiq.pipeline.consolidate_candidates")
    @patch("clipiq.pipeline.generate_activity_candidates")
    @patch("clipiq.pipeline.generate_audio_speech_candidates")
    @patch("clipiq.pipeline.group_audio_peaks")
    @patch("clipiq.pipeline.detect_audio_peaks")
    @patch("clipiq.pipeline.analyze_visuals")
    @patch("clipiq.pipeline.analyze_audio")
    @patch("clipiq.pipeline.transcribe_audio")
    @patch("clipiq.pipeline.extract_audio")
    @patch("clipiq.pipeline.release_video")
    @patch("clipiq.pipeline.load_video")
    def test_successful_pipeline(
        self,
        mock_load_video,
        mock_release_video,
        mock_extract_audio,
        mock_transcribe,
        mock_analyze_audio,
        mock_analyze_visuals,
        mock_detect_peaks,
        mock_group_peaks,
        mock_generate_audio_candidates,
        mock_generate_activity,
        mock_consolidate,
        mock_extract_features,
        mock_rank
    ):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "video.mp4"
            video_path.touch()

            mock_load_video.return_value = {"duration": 120}
            mock_transcribe.return_value = {
                "segments": [
                    {"start": 1, "end": 3, "text": "Wow!"}
                ]
            }

            mock_analyze_audio.return_value = {"rms": [0.5]}
            mock_analyze_visuals.return_value = {"visual_activity": [0.8]}
            mock_detect_peaks.return_value = [{"start": 1, "end": 2}]
            mock_group_peaks.return_value = [{"start": 1, "end": 2}]

            mock_generate_audio_candidates.return_value = [
                {"candidate_id": "audio_1"}
            ]
            mock_generate_activity.return_value = [
                {"candidate_id": "activity_1"}
            ]

            mock_consolidate.side_effect = lambda candidates: candidates

            mock_extract_features.return_value = pd.DataFrame(
                {"score": [0.8]}
            )
            mock_rank.return_value = pd.DataFrame(
                {"candidate_id": ["candidate_1"], "score": [0.8]}
            )

            result = process_video(
                video_path,
                Path(temp_dir) / "output"
            )

            self.assertEqual(result["video_duration"], 120)
            self.assertEqual(
                result["transcription"]["segments"][0]["text"],
                "Wow!"
            )
            self.assertEqual(len(result["speech_blocks"]), 1)

            self.assertIn("audio_speech", result)
            self.assertIn("multimodal_activity", result)

            self.assertEqual(
                result["audio_speech"]["ranked"]["score"].iloc[0],
                0.8
            )
            self.assertEqual(
                result["multimodal_activity"]["ranked"]["score"].iloc[0],
                0.8
            )

            mock_release_video.assert_called_once()
            self.assertEqual(mock_consolidate.call_count, 2)
            self.assertEqual(mock_extract_features.call_count, 2)
            self.assertEqual(mock_rank.call_count, 2)

    @patch("clipiq.pipeline.release_video")
    @patch("clipiq.pipeline.load_video")
    def test_video_released_when_duration_missing(
        self,
        mock_load_video,
        mock_release_video
    ):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "video.mp4"
            video_path.touch()

            mock_load_video.return_value = {}

            with self.assertRaises(KeyError):
                process_video(video_path, Path(temp_dir) / "output")

            mock_release_video.assert_called_once_with({})


if __name__ == "__main__":
    unittest.main()

