import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from clipiq.workflow import run_clipiq


class TestClipIQWorkflow(unittest.TestCase):

    def setUp(self):
        self.results = {
            "audio_speech": {
                "ranked": pd.DataFrame({"score": [0.9]})
            },
            "multimodal_activity": {
                "ranked": pd.DataFrame({"score": [0.8]})
            }
        }

    @patch("clipiq.workflow.export_top_clips")
    @patch("clipiq.workflow.export_pipeline_results")
    @patch("clipiq.workflow.process_video")
    def test_workflow_without_model_name(
        self,
        mock_process,
        mock_export_results,
        mock_export_clips
    ):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "video.mp4"
            video_path.touch()

            output_dir = Path(temp_dir) / "output"

            mock_process.return_value = self.results
            mock_export_results.return_value = {"status": "success"}
            mock_export_clips.side_effect = [
                ["audio_clip.mp4"],
                ["activity_clip.mp4"]
            ]

            result = run_clipiq(video_path, output_dir)

            mock_process.assert_called_once_with(
                video_path=video_path,
                output_dir=output_dir / "analysis"
            )

            self.assertTrue((output_dir / "analysis").exists())
            self.assertTrue((output_dir / "results").exists())
            self.assertTrue((output_dir / "clips").exists())

            self.assertEqual(result["metadata"], {"status": "success"})
            self.assertEqual(result["results"], self.results)
            self.assertEqual(
                result["exported_clips"]["audio_speech"],
                ["audio_clip.mp4"]
            )
            self.assertEqual(
                result["exported_clips"]["multimodal_activity"],
                ["activity_clip.mp4"]
            )
            self.assertEqual(result["output_dir"], str(output_dir))

            self.assertEqual(mock_export_clips.call_count, 2)

    @patch("clipiq.workflow.export_top_clips")
    @patch("clipiq.workflow.export_pipeline_results")
    @patch("clipiq.workflow.process_video")
    def test_workflow_with_model_name(
        self,
        mock_process,
        mock_export_results,
        mock_export_clips
    ):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "video.mp4"
            video_path.touch()

            output_dir = Path(temp_dir) / "output"

            mock_process.return_value = self.results
            mock_export_results.return_value = {}
            mock_export_clips.return_value = []

            run_clipiq(
                video_path,
                output_dir,
                model_name="base",
                top_k=3
            )

            mock_process.assert_called_once_with(
                video_path=video_path,
                output_dir=output_dir / "analysis",
                model_name="base"
            )

            self.assertEqual(mock_export_clips.call_count, 2)

            for call in mock_export_clips.call_args_list:
                self.assertEqual(call.kwargs["top_k"], 3)


if __name__ == "__main__":
    unittest.main()
