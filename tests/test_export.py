import json
import unittest
import tempfile
from pathlib import Path

import pandas as pd

from clipiq.evaluation.export import export_pipeline_results


class TestPipelineExport(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)

        self.results = {
            "video_path": "data/raw/test_video.mp4",
            "video_duration": 60.0,
            "audio_path": "data/processed/test_audio.wav",
            "transcription": {"text": "Test transcription"},
            "speech_blocks": [{"start": 1.0, "end": 3.0}],
            "audio_events": [{"start": 2.0, "end": 4.0}],
        }

        for strategy in ["audio_speech", "multimodal_activity"]:
            self.results[strategy] = {
                "candidates": [
                    {
                        "candidate_id": 0,
                        "start": 1.0,
                        "end": 5.0,
                        "speech": "Test moment"
                    }
                ],
                "features": pd.DataFrame([
                    {"candidate_id": 0, "avg_audio_energy": 0.5}
                ]),
                "ranked": pd.DataFrame([
                    {"candidate_id": 0, "score": 0.9}
                ])
            }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_export_creates_expected_files(self):
        export_pipeline_results(self.results, self.output_dir)

        expected_files = [
            "transcription.json",
            "speech_blocks.json",
            "audio_events.json",
            "run_metadata.json",
            "audio_speech/candidates.json",
            "audio_speech/features.csv",
            "audio_speech/ranked_candidates.csv",
            "multimodal_activity/candidates.json",
            "multimodal_activity/features.csv",
            "multimodal_activity/ranked_candidates.csv"
        ]

        for filename in expected_files:
            self.assertTrue((self.output_dir / filename).exists())

    def test_exported_json_content(self):
        export_pipeline_results(self.results, self.output_dir)

        with open(self.output_dir / "transcription.json") as file:
            transcription = json.load(file)

        self.assertEqual(
            transcription["text"],
            "Test transcription"
        )

    def test_exported_csv_content(self):
        export_pipeline_results(self.results, self.output_dir)

        csv_path = (
            self.output_dir
            / "audio_speech"
            / "ranked_candidates.csv"
        )

        exported = pd.read_csv(csv_path)

        self.assertEqual(len(exported), 1)
        self.assertEqual(exported.iloc[0]["candidate_id"], 0)
        self.assertAlmostEqual(exported.iloc[0]["score"], 0.9)

    def test_export_returns_correct_metadata(self):
        metadata = export_pipeline_results(
            self.results,
            self.output_dir
        )

        self.assertEqual(metadata["video_duration"], 60.0)
        self.assertEqual(metadata["audio_event_count"], 1)
        self.assertEqual(metadata["speech_block_count"], 1)
        self.assertEqual(metadata["audio_speech_candidate_count"], 1)
        self.assertEqual(metadata["multimodal_activity_candidate_count"], 1)


if __name__ == "__main__":
    unittest.main()
