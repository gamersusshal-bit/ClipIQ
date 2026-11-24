import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from clipiq.boundaries import (
    BoundaryConfig, export_boundary_report, refine_candidates, refine_from_results,
    render_refined_clips, evaluate_boundaries,
)
from clipiq.boundaries.refiner import Candidate, group_overlapping_candidates


class TestBoundaryRefiner(unittest.TestCase):
    def test_empty_candidates(self):
        self.assertEqual(refine_candidates([], [], 10), [])

    def test_missing_duration(self):
        with self.assertRaises(ValueError):
            refine_candidates([], [], 0)

    def test_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate candidate_id"):
            refine_candidates([
                dict(candidate_id=5, start=1, end=2),
                dict(candidate_id=5, start=3, end=4),
            ], [], 10)

    def test_bad_candidate_intervals(self):
        for item in [
            {"start": 3, "end": 2}, {"start": -1, "end": 2},
            {"start": 10, "end": 11}, {"start": 1, "end": float("nan")},
        ]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                refine_candidates([item], [], 10)

    def test_clip_exceeding_video_clamped(self):
        row = refine_candidates([dict(candidate_id=1, start=9, end=13)], [], 10)[0]
        self.assertEqual(row["end"], 10)

    def test_overlap_merge_and_provenance(self):
        candidates = [
            dict(candidate_id=4, start=29.448, end=50.264, ranking_score=.8),
            dict(candidate_id=5, start=47.688, end=56.440, ranking_score=.78),
            dict(candidate_id=6, start=52.520, end=59.768, ranking_score=.82),
        ]
        result = refine_candidates(candidates, [], 150)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["source_candidate_ids"], ["4", "5", "6"])
        self.assertEqual(result[0]["start"], 29.448)
        self.assertEqual(result[0]["end"], 59.768)
        self.assertIn("merged_overlapping_candidates", result[0]["reason_codes"])

    def test_near_but_not_overlapping_remain_separate(self):
        rows = refine_candidates([
            dict(candidate_id=1, start=1, end=3, ranking_score=.9),
            dict(candidate_id=2, start=3.2, end=7, ranking_score=.8),
        ], [], 20)
        self.assertEqual(len(rows), 2)

    def test_chain_merge_has_max_span(self):
        candidates = [Candidate(str(i), float(i * 4), float(i * 4 + 8), 1 - .01 * i)
                      for i in range(20)]
        groups = group_overlapping_candidates(candidates, BoundaryConfig(max_cluster_span_s=24))
        self.assertGreater(len(groups), 1)
        for group in groups:
            self.assertLessEqual(max(c.end for c in group) - min(c.start for c in group), 24)

    def test_speech_cut_inside_segment_extends(self):
        out = refine_candidates(
            [dict(candidate_id=8, start=5, end=11, ranking_score=.7)],
            [dict(start=8, end=12.4, text="The grenade is right there.")], 20)
        self.assertAlmostEqual(out[0]["end"], 12.55)
        self.assertIn("completed_cut_speech_segment", out[0]["reason_codes"])

    def test_sentence_continues_into_next_whisper_segment(self):
        out = refine_candidates(
            [dict(candidate_id=8, start=5, end=10.2)],
            [dict(start=8, end=11, text="When it happened"),
             dict(start=11.1, end=13, text="I was ready.")], 20)
        self.assertAlmostEqual(out[0]["end"], 13.15)
        self.assertIn("followed_unfinished_utterance", out[0]["reason_codes"])

    def test_speech_pause_stops_extension(self):
        out = refine_candidates(
            [dict(candidate_id=8, start=5, end=10.2)],
            [dict(start=8, end=11, text="When it happened"),
             dict(start=14, end=16, text="Different topic.")], 20)
        self.assertAlmostEqual(out[0]["end"], 11.15)

    def test_speech_start_aligned_when_cut_mid_word(self):
        out = refine_candidates(
            [dict(candidate_id=8, start=10.0, end=13)],
            [dict(start=8.5, end=11, text="The moment starts."),
             dict(start=12, end=13, text="Finish.")], 20)
        self.assertAlmostEqual(out[0]["start"], 8.35)
        self.assertIn("aligned_start_to_speech", out[0]["reason_codes"])

    def test_unchanged_at_natural_end(self):
        out = refine_candidates(
            [dict(candidate_id=8, start=8, end=13.2)],
            [dict(start=8.1, end=13, text="And that's it!")], 20)
        self.assertEqual(out[0]["end"], 13.2)

    def test_duplicate_proposal_suppression_preserves_source_ids(self):
        # Distinct original intervals become essentially identical proposals
        # after their cuts are aligned to the same speech span.
        out = refine_candidates([
            dict(candidate_id=1, start=.2, end=1.1, ranking_score=.8),
            dict(candidate_id=2, start=.9, end=1.8, ranking_score=.75),
            dict(candidate_id=3, start=3.5, end=4.2, ranking_score=.6),
        ], [{"start": 0, "end": 2, "text": "Hello!"}], 5)
        self.assertEqual(len(out), 2)
        self.assertEqual([x["clip_id"] for x in out], ["refined_001", "refined_002"])
        self.assertEqual(set(out[0]["source_candidate_ids"]), {"1", "2"})

    def test_contained_different_length_clips_not_blindly_dropped(self):
        # A brief distinct event within a longer clip can be useful.
        out = refine_candidates([
            dict(candidate_id=1, start=3, end=5, ranking_score=.9),
            dict(candidate_id=2, start=0, end=18, ranking_score=.8),
        ], [], 30, BoundaryConfig(overlap_threshold=.7))
        self.assertEqual(len(out), 2)

    def test_no_transcript_needs_review(self):
        out = refine_candidates([dict(candidate_id=1, start=5, end=9)], [], 20)
        self.assertTrue(out[0]["review_required"])
        self.assertIn("no_transcript", out[0]["reason_codes"])

    def test_speech_outside_candidate(self):
        out = refine_candidates([dict(candidate_id=1, start=5, end=9)],
                                [{"start": 12, "end": 15, "text": "hello"}], 20)
        self.assertIn("no_speech_near_candidate", out[0]["reason_codes"])

    def test_max_extension_budget(self):
        config = BoundaryConfig(end_lookahead_s=1)
        out = refine_candidates([dict(candidate_id=1, start=5, end=9)],
                                [{"start": 8, "end": 15, "text": "hello"}], 20, config)
        self.assertEqual(out[0]["end"], 10)
        self.assertIn("lookahead_cap_reached", out[0]["reason_codes"])

    def test_do_not_hardcut_long_speech(self):
        config = BoundaryConfig(max_clip_s=10, end_lookahead_s=15)
        out = refine_candidates([dict(candidate_id=1, start=5, end=14)],
                                [{"start": 12, "end": 22, "text": "hello"}], 30, config)
        self.assertEqual(out[0]["end"], 14)
        self.assertIn("extension_rejected_duration_cap", out[0]["reason_codes"])

    def test_existing_long_cluster_preserved_but_flagged(self):
        config = BoundaryConfig(max_clip_s=10)
        out = refine_candidates([dict(candidate_id=1, start=5, end=20)], [], 30, config)
        self.assertEqual((out[0]["start"], out[0]["end"]), (5, 20))
        self.assertIn("already_exceeds_duration_cap", out[0]["reason_codes"])

    def test_input_transcription_dict_from_clipiq_results(self):
        results = {
            "video_duration": 30,
            "multimodal_activity": {"ranked": [{"candidate_id": 2, "start": 5, "end": 10}]},
            "transcription": {"segments": [{"start": 8, "end": 12, "text": "Hi!"}]},
        }
        self.assertGreater(refine_from_results(results)[0]["end"], 10)

    def test_strict_config_validation(self):
        with self.assertRaises(ValueError):
            BoundaryConfig(overlap_threshold=1.1)
        with self.assertRaises(ValueError):
            BoundaryConfig(max_clip_s=0)
        with self.assertRaises(ValueError):
            BoundaryConfig(start_lookback_s=-1)

    def test_reports_create_files_without_changing_data(self):
        rows = refine_candidates([dict(candidate_id=1, start=1, end=2)], [], 3)
        with tempfile.TemporaryDirectory() as folder:
            json_file, csv_file = export_boundary_report(rows, folder)
            self.assertTrue(json_file.exists())
            self.assertTrue(csv_file.exists())
            self.assertEqual(json.loads(json_file.read_text())[0]["clip_id"], "refined_001")
            self.assertIn("source_candidate_ids", csv_file.read_text())

    def test_boundary_evaluation_matches_merged_sources(self):
        proposals = [dict(clip_id="refined_001", start=50, end=100,
                          source_candidate_ids=["4", "5", "6"])]
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            annotations = Path(folder) / "human.csv"
            annotations.write_text(
                "video_id,candidate_id,review_start,review_end\n"
                "airsoft,6,,125.768\n"
                "airsoft,5,47.5,\n", encoding="utf-8")
            report = evaluate_boundaries(proposals, annotations, video_id="airsoft")
            self.assertEqual(report["end_error_count"], 1)
            self.assertEqual(report["start_error_count"], 1)
            self.assertEqual(report["mean_end_abs_error_s"], 25.768)
            self.assertEqual(report["mean_start_abs_error_s"], 2.5)

    def test_no_error_ground_truth(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            annotations = Path(folder) / "human.csv"
            annotations.write_text(
                "video_id,candidate_id,review_start,review_end\n"
                "airsoft,6,,\n", encoding="utf-8")
            report = evaluate_boundaries([], annotations, video_id="airsoft")
            self.assertEqual(report["end_error_count"], 0)
            self.assertIsNone(report["mean_end_abs_error_s"])

    def test_render_requires_source_video(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                render_refined_clips("missing.mp4", [], folder)

    def test_different_highlights_remain_distinct(self):
        rows = refine_candidates([
            dict(candidate_id=1, start=10, end=15, ranking_score=.9),
            dict(candidate_id=2, start=60, end=66, ranking_score=.8),
        ], [], 80)
        self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
