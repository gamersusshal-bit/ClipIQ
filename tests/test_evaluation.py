import unittest
import tempfile
from pathlib import Path

import pandas as pd

from clipiq.evaluation.annotations import (
    annotate_candidate,
    save_annotations,
    load_annotations
)

from clipiq.evaluation.metrics import (
    evaluate_candidate_detection,
    evaluate_candidate_ranking,
    precision_at_k
)

from clipiq.evaluation.summary import build_evaluation_summary

from clipiq.evaluation.comparison import compare_strategies


class TestEvaluation(unittest.TestCase):

    def test_annotation_creation(self):
        annotation = annotate_candidate(
            candidate_id=1,
            label="highlight",
            notes="Strong moment"
        )

        self.assertEqual(annotation["candidate_id"], 1)
        self.assertEqual(annotation["label"], "highlight")

    def test_annotation_creation_rejects_invalid_label(self):
        with self.assertRaisesRegex(ValueError, "Invalid candidate label"):
            annotate_candidate(
                candidate_id=1,
                label="maybe"
            )

    def test_load_annotations_missing_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "missing.json"

            with self.assertRaisesRegex(FileNotFoundError, "Annotation file not found"):
                load_annotations(path)

    def test_annotation_save_and_load(self):
        annotations = [
            annotate_candidate(1, "highlight"),
            annotate_candidate(2, "not_highlight")
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "annotations.json"

            save_annotations(annotations, path)
            loaded = load_annotations(path)

        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]["label"], "highlight")

    def test_detection_metrics(self):
        y_true = [1, 1, 0, 0]
        y_pred = [1, 0, 0, 0]

        results = evaluate_candidate_detection(y_true, y_pred)

        self.assertAlmostEqual(results["precision"], 1.0)
        self.assertAlmostEqual(results["recall"], 0.5)
        self.assertAlmostEqual(results["f1_score"], 2 / 3)

    def test_ranking_metrics(self):
        y_true = [1, 0, 1, 0]
        scores = [0.9, 0.8, 0.7, 0.1]

        results = evaluate_candidate_ranking(y_true, scores)

        self.assertGreaterEqual(results["average_precision"], 0)
        self.assertLessEqual(results["average_precision"], 1)

    def test_precision_at_k(self):
        y_true = [1, 0, 1, 0]
        scores = [0.9, 0.8, 0.7, 0.1]

        result = precision_at_k(y_true, scores, k=2)

        self.assertAlmostEqual(result, 0.5)

    def test_evaluation_summary(self):
        annotations = [
            {"candidate_id": 1, "label": "highlight"},
            {"candidate_id": 2, "label": "not_highlight"}
        ]

        ranked = pd.DataFrame({
            "candidate_id": [1, 2],
            "duration": [15.0, 20.0],
            "score": [0.9, 0.4]
        })

        summary = build_evaluation_summary(annotations, ranked)

        self.assertEqual(len(summary), 2)
        self.assertEqual(summary["is_highlight"].tolist(), [1, 0])


    def test_summary_rejects_empty_annotations(self):
        ranked = pd.DataFrame({"candidate_id": [1]})

        with self.assertRaisesRegex(ValueError, "No annotations"):
            build_evaluation_summary([], ranked)

    def test_summary_rejects_empty_candidates(self):
        annotations = [{"candidate_id": 1, "label": "highlight"}]

        with self.assertRaisesRegex(ValueError, "No ranked candidates"):
            build_evaluation_summary(annotations, pd.DataFrame())

    def test_summary_requires_annotation_candidate_id(self):
        annotations = [{"label": "highlight"}]
        ranked = pd.DataFrame({"candidate_id": [1]})

        with self.assertRaisesRegex(ValueError, "Annotations must contain candidate_id"):
            build_evaluation_summary(annotations, ranked)

    def test_summary_requires_candidate_candidate_id(self):
        annotations = [{"candidate_id": 1, "label": "highlight"}]
        ranked = pd.DataFrame({"score": [0.9]})

        with self.assertRaisesRegex(ValueError, "Ranked candidates must contain candidate_id"):
            build_evaluation_summary(annotations, ranked)

    def test_summary_requires_annotation_label(self):
        annotations = [{"candidate_id": 1}]
        ranked = pd.DataFrame({"candidate_id": [1]})

        with self.assertRaisesRegex(ValueError, "Annotations must contain label"):
            build_evaluation_summary(annotations, ranked)

    def test_summary_classifies_strong_highlights(self):
        annotations = [
            {"candidate_id": 1, "label": "strong_highlight"},
            {"candidate_id": 2, "label": "not_highlight"}
        ]
        ranked = pd.DataFrame({
            "candidate_id": [1, 2],
            "score": [0.9, 0.4]
        })

        summary = build_evaluation_summary(annotations, ranked)

        self.assertEqual(summary["is_highlight"].tolist(), [1, 0])


    def test_strategy_comparison_rejects_invalid_top_k(self):
        empty = pd.DataFrame()

        with self.assertRaisesRegex(ValueError, "top_k must be greater than zero"):
            compare_strategies(empty, empty, top_k=0)

        with self.assertRaisesRegex(ValueError, "top_k must be greater than zero"):
            compare_strategies(empty, empty, top_k=-1)

    def test_strategy_comparison_handles_empty_candidates(self):
        audio = pd.DataFrame()
        activity = None

        results = compare_strategies(audio, activity)

        self.assertEqual(results["audio_speech"]["candidate_count"], 0)
        self.assertEqual(results["multimodal_activity"]["candidate_count"], 0)
        self.assertEqual(results["top_k_overlap"]["shared_count"], 0)

    def test_strategy_comparison_requires_candidate_id(self):
        audio = pd.DataFrame({"duration": [10.0]})
        activity = pd.DataFrame()

        with self.assertRaisesRegex(ValueError, "audio_speech results must contain candidate_id"):
            compare_strategies(audio, activity)

    def test_strategy_comparison_requires_duration(self):
        audio = pd.DataFrame({
            "candidate_id": [1]
        })
        activity = pd.DataFrame()

        with self.assertRaisesRegex(ValueError, "audio_speech results must contain duration"):
            compare_strategies(audio, activity)

    def test_strategy_comparison_limits_top_candidates(self):
        audio = pd.DataFrame({
            "candidate_id": [1, 2, 3],
            "duration": [10.0, 20.0, 30.0]
        })
        activity = pd.DataFrame({
            "candidate_id": [2, 3, 4],
            "duration": [15.0, 25.0, 35.0]
        })

        results = compare_strategies(audio, activity, top_k=2)

        self.assertEqual(results["audio_speech"]["top_candidate_ids"], [1, 2])
        self.assertEqual(results["multimodal_activity"]["top_candidate_ids"], [2, 3])
        self.assertEqual(results["top_k_overlap"]["shared_candidate_ids"], [2])
        self.assertEqual(results["top_k_overlap"]["shared_count"], 1)

    def test_strategy_comparison(self):
        audio = pd.DataFrame({
            "candidate_id": [1, 2],
            "duration": [10.0, 15.0]
        })

        activity = pd.DataFrame({
            "candidate_id": [1, 3],
            "duration": [12.0, 18.0]
        })

        results = compare_strategies(audio, activity, top_k=2)

        self.assertEqual(results["audio_speech"]["candidate_count"], 2)
        self.assertEqual(results["multimodal_activity"]["candidate_count"], 2)
        self.assertEqual(results["top_k_overlap"]["shared_count"], 1)


    def test_detection_metrics_with_no_positive_predictions(self):
        y_true = [1, 1, 0, 0]
        y_pred = [0, 0, 0, 0]

        results = evaluate_candidate_detection(y_true, y_pred)

        self.assertEqual(results["precision"], 0.0)
        self.assertEqual(results["recall"], 0.0)
        self.assertEqual(results["f1_score"], 0.0)

    def test_ranking_metrics_rejects_single_class(self):
        y_true = [1, 1, 1]
        ranking_scores = [0.9, 0.8, 0.7]

        with self.assertRaisesRegex(ValueError, "both positive and negative labels"):
            evaluate_candidate_ranking(y_true, ranking_scores)

    def test_precision_at_k_with_empty_input(self):
        results = precision_at_k([], [], k=5)

        self.assertEqual(results, 0.0)


    def test_precision_at_k_rejects_invalid_k(self):
        y_true = [1, 0, 1]
        ranking_scores = [0.9, 0.8, 0.7]

        with self.assertRaisesRegex(ValueError, "k must be greater than zero"):
            precision_at_k(y_true, ranking_scores, k=0)

        with self.assertRaisesRegex(ValueError, "k must be greater than zero"):
            precision_at_k(y_true, ranking_scores, k=-1)


if __name__ == "__main__":
    unittest.main()
