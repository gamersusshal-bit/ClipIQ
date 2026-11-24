import unittest
import pandas as pd

from clipiq.ranking.scoring import rank_candidates


class TestCandidateRanking(unittest.TestCase):

    def setUp(self):
        self.features = pd.DataFrame({
            "candidate_id": [0, 1, 2],
            "avg_audio_energy": [0.2, 0.5, 0.8],
            "max_audio_energy": [0.3, 0.6, 0.9],
            "avg_visual_activity": [0.1, 0.4, 0.7],
            "max_visual_activity": [0.2, 0.5, 0.8],
            "audio_event_count": [1, 3, 5]
        })

    def test_ranking_returns_dataframe(self):
        ranked = rank_candidates(self.features)

        self.assertIsInstance(ranked, pd.DataFrame)

    def test_ranking_preserves_candidates(self):
        ranked = rank_candidates(self.features)

        self.assertEqual(len(ranked), len(self.features))

        self.assertEqual(
            set(ranked["candidate_id"]),
            set(self.features["candidate_id"])
        )

    def test_ranking_does_not_modify_input(self):
        original = self.features.copy(deep=True)

        rank_candidates(self.features)

        pd.testing.assert_frame_equal(self.features, original)


    def test_ranking_rejects_missing_feature(self):
        incomplete = self.features.drop(columns=["avg_audio_energy"])

        with self.assertRaisesRegex(
            ValueError,
            "Missing ranking feature"
        ):
            rank_candidates(incomplete)


    def test_ranking_rejects_missing_feature(self):
        incomplete = self.features.drop(columns=["avg_audio_energy"])

        with self.assertRaisesRegex(
            ValueError,
            "Missing ranking feature"
        ):
            rank_candidates(incomplete)


if __name__ == "__main__":
    unittest.main()
