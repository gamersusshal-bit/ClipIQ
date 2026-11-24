import unittest

from clipiq.analysis.speech import (
    group_speech_segments,
    score_speech_block
)


class TestSpeechAnalysis(unittest.TestCase):

    def test_group_empty_segments(self):
        self.assertEqual(group_speech_segments([]), [])

    def test_group_segments_within_max_gap(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "Hello"},
            {"start": 2.0, "end": 3.0, "text": "world"}
        ]

        result = group_speech_segments(segments)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["start"], 0.0)
        self.assertEqual(result[0]["end"], 3.0)
        self.assertEqual(result[0]["text"], "Hello world")

    def test_group_segments_beyond_max_gap(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "Hello"},
            {"start": 4.0, "end": 5.0, "text": "World"}
        ]

        result = group_speech_segments(segments)

        self.assertEqual(len(result), 2)

    def test_group_segments_at_max_gap_boundary(self):
        segments = [
            {"start": 0.0, "end": 1.0, "text": "First"},
            {"start": 3.0, "end": 4.0, "text": "Second"}
        ]

        result = group_speech_segments(segments, max_gap=2.0)

        self.assertEqual(len(result), 1)

    def test_score_speech_block_detects_cues(self):
        result = score_speech_block(
            "Wow! What a move. Here we go!"
        )

        self.assertEqual(result["excitement"], 1)
        self.assertEqual(result["reaction"], 1)
        self.assertEqual(result["anticipation"], 1)
        self.assertEqual(result["payoff"], 1)
        self.assertEqual(result["total"], 4)

    def test_score_speech_block_is_case_insensitive(self):
        result = score_speech_block("WOW! AMAZING!")

        self.assertEqual(result["excitement"], 2)

    def test_score_speech_block_counts_repeated_cues(self):
        result = score_speech_block("Wow! Wow! Wow!")

        self.assertEqual(result["excitement"], 3)
        self.assertEqual(result["total"], 3)

    def test_score_speech_block_ignores_partial_word_matches(self):
        result = score_speech_block("somewhat amazingness")

        self.assertEqual(result["excitement"], 0)
        self.assertEqual(result["total"], 0)


if __name__ == "__main__":
    unittest.main()
