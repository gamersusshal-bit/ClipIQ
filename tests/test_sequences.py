import unittest

from clipiq.sequences.detection import (
    find_anticipation_payoff_pairs,
    find_extended_sequences
)


class TestSequenceDetection(unittest.TestCase):

    def test_anticipation_followed_by_payoff(self):
        blocks = [
            {
                "start": 10.0,
                "end": 15.0,
                "anticipation": 2,
                "excitement": 0,
                "payoff": 0
            },
            {
                "start": 18.0,
                "end": 23.0,
                "anticipation": 0,
                "excitement": 3,
                "payoff": 1
            }
        ]

        pairs = find_anticipation_payoff_pairs(blocks)

        self.assertEqual(len(pairs), 1)

    def test_no_payoff_returns_no_pairs(self):
        blocks = [
            {
                "start": 10.0,
                "end": 15.0,
                "anticipation": 2,
                "excitement": 0,
                "payoff": 0
            },
            {
                "start": 18.0,
                "end": 23.0,
                "anticipation": 0,
                "excitement": 0,
                "payoff": 0
            }
        ]

        pairs = find_anticipation_payoff_pairs(blocks)

        self.assertEqual(len(pairs), 0)

    def test_extended_sequence(self):
        blocks = [
            {
                "start": 10.0,
                "end": 15.0,
                "category": "anticipation"
            },
            {
                "start": 25.0,
                "end": 30.0,
                "category": "action"
            }
        ]

        sequences = find_extended_sequences(blocks)

        self.assertEqual(len(sequences), 1)

    def test_empty_input(self):
        self.assertEqual(find_anticipation_payoff_pairs([]), [])
        self.assertEqual(find_extended_sequences([]), [])


    def test_extended_sequence_skips_negative_gap(self):
        blocks = [
            {"start": 10, "end": 20, "category": "anticipation"},
            {"start": 15, "end": 25, "category": "action"}
        ]

        self.assertEqual(find_extended_sequences(blocks), [])

    def test_extended_sequence_skips_unrelated_category(self):
        blocks = [
            {"start": 10, "end": 15, "category": "anticipation"},
            {"start": 20, "end": 25, "category": "commentary"}
        ]

        self.assertEqual(find_extended_sequences(blocks), [])

    def test_extended_sequence_stops_after_max_gap(self):
        blocks = [
            {"start": 10, "end": 15, "category": "anticipation"},
            {"start": 80, "end": 85, "category": "action"}
        ]

        self.assertEqual(find_extended_sequences(blocks, max_gap=60), [])


if __name__ == "__main__":
    unittest.main()
