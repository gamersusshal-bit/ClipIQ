import unittest

import numpy as np
import pandas as pd

from clipiq.candidates.audio_speech import (
    detect_audio_peaks,
    filter_audio_peaks,
    group_audio_peaks,
    generate_audio_speech_candidates
)

from clipiq.candidates.activity import (
    percentile_normalize,
    build_activity_timeline,
    detect_activity_windows
)

from clipiq.candidates.activity_pipeline import (
    generate_activity_candidates
)

from clipiq.candidates.consolidation import (
    consolidate_candidates
)

from clipiq.candidates.features import (
    extract_candidate_features
)


class TestAudioSpeechCandidates(unittest.TestCase):

    def test_detect_audio_peaks(self):
        features = {
            "rms": np.array([1.0, 2.0, 3.0, 4.0]),
            "times": np.array([0.0, 1.0, 2.0, 3.0])
        }

        peaks = detect_audio_peaks(features, percentile=50)

        self.assertEqual(len(peaks), 2)
        self.assertEqual(peaks[0]["time"], 2.0)
        self.assertEqual(peaks[1]["energy"], 4.0)

    def test_detect_audio_peaks_empty(self):
        features = {
            "rms": np.array([]),
            "times": np.array([])
        }

        self.assertEqual(detect_audio_peaks(features), [])

    def test_filter_audio_peaks(self):
        peaks = [
            {"time": 1.0, "energy": 0.2},
            {"time": 2.0, "energy": 0.8}
        ]

        filtered = filter_audio_peaks(peaks, min_energy=0.5)

        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["energy"], 0.8)

    def test_filter_audio_peaks_without_threshold(self):
        peaks = [
            {"time": 1.0, "energy": 0.2},
            {"time": 2.0, "energy": 0.8}
        ]

        filtered = filter_audio_peaks(peaks)

        self.assertEqual(filtered, peaks)

    def test_group_audio_peaks(self):
        peaks = [
            {"time": 4.0, "energy": 0.7},
            {"time": 1.0, "energy": 0.5},
            {"time": 2.0, "energy": 0.9},
            {"time": 10.0, "energy": 0.6}
        ]

        groups = group_audio_peaks(peaks, max_gap=2.0)

        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["peak_count"], 3)
        self.assertEqual(groups[0]["maximum_energy"], 0.9)

    def test_group_audio_peaks_empty(self):
        self.assertEqual(group_audio_peaks([]), [])

    def test_generate_audio_speech_candidate(self):
        events = [{
            "start": 5.0,
            "end": 7.0,
            "peak_count": 3,
            "maximum_energy": 0.9
        }]

        speech_blocks = [{
            "start": 8.0,
            "end": 10.0,
            "text": "Amazing finish!"
        }]

        candidates = generate_audio_speech_candidates(
            events,
            speech_blocks,
            video_duration=12.0,
            padding=3.0
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["start"], 2.0)
        self.assertEqual(candidates[0]["end"], 12.0)
        self.assertEqual(candidates[0]["speech"], "Amazing finish!")

    def test_generate_audio_speech_candidate_with_speech_before_event(self):
        events = [{
            "start": 8.0,
            "end": 9.0,
            "peak_count": 2,
            "maximum_energy": 0.9
        }]

        speech_blocks = [{
            "start": 5.0,
            "end": 6.0,
            "text": "Here comes the finish!"
        }]

        candidates = generate_audio_speech_candidates(
            events,
            speech_blocks,
            video_duration=12.0,
            speech_gap=3.0,
            padding=0.0
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["speech"], "Here comes the finish!")
        self.assertEqual(candidates[0]["start"], 5.0)
        self.assertEqual(candidates[0]["end"], 9.0)

    def test_generate_audio_speech_candidate_with_overlapping_speech(self):
        events = [{
            "start": 5.0,
            "end": 7.0,
            "peak_count": 2,
            "maximum_energy": 0.9
        }]

        speech_blocks = [{
            "start": 6.0,
            "end": 8.0,
            "text": "What a moment!"
        }]

        candidates = generate_audio_speech_candidates(
            events,
            speech_blocks,
            video_duration=10.0,
            padding=0.0
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["speech"], "What a moment!")
        self.assertEqual(candidates[0]["start"], 5.0)
        self.assertEqual(candidates[0]["end"], 8.0)

    def test_generate_audio_speech_candidates_skips_invalid_duration(self):
        events = [{
            "start": 11.0,
            "end": 12.0,
            "peak_count": 1,
            "maximum_energy": 0.9
        }]

        candidates = generate_audio_speech_candidates(
            events,
            [],
            video_duration=10.0,
            padding=0.0
        )

        self.assertEqual(candidates, [])

    def test_generate_audio_only_candidate(self):
        events = [{
            "start": 1.0,
            "end": 2.0,
            "peak_count": 2,
            "maximum_energy": 0.8
        }]

        candidates = generate_audio_speech_candidates(
            events,
            [],
            video_duration=10.0,
            padding=3.0
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["start"], 0.0)
        self.assertEqual(candidates[0]["speech"], "")


class TestActivityDetection(unittest.TestCase):

    def test_percentile_normalize(self):
        values = [10, 30, 20]

        normalized = percentile_normalize(values)

        self.assertEqual(len(normalized), 3)
        self.assertAlmostEqual(float(normalized.min()), 0.0)
        self.assertAlmostEqual(float(normalized.max()), 1.0)

    def test_percentile_normalize_empty(self):
        result = percentile_normalize([])

        self.assertEqual(len(result), 0)

    def test_percentile_normalize_single_value(self):
        result = percentile_normalize([5])

        np.testing.assert_array_equal(result, [1.0])

    def test_build_activity_timeline(self):
        audio = {
            "times": np.array([0.0, 1.0, 2.0]),
            "rms": np.array([0.1, 0.5, 0.9])
        }

        visual = {
            "times": np.array([0.0, 2.0]),
            "visual_activity": np.array([0.2, 0.8])
        }

        timeline = build_activity_timeline(audio, visual)

        self.assertEqual(len(timeline["times"]), 3)
        self.assertEqual(len(timeline["combined_activity"]), 3)

    def test_build_activity_timeline_empty(self):
        audio = {
            "times": np.array([]),
            "rms": np.array([])
        }

        visual = {
            "times": np.array([0.0, 1.0]),
            "visual_activity": np.array([0.2, 0.8])
        }

        with self.assertRaises(ValueError):
            build_activity_timeline(audio, visual)

    def test_build_activity_timeline_rejects_non_overlapping_timelines(self):
        audio = {
            "times": np.array([0.0, 1.0, 2.0]),
            "rms": np.array([0.1, 0.5, 0.9])
        }

        visual = {
            "times": np.array([5.0, 6.0, 7.0]),
            "visual_activity": np.array([0.2, 0.5, 0.8])
        }

        with self.assertRaisesRegex(ValueError, "do not overlap"):
            build_activity_timeline(audio, visual)

    def test_detect_activity_windows(self):
        timeline = {
            "times": np.array([0.0, 1.0, 5.0, 6.0]),
            "combined_activity": np.array([0.0, 1.0, 0.0, 1.0])
        }

        windows = detect_activity_windows(
            timeline,
            percentile=50,
            max_gap=2.0
        )

        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["start"], 1.0)
        self.assertEqual(windows[1]["start"], 6.0)

    def test_detect_activity_windows_empty(self):
        timeline = {
            "times": np.array([]),
            "combined_activity": np.array([])
        }

        self.assertEqual(detect_activity_windows(timeline), [])

    def test_generate_activity_candidates_skips_invalid_windows(self):
        audio = {
            "times": np.array([0.0, 1.0, 2.0]),
            "rms": np.array([0.1, 0.5, 0.9]),
            "duration": 1.0
        }

        visual = {
            "times": np.array([0.0, 1.0, 2.0]),
            "visual_activity": np.array([0.1, 0.5, 0.9])
        }

        candidates = generate_activity_candidates(
            audio,
            visual,
            percentile=90,
            padding=0.0
        )

        self.assertEqual(candidates, [])

    def test_generate_activity_candidates(self):
        audio = {
            "times": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "rms": np.array([0.0, 0.1, 0.2, 0.9, 1.0]),
            "duration": 10.0
        }

        visual = {
            "times": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "visual_activity": np.array([0.0, 0.1, 0.2, 0.9, 1.0])
        }

        candidates = generate_activity_candidates(
            audio,
            visual,
            percentile=75,
            padding=1.0
        )

        self.assertGreaterEqual(len(candidates), 1)
        self.assertEqual(
            candidates[0]["generation_method"],
            "multimodal_activity"
        )
        self.assertEqual(candidates[0]["speech"], "")


class TestCandidateConsolidation(unittest.TestCase):

    def test_matching_speech_candidates_merge(self):
        candidates = [
            {
                "start": 0.0,
                "end": 10.0,
                "speech": "Amazing finish!",
                "audio_event_count": 2,
                "maximum_audio_energy": 0.7
            },
            {
                "start": 2.0,
                "end": 12.0,
                "speech": "AMAZING FINISH!",
                "audio_event_count": 3,
                "maximum_audio_energy": 0.9
            }
        ]

        result = consolidate_candidates(candidates)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["start"], 0.0)
        self.assertEqual(result[0]["end"], 12.0)
        self.assertEqual(result[0]["duration"], 12.0)
        self.assertEqual(result[0]["candidate_id"], 0)

    def test_different_speech_candidates_do_not_merge(self):
        candidates = [
            {"start": 0.0, "end": 10.0, "speech": "Hello"},
            {"start": 2.0, "end": 12.0, "speech": "Goodbye"}
        ]

        result = consolidate_candidates(candidates)

        self.assertEqual(len(result), 2)

    def test_empty_speech_candidates_do_not_merge(self):
        candidates = [
            {"start": 0.0, "end": 10.0, "speech": ""},
            {"start": 2.0, "end": 12.0, "speech": ""}
        ]

        result = consolidate_candidates(candidates)

        self.assertEqual(len(result), 2)

    def test_empty_candidates(self):
        self.assertEqual(consolidate_candidates([]), [])


class TestCandidateFeatures(unittest.TestCase):

    def test_extract_candidate_features(self):
        candidates = [{
            "candidate_id": 1,
            "start": 0.0,
            "end": 2.0,
            "speech": "Test moment",
            "audio_event_count": 2
        }]

        audio = {
            "times": np.array([0.0, 1.0, 2.0]),
            "rms": np.array([0.2, 0.4, 0.6])
        }

        visual = {
            "times": np.array([0.0, 1.0, 2.0]),
            "visual_activity": np.array([10.0, 20.0, 30.0])
        }

        features = extract_candidate_features(
            candidates,
            audio,
            visual
        )

        self.assertIsInstance(features, pd.DataFrame)
        self.assertEqual(len(features), 1)
        self.assertEqual(features.iloc[0]["candidate_id"], 1)
        self.assertAlmostEqual(features.iloc[0]["avg_audio_energy"], 0.4)
        self.assertAlmostEqual(features.iloc[0]["max_audio_energy"], 0.6)
        self.assertAlmostEqual(features.iloc[0]["avg_visual_activity"], 20.0)
