import unittest
from unittest.mock import patch
import numpy as np

from clipiq.features.audio_features import (
    analyze_audio,
    get_audio_energy_for_block
)


class TestAudioFeatures(unittest.TestCase):

    @patch("clipiq.features.audio_features.librosa")
    def test_analyze_audio(self, mock_librosa):
        mock_librosa.load.return_value = (
            np.ones(16000),
            16000
        )

        mock_librosa.feature.rms.return_value = (
            np.array([[0.1, 0.2, 0.3]])
        )

        mock_librosa.frames_to_time.return_value = (
            np.array([0.0, 0.032, 0.064])
        )

        result = analyze_audio("test.wav")

        self.assertEqual(result["sample_rate"], 16000)
        self.assertEqual(result["duration"], 1.0)
        self.assertAlmostEqual(result["average_energy"], 0.2)
        self.assertAlmostEqual(result["maximum_energy"], 0.3)
        self.assertEqual(len(result["rms"]), 3)
        self.assertEqual(len(result["times"]), 3)

    @patch("clipiq.features.audio_features.librosa")
    def test_analyze_audio_custom_parameters(self, mock_librosa):
        mock_librosa.load.return_value = (
            np.ones(8000),
            8000
        )

        mock_librosa.feature.rms.return_value = (
            np.array([[0.5]])
        )

        mock_librosa.frames_to_time.return_value = (
            np.array([0.0])
        )

        analyze_audio(
            "test.wav",
            sample_rate=8000,
            frame_length=1024,
            hop_length=256
        )

        mock_librosa.load.assert_called_once_with(
            "test.wav",
            sr=8000,
            mono=True
        )

        mock_librosa.feature.rms.assert_called_once()

        kwargs = mock_librosa.feature.rms.call_args.kwargs
        self.assertEqual(kwargs["frame_length"], 1024)
        self.assertEqual(kwargs["hop_length"], 256)

    @patch("clipiq.features.audio_features.librosa")
    def test_analyze_empty_audio(self, mock_librosa):
        mock_librosa.load.return_value = (
            np.array([]),
            16000
        )

        mock_librosa.feature.rms.return_value = (
            np.array([[]])
        )

        mock_librosa.frames_to_time.return_value = (
            np.array([])
        )

        result = analyze_audio("empty.wav")

        self.assertEqual(result["duration"], 0.0)
        self.assertEqual(result["average_energy"], 0.0)
        self.assertEqual(result["maximum_energy"], 0.0)

    def test_get_audio_energy_for_block(self):
        features = {
            "rms": np.array([0.1, 0.2, 0.3, 0.4]),
            "times": np.array([0.0, 1.0, 2.0, 3.0])
        }

        result = get_audio_energy_for_block(
            features,
            start=1.0,
            end=2.0
        )

        self.assertAlmostEqual(result["average_energy"], 0.25)
        self.assertAlmostEqual(result["maximum_energy"], 0.3)

    def test_get_audio_energy_for_empty_block(self):
        features = {
            "rms": np.array([0.1, 0.2]),
            "times": np.array([0.0, 1.0])
        }

        result = get_audio_energy_for_block(
            features,
            start=5.0,
            end=6.0
        )

        self.assertEqual(result["average_energy"], 0.0)
        self.assertEqual(result["maximum_energy"], 0.0)


if __name__ == "__main__":
    unittest.main()
