import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from clipiq.transcription.whisper_engine import transcribe_audio


class TestWhisperEngine(unittest.TestCase):

    def test_missing_audio_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_file = Path(temp_dir) / "missing.wav"

            with self.assertRaises(FileNotFoundError):
                transcribe_audio(missing_file)

    @patch("clipiq.transcription.whisper_engine.whisper.load_model")
    def test_successful_transcription(self, mock_load_model):
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_file = Path(temp_dir) / "audio.wav"
            audio_file.touch()

            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "text": "Hello world",
                "language": "en",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.5,
                        "text": " Hello world "
                    },
                    {
                        "start": 1.5,
                        "end": 2.5,
                        "text": " Testing "
                    }
                ]
            }

            mock_load_model.return_value = mock_model

            result = transcribe_audio(audio_file)

            mock_load_model.assert_called_once()

            mock_model.transcribe.assert_called_once_with(
                str(audio_file),
                verbose=False
            )

            self.assertEqual(result["text"], "Hello world")
            self.assertEqual(result["language"], "en")
            self.assertEqual(result["segment_count"], 2)

            self.assertEqual(
                result["segments"],
                [
                    {
                        "start": 0.0,
                        "end": 1.5,
                        "text": "Hello world"
                    },
                    {
                        "start": 1.5,
                        "end": 2.5,
                        "text": "Testing"
                    }
                ]
            )

    @patch("clipiq.transcription.whisper_engine.whisper.load_model")
    def test_custom_model_name(self, mock_load_model):
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_file = Path(temp_dir) / "audio.wav"
            audio_file.touch()

            mock_model = MagicMock()
            mock_model.transcribe.return_value = {
                "text": "",
                "language": "en",
                "segments": []
            }

            mock_load_model.return_value = mock_model

            transcribe_audio(audio_file, model_name="small")

            mock_load_model.assert_called_once_with("small")


if __name__ == "__main__":
    unittest.main()
