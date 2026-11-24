import unittest
import importlib


MODULES = [
    "clipiq.config",
    "clipiq.ingestion.video",
    "clipiq.ingestion.audio",
    "clipiq.transcription.whisper_engine",
    "clipiq.features.audio_features",
    "clipiq.features.visual_features",
    "clipiq.analysis.speech",
    "clipiq.candidates.audio_speech",
    "clipiq.candidates.activity",
    "clipiq.candidates.activity_pipeline",
    "clipiq.candidates.consolidation",
    "clipiq.candidates.features",
    "clipiq.ranking.scoring",
    "clipiq.evaluation.annotations",
    "clipiq.evaluation.metrics",
    "clipiq.evaluation.summary",
    "clipiq.evaluation.comparison",
    "clipiq.evaluation.export",
    "clipiq.sequences.detection",
    "clipiq.media.clips",
    "clipiq.media.batch_clips",
    "clipiq.pipeline",
    "clipiq.workflow",
    "clipiq.cli"
]


class TestPackageImports(unittest.TestCase):

    def test_all_modules_import(self):
        for module_name in MODULES:
            with self.subTest(module=module_name):
                imported_module = importlib.import_module(module_name)
                self.assertIsNotNone(imported_module)


if __name__ == "__main__":
    unittest.main()
