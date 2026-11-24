"""Resumable analysis, using the existing candidate and ranking APIs."""
from __future__ import annotations
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import uuid

import numpy as np
import soundfile as sf

from clipiq.cache import StageCache, fingerprint, digest, atomic_json
from clipiq.media.production import probe

LOG = logging.getLogger(__name__)


def validate_transcript(data, duration):
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("Transcript must contain a segments list")
    for s in data["segments"]:
        a, b = float(s["start"]), float(s["end"])
        if not np.isfinite([a, b]).all() or not 0 <= a < b <= duration + .5:
            raise ValueError("Transcript has invalid/out-of-range timestamps")
        if not isinstance(s.get("text"), str):
            raise ValueError("Transcript segment text must be a string")
        s["start"], s["end"] = a, min(b, duration)
    data["segments"].sort(key=lambda s: s["start"])


def validate_features(data, key, duration):
    times, values = np.asarray(data["times"], dtype=float), np.asarray(data[key], dtype=float)
    if times.ndim != 1 or values.shape != times.shape or not len(times):
        raise ValueError(f"Invalid {key} timeline; aggregate features cannot be reused")
    if not np.isfinite(times).all() or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"Nonfinite or negative {key} values")
    if times[0] < 0 or times[-1] > duration + .5 or np.any(np.diff(times) < 0):
        raise ValueError(f"Invalid {key} timestamps")
    if "duration" in data and abs(float(data["duration"]) - duration) > 1:
        raise ValueError("Feature duration differs from this video")
    data["times"], data[key] = times, values
    if key == "rms":
        data["duration"] = duration


def streamed_audio(path, duration):
    """Bound waveform memory to 64K samples; retain a compact 32ms RMS timeline."""
    values = []
    with sf.SoundFile(path) as handle:
        sr = handle.samplerate
        if sr != 16000 or handle.channels != 1:
            raise ValueError("Expected mono 16kHz extracted audio")
        # Left/right zero padding matches centered RMS feature convention.
        pending = np.zeros(1024, dtype=np.float32)
        while True:
            chunk = handle.read(65536, dtype="float32")
            final = not len(chunk)
            pending = np.concatenate([pending, np.zeros(1024, dtype=np.float32) if final else chunk])
            if len(pending) >= 2048:
                frames = np.lib.stride_tricks.sliding_window_view(pending, 2048)[::512]
                values.extend(np.sqrt(np.mean(frames * frames, axis=1)).tolist())
                pending = pending[len(frames)*512:]
            if final:
                break
    rms = np.asarray(values)
    return {"rms": rms, "times": np.arange(len(rms))*512/16000,
            "sample_rate": 16000, "duration": duration,
            "average_energy": float(np.mean(rms)) if len(rms) else 0,
            "maximum_energy": float(np.max(rms)) if len(rms) else 0}


def visual_features(path, duration):
    """Stream frames through the existing analyzer; support a valid very short clip."""
    from clipiq.features.visual_features import analyze_visuals
    try:
        return analyze_visuals(path, sample_interval=min(1., duration / 3))
    except ValueError as exc:
        if duration >= .2 or "Not enough frames" not in str(exc):
            raise
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            ok, _ = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError("Video has no decodable frames") from exc
        return {"times": np.array([0., duration]), "visual_activity": np.zeros(2),
                "average_visual_difference": 0., "maximum_visual_difference": 0.,
                "visual_frames_analyzed": 1, "duration_analyzed": duration}


def analyze(video: Path, cache_dir: Path, *, model="base", no_speech=False,
            allow_download=False, transcript: Path | None = None,
            legacy_dir: Path | None = None, force=False) -> dict:
    from clipiq import pipeline
    from clipiq.analysis.speech import group_speech_segments, score_speech_block
    source = fingerprint(video)
    versions = {}
    for package in ("numpy", "opencv-python", "openai-whisper", "soundfile"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    base = {"source": source, "implementation": 2, "dependencies": versions}
    cache = StageCache(cache_dir, force)
    metadata = cache.get("metadata", base, lambda: probe(video))
    duration = metadata["duration"]
    warnings = []
    legacy = {}
    if legacy_dir:
        # Explicit adoption: legacy files carry no source fingerprint.
        for kind in ("audio_features", "visual_features", "transcription"):
            path = Path(legacy_dir) / f"{video.stem}_{kind}.json"
            if path.is_file():
                legacy[kind] = path
        warnings.append("Legacy cache adoption explicitly requested; source identity is unverified.")

    audio_path = Path(cache_dir) / "audio" / (digest(base) + ".wav")
    audio_ready = False
    def ensure_audio():
        nonlocal audio_ready
        if audio_ready:
            return audio_path
        valid = False
        if audio_path.exists() and not force:
            try:
                info = sf.info(audio_path)
                valid = (info.samplerate == 16000 and info.channels == 1 and
                         abs(info.duration-duration) < 1)
                receipt = json.loads(audio_path.with_suffix(".json").read_text())
                valid = valid and receipt["fingerprint"] == fingerprint(audio_path)
            except (RuntimeError, OSError, ValueError, KeyError):
                pass
        if not valid:
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = audio_path.with_name(f".{uuid.uuid4().hex}.wav")
            try:
                pipeline.extract_audio(video, temporary)
                os.replace(temporary, audio_path)
                atomic_json(audio_path.with_suffix(".json"), {"fingerprint": fingerprint(audio_path)})
            finally:
                temporary.unlink(missing_ok=True)
        audio_ready = True
        return audio_path

    def cached_feature(kind, compute, validator):
        inputs = dict(base)
        if kind in legacy:
            inputs["legacy"] = fingerprint(legacy[kind])
        def produce():
            if kind in legacy and not force:
                try:
                    data = json.loads(legacy[kind].read_text())
                    validator(data)
                    return data
                except (ValueError, KeyError, TypeError):
                    warnings.append(f"Rejected invalid legacy {kind}; recomputed.")
            return compute()
        return cache.get(kind, inputs, produce, validator)

    def audio_compute():
        if not metadata["has_audio"]:
            return {"rms": np.zeros(2), "times": np.array([0., duration]),
                    "duration": duration, "sample_rate": 16000,
                    "average_energy": 0., "maximum_energy": 0.}
        return streamed_audio(ensure_audio(), duration)
    audio = cached_feature("audio_features", audio_compute,
                           lambda d: validate_features(d, "rms", duration))
    visual = cached_feature("visual_features", lambda: visual_features(video, duration),
                            lambda d: validate_features(d, "visual_activity", duration))
    if transcript and no_speech:
        raise ValueError("Choose either --transcript or --no-speech")
    transcript_file = Path(transcript) if transcript else legacy.get("transcription")
    installed_model = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home()/".cache"))) / "whisper" / f"{model}.pt"
    model_file = Path(model) if Path(model).is_file() else installed_model
    transcription_inputs = {"model_fingerprint": fingerprint(model_file) if model_file.is_file() and not no_speech and not transcript_file else None, **base, "model": model, "no_speech": no_speech,
                            "external": fingerprint(transcript_file) if transcript_file else None}
    def transcribe():
        if no_speech or not metadata["has_audio"] or float(np.max(audio["rms"])) <= 1e-8:
            return {"text": "", "language": None, "segments": [], "segment_count": 0}
        if transcript_file:
            return json.loads(transcript_file.read_text())
        model_path = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home()/".cache"))) / "whisper" / f"{model}.pt"
        if not model_path.is_file() and not Path(model).is_file() and not allow_download:
            raise RuntimeError(f"Whisper model {model!r} is not installed. Supply --transcript FILE, "
                               "use --no-speech, or explicitly enable --allow-model-download.")
        # Use an existing local model file so Whisper cannot silently redownload it.
        chosen = str(model_path) if model_path.is_file() else model
        return pipeline.transcribe_audio(ensure_audio(), model_name=chosen)
    transcription = cache.get("transcription", transcription_inputs, transcribe,
                              lambda d: validate_transcript(d, duration))
    if no_speech:
        warnings.append("Speech analysis disabled; speech coherence and captions are unavailable.")
    def candidates():
        blocks = group_speech_segments(transcription["segments"])
        for block in blocks:
            block.update(score_speech_block(block["text"]))
        return pipeline.assemble_results(video, duration, audio_path, transcription, blocks, audio, visual)
    results = cache.get("candidates", {"implementation": 2, "audio": digest(audio),
                        "visual": digest(visual), "transcript": digest(transcription)}, candidates)
    # Source paths may change without changing file bytes.
    results.update(video_path=str(video.resolve()), audio_path=str(audio_path.resolve()),
                   source_fingerprint=source, cache_info=cache.events, warnings=warnings)
    return results
