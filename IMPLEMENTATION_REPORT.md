# ClipIQ implementation report

## Outcome and scope

Implemented and tested a review-first end-to-end workflow in the uploaded source
copy. Nothing has been installed on the owner's Mac by this session. The update
includes a guarded installer which backs up changed files and refuses to overwrite
source that differs from the uploaded version. No notebooks, videos, annotations,
old output archives or saved classifier models are included in the update payload.

The uploaded ZIP is not a Git checkout and contains no media, processed caches,
human annotation files, or trained classifier. A pristine source copy was kept
before editing. `git status` reports “not a git repository”; no branch could be
created from this archive.

## Implemented changes

- `src/clipiq/cache.py`: versioned, checksummed, atomic JSON stage cache; streamed
  SHA-256 source identity; array/DataFrame round-tripping without pickle.
- `src/clipiq/persistent.py`: independently resumable metadata, audio, visual,
  transcription and candidate stages; validated explicit legacy-cache adoption;
  streamed RMS extraction; silent/no-audio handling; no implicit model downloads
  on the new workflow. Extracted WAV files have integrity receipts.
- `src/clipiq/pipeline.py`: extracted the existing shared candidate/ranking stage
  into `assemble_results`; retained the original `process_video` API.
- `src/clipiq/candidates/{activity,audio_speech,consolidation,features}.py`: tied
  activity ranks no longer invent a ramp; silence produces no audio peaks;
  original candidate provenance survives consolidation and feature extraction.
- `src/clipiq/features/visual_features.py`: release capture on exceptions,
  validate sampling, and detect substantially premature decode termination.
- `src/clipiq/transcription/whisper_engine.py`: lazy Whisper loading so the
  core/no-speech workflow does not require torch or a downloaded model.
- `src/clipiq/selection.py`: evidence-based continuity, duration-bounded splitting,
  existing speech boundary refinement, bounded activity-based end context,
  temporal-and-event deduplication, interpretable ranking components, repetition
  penalty, explicit review flags and an optional local semantic-adapter interface.
- `src/clipiq/boundaries/refiner.py`: reject nonfinite settings; retained existing
  tested behavior and used it from the integrated selection pipeline.
- `src/clipiq/media/production.py`: validated intervals, atomic no-clobber exports,
  FFmpeg/ffprobe errors and duration checks, original aspect ratio, optional
  padded 9:16, single-pass loudness normalization, segment-timed SRT sidecars.
- `src/clipiq/application.py`: integrated persistent analysis, both-strategy
  selection, baseline tables, reports, unique run directories and error manifests.
- `src/clipiq/commands.py`, `cli.py`: new `run` and `review` commands while
  preserving the original positional CLI and workflow API.
- `src/clipiq/review.py`, `review.html`: loopback browser UI, local file selection,
  background cache-aware runs, original/refined previews, boundary edits,
  approval/rejection, persisted decisions and clip downloads. Range streaming
  allows seeking without loading the full source video into memory.
- `tools/validate_local.py`: independent suite and real-video smoke-test runner
  for the three named videos, with timestamped logs and missing-file reporting.
- `tests/test_persistent_workflow.py`: 37 new behavioral/integration tests.
- `pyproject.toml`, `requirements.txt`, `README.md`: one dependency definition,
  optional speech extra, packaged UI, Mac setup, commands, architecture diagram,
  migration and documented limitations.

## Exact commands on the Mac

Install the update first using the bundled `install_update.py`; its default is to
verify the original source hashes, back up changes, then copy the tested payload.
From the repository:

```bash
cd /Users/venkatasushalnalanagu/clipiq
./.venv312/bin/python -m pip install -e .
PYTHONPATH=src ./.venv312/bin/python -m clipiq review --output data/processed/clipiq
```

Open `http://127.0.0.1:8765`.

If the Airsoft source is at the path reported in the brief:

```bash
PYTHONPATH=src ./.venv312/bin/python -m clipiq run data/raw/test_video2.mp4 \
  --output data/processed/clipiq --reuse-legacy data/processed --top-k 5 --max-duration 60
```

Its actual location could not be verified here. To locate the named videos under
`data/`, run the suite and process them with compatible existing caches:

```bash
./.venv312/bin/python tools/validate_local.py
```

Highlights: `data/processed/clipiq/runs/<run-id>/clips/`.
Reports: the same run's `manifest.json` and `reports/boundary_proposals.{json,csv}`.
Approved/adjusted exports and decisions: the same run's `reviews/`.
`data/processed/clipiq/latest.json` records the exact latest manifest location.

## Verification actually performed

Environment: Linux x86_64, Python 3.12.14, CPU FFmpeg; not Apple Silicon.
A dedicated virtual environment was prepared. Before dependencies were installed,
initial discovery had 16 import errors. After preparation, the unchanged uploaded
source passed all 144 tests. Those initial environment errors were not code bugs.

Baseline, using the preserved original source:

```bash
PYTHONPATH=src /workspace/work/venv/bin/python -m unittest discover -s tests -v
```

Result: **144 tests, all passed, 0.185 seconds**.

Final suite, from the modified source, same command:

Result: **181 tests, all passed, 4.825 seconds** (144 original + 37 new).
No tests were skipped in that run. Included: real FFmpeg rendering, empty/no-speech
inputs, cache corruption/checksums/parameter invalidation, selective recomputation,
legacy adoption without changing originals, implicit download prevention,
false merges, long sequences, tiny tails, event-aware dedup, malformed inputs,
no-clobber exports, captions, local HTTP range streaming and approval export.

Built a wheel and verified the editable `clipiq` entrypoint. Python package data
includes `review.html`. No model weights were downloaded. Whisper inference was
mocked in original unit tests; real speech-enabled inference was not validated.

Synthetic media smoke command (18-second generated visual pattern plus two audio
bursts, 320×180, 24 fps):

```bash
PYTHONPATH=src /workspace/work/venv/bin/python -m clipiq run /workspace/work/media/events.mp4 \
  --output /workspace/work/final-smoke --no-speech --top-k 3 --max-duration 8 --portrait --captions
```

| Run | Measured workflow time | Stage cache | Proposals | Original + portrait exports |
|---|---:|---|---:|---:|
| First | 2.734 s | 5 misses | 4 | 3 + 3 |
| Repeat | 1.501 s | 5 hits | 4 | 3 + 3 |

Times include rendering, exclude Python startup, and are single observations, not
a reliable hardware benchmark. Frame-quantized export durations were 8.000,
3.916 and 4.208 seconds. Captions were correctly unavailable in no-speech mode.
A prior test exposed a 0.2-second tail; segmentation was corrected before these
measurements. A silent, static no-audio video produces zero invented highlights.

Headless Chromium checks exercised: local processing from the UI, adjusted
boundaries, approve/export, actual download, approval persistence after reload,
video decoding/playback/seekable streaming, desktop and 390px viewport. No browser
JavaScript errors were observed; no horizontal overflow remained after the layout
fix. Downloaded approved clip was verified as an MP4. Browser proof and test logs
are included with the delivery bundle.

## Baseline and human-review comparison

The existing heuristic and both strategy tables are retained in each new run.
The deterministic boundary tests include the supplied 4/5/6 overlap examples and
speech alignment behavior; all remain passing. These are mechanism tests, not
real-video semantic evaluations.

No Airsoft `test_video2.mp4`, Motorsport `test_video3.mp4`, Minecraft
`videoplayback.mp4`, human annotations, or saved Logistic Regression model were
supplied. Consequently:

- No measured comparison to the approximate 125.768s ending or 564.624s start is
  available. Production code contains no candidate-ID/video-specific overrides.
- The reported baseline F1 ~0.753 on 59 selected labels is user-provided context,
  not a result reproduced here. No new F1 or generalization claim is made.
- Synthetic runtime and playback checks establish operation, not highlight
  relevance, sentence quality, motorsport payoff detection or virality.

## Remaining gaps and risks

1. Real-video and Mac validation remain pending. Run `tools/validate_local.py`
   after installing the update; share the generated logs if it reports failures.
2. All proposals require review. Context/completeness scores and confidence
   labels are uncalibrated heuristics. The system cannot infer scene semantics,
   identities or turns reliably from motion and segment-level transcripts.
3. Legacy caches lack source fingerprints. Explicit adoption validates structure
   and timing but cannot prove they came from the chosen source. Use `--force`
   when provenance is doubtful. Originals are never changed.
4. The optional semantic adapter is a tested fallback interface, not a bundled
   working LLM/VLM backend. A trained classifier artifact was not provided.
5. Word-level captions, burned-in captions, subject-aware crop tracking and
   semantic diversity across disjoint repeated footage are not implemented.
   The delivered alternatives are segment SRT, padded portrait and observed-event
   diversity. These are explicitly labeled in outputs.
6. Very long Whisper jobs can still consume significant RAM; Whisper may load
   entire audio. Visual processing and RMS extraction themselves are bounded.
7. Analysis resumes after interruption; interrupted renders are retried in a new
   run, not resumed mid-encode. Tiny or ambiguous event pieces remain flagged.
8. The browser UI is a single-user loopback application, not a hosted/multiuser
   service. It intentionally accepts local paths rather than uploading videos.

Next priorities are real annotated evaluation, tuning segmentation based on those
reviews, validating the trained classifier artifact and, only then, evaluating an
opt-in local semantic model against the same held-out videos.
