# CODEX BUILD TASK — ClipIQ full end-to-end local highlight generator

## Assignment
Work **directly in the repository currently opened in Codex**. This is a coding and integration assignment, not a research-only answer, prototype sketch, or series of notebook snippets. Implement working software, run tests, run realistic smoke tests, fix failures, and report verifiable outcomes. Continue autonomously through the steps below unless an essential permission, unavailable asset, or destructive operation truly requires approval.

Do not ask the user to manually paste Jupyter outputs after each step. Do not abandon the task after an audit or one small patch. Prioritize a functioning, demonstrable MVP over speculative features. If runtime or access limits prevent completing a stage, finish everything feasible and report what remains.

## Ground truth about the existing repo (verify against actual source)
- macOS Apple Silicon, approx. 16 GB RAM.
- Repository root: `/Users/venkatasushalnalanagu/clipiq`.
- Python 3.12 virtualenv: `.venv312`, use `./.venv312/bin/python`. The package uses a `src/clipiq` layout; use `PYTHONPATH=src` as needed, or correctly install editable package without breaking dependencies.
- FFmpeg available at `/opt/homebrew/bin/ffmpeg` (verify locally).
- Existing pipeline includes video ingestion, FFmpeg audio extraction, Whisper transcription, audio features/events, visual activity, candidate generation, candidate consolidation, heuristic ranking, a preliminary Logistic Regression classifier, evaluation, clip extraction, workflow and CLI. **Inspect the actual code and signatures before changing anything.**
- Existing `process_video` historically returned keys including `video_path`, `video_duration`, `transcription`, `speech_blocks`, `audio_features`, `visual_features`, `audio_events`, `audio_speech`, and `multimodal_activity`. `multimodal_activity['ranked']` is historically a pandas DataFrame. Verify live implementations rather than trusting these as API guarantees.
- A new add-on is already extracted into the repository under `src/clipiq/boundaries/`, plus `tests/test_boundary_refiner.py` and `tests/test_boundary_ffmpeg.py`, `tools/run_boundary_review.py`, and boundary documentation. Previous standalone test command passed **28 tests**: `PYTHONPATH=src ./.venv312/bin/python -m unittest discover -s tests -p 'test_boundary*.py' -v`. Earlier project tests reached ~116 passes before this add-on. Run all current tests to verify.
- Most recent Jupyter server stopped and restarted; variable `results` was lost. **Never require that in-memory notebook variable to run the product.** The temporary failure does not establish why the server stopped.
- Existing processed files reported by user include:
  - `data/processed/test_video2_audio_features.json`
  - `data/processed/test_video2_visual_features.json`
  - `data/processed/test_video2_transcription.json`
  - `data/processed/test_video2_combined_features.json` (contains only aggregate statistics, NOT the 36 candidates)
  - corresponding `test_video3_*` processed feature/transcript JSON files
  - `data/validation/audio_reduced_baseline.csv`, `data/validation/boundary_review_seed.csv`, `data/validation/combined_human_annotations.csv`, and human annotations under `data/validation/test_video2`, `test_video3`, and `minecraft`.
- Previous results produced 36 Airsoft, 58 Motorsport, 128 Minecraft candidates; 59 user-labeled candidates across 3 videos. Preliminary audio-only classifier had F1 about 0.753 on leave-one-video-out among *selected/annotated* candidates; it is a fragile baseline, not generalized proof of quality.

## Objectives and minimum acceptable product
Create a local-first, reproducible ClipIQ workflow that accepts a video file (without a running notebook), identifies meaningful highlights, improves beginnings and endings, groups related candidate fragments, avoids near-duplicate final clips, ranks clips with understandable reasons and produces playable export files plus a reviewable report. A simple local browser review interface with preview/approve/download is desirable once core processing is reliable. Keep the existing CLI/API compatible or provide clearly documented migration.

Implement these stages as clean, testable modules with small typed interfaces and explicit cache keys:

1. **Repo audit and baseline:** read source, tests and README; record `git status`; make a safe feature branch or otherwise preserve uncommitted changes. Run tests before making edits. Inspect all existing data schemas and actual media locations. Avoid destructive operations, overwriting user annotations, deleting existing files, or rewriting the entire project.
2. **Resumable/cache-aware pipeline:** make analysis results persist to disk with stable JSON/CSV/Parquet formats where appropriate. Reuse valid cached transcript/audio/visual features. The aggregate combined_features JSON alone is insufficient to rebuild ranked candidates. If detailed data is missing, recompute *only* the necessary stages using inspected source APIs, and cache the results for future runs. Build a CLI that works in a fresh Python process; avoid Jupyter dependence. Handle killed jobs and corrupted/mismatched cache gracefully. Avoid loading full videos into RAM; stream/sample visual frames and bound memory. Log progress and support `--force` where sensible.
3. **Candidate/event continuity:** use detected activity, audio events, speech blocks and transcript for candidate proposals. Reconcile adjacent or overlapping candidates based on continuity, not only timestamp proximity. Track all source candidate IDs and evidence. Do **not** blindly merge chains of overlapping candidates into 90-second+ 'Shorts'. Split long coherent sequences into meaningful subevents where possible, with user-configurable max duration and explicit review flags if not possible.
4. **Boundary intelligence:** respect complete sentences and turns, but do not depend only on punctuation/silence. Support speech-focused, visual-action, wordless-excitement, and motorsport payoff candidates. Look at context windows before/after each candidate. Propose start and end with reason codes (`mid_speech`, `missing_context`, `continuation`, `payoff_incomplete`, `excess_tail`, `uncertain`) and confidence/needs_review when evidence is weak. Do not silently invent semantic conclusions from features that cannot provide them. Add a modular **optional** semantic model adapter if a local small model is feasible; avoid requiring paid APIs, secrets, or large downloads in the default installation. Any LLM/VLM enhancement must be opt-in with graceful fallback.
5. **Selection and scoring:** preserve current heuristic and trained model as baselines. Score relevance, event completeness, context, speech coherence, audio/visual interest, repetition/diversity; expose per-clip reasons and uncertainty. Deduplicate by temporal overlap *and* event similarity, without dropping distinct perspectives simply because timestamps overlap. Do not claim calibrated virality probabilities or generalized ML results from 59 labels.
6. **Production:** render final clips with FFmpeg, timestamp validation, error handling, correct duration, and no overwriting unrelated existing clips. Provide original-aspect-ratio exports first; offer optional 9:16 safe crop and captions (clear fallback if word-level timings/reframing are not available). Produce a manifest and JSON/CSV report containing sources, boundaries, scores, reasons, parameters, cache info, and review flags. Normalize audio where feasible without requiring proprietary services.
7. **Review experience:** implement a lightweight local review UI (e.g., Streamlit, or an existing UI already in the repo) where user can choose/upload a video, start a cache-aware run, view original and refined intervals, play previews, approve/reject/adjust boundaries, and download final clips. Keep this modest; do not let UI delay a working CLI.
8. **Testing and reproducibility:** add focused unit tests for intervals, transcript alignment, continuity/merge, false merges, too-long sequences, dedup, no speech, empty candidates, clip duration boundaries, cache consistency, failed decoding and FFmpeg availability. Add integration tests with small synthetic media. Run all existing tests, not only new ones. Verify the CLI in a clean process using `PYTHONPATH=src`/editable install. Run a real smoke test with an available Airsoft (`test_video2.mp4`) and, where feasible, Motorsport (`test_video3.mp4`) and Minecraft (`videoplayback.mp4`) files. Reuse caches. Record runtime, output paths, number of clips, failure modes and limitations. Do not fabricate performance or completion claims.
9. **Deliverables:** a working documented command for processing a video, a working command for reviewing/exporting, a sample outputs folder (if source video exists), requirements/pyproject consistency, README installation instructions for Mac + FFmpeg + virtualenv, a short architectural diagram, an honest benchmark versus baseline, and a final `IMPLEMENTATION_REPORT.md` covering changes, commands, tests and remaining risks.

## Human-reviewed Airsoft evidence (evaluation seeds ONLY; NEVER hard-code in production logic)
- Candidate 6: original `52.520–59.768s`; human says ending is too early. When reviewing footage starting `45.520s`, explanation of location (first ~12s), obstacles/time (~12–30s), team (~30–41s), then gun (~41–80s) finishes naturally around `125.768s`; final ~15s of the 95s context were unnecessary. Do not assume the entire ~96s sequence is a single ideal Short: use coherent subevent segmentation and duration handling.
- Candidate 4: `29.448–50.264s` is earlier continuous context for candidate 6. Candidate 5: `47.688–56.440s`, mostly overlaps with some unique moments. Do not treat these as 3 independent top clips.
- Candidate 32: original `567.624–580.664s` does not make sense standalone; the useful highlight begins approximately 3 seconds earlier (`~564.624s`), and the original ending `580.664s` is already good.
- These are approximate human judgments. Keep human annotations separate from production code. Evaluate as event/interval quality; do not pretend an exact timestamp is universal ground truth.

## Quality bar and engineering rules
- Ensure code is **actually integrated** into existing `src/clipiq` modules; a standalone unused add-on doesn't count.
- Prefer local/free tools; no paid subscriptions, cloud charges, passwords, or API calls without explicit opt-in. Don't introduce unbounded model downloads on 16 GB Mac.
- Don't introduce hardcoded rules for `test_video2` or candidate IDs. Use those examples in evaluation tests/report only.
- Avoid damaging notebook history, original videos, output archives, annotations or saved model baselines.
- If basic quality remains poor, be honest: deliver a review-first tool with ranked proposals and uncertainty rather than pretending full automation works.
- Keep scope realistic: working end-to-end MVP first, optional fancy captions, YOLO framing, VLM semantic quality and virality predictions later. Maintain sufficient tests for every change.
- Proceed independently, diagnose errors and fix them; don't ask the user to run one notebook cell at a time. Only ask for human input if an actual missing file, authorization, or irreversible decision blocks progress.

## Desired final response from Codex
1. What actually changed (files/modules, no vague descriptions).
2. One exact command to process a video, and where output clips/reports appear.
3. How to use the review UI, if built.
4. Test summary (exact commands/counts/pass/fail) and real-video smoke test outcomes.
5. Comparison against the boundary-review seeds and existing classifier baselines (honest about limitations).
6. Remaining gaps, next engineering priorities, and whether anything requires user action.

**Start now by inspecting this repo and executing the plan. Do not stop after generating a plan.**
