"""New subcommands, leaving the original positional CLI compatible."""
import argparse
import logging
from pathlib import Path
import sys


def main(argv):
    parser = argparse.ArgumentParser(prog="clipiq", description="Local, review-first highlight generation")
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("run", help="Analyze, refine, deduplicate and export highlights")
    run.add_argument("video", type=Path)
    run.add_argument("--output", type=Path, default=Path("data/processed/clipiq"))
    run.add_argument("--top-k", type=int, default=5)
    run.add_argument("--max-duration", type=float, default=60.)
    run.add_argument("--model", default="base")
    speech = run.add_mutually_exclusive_group()
    speech.add_argument("--no-speech", action="store_true", help="Skip Whisper; support wordless/action videos")
    speech.add_argument("--transcript", type=Path, help="Reuse a timestamped transcript for this video")
    run.add_argument("--allow-model-download", action="store_true", help="Explicitly allow Whisper's selected model download")
    run.add_argument("--reuse-legacy", type=Path, help="Adopt STEM_audio_features/visual_features/transcription.json from this directory (source identity unverified)")
    run.add_argument("--force", action="store_true", help="Recompute analysis cache stages")
    run.add_argument("--portrait", action="store_true", help="Also export padded 9:16, preserving the full frame")
    run.add_argument("--captions", action="store_true", help="Export segment-timed SRT sidecars")
    run.add_argument("--analyze-only", action="store_true")
    review = subs.add_parser("review", help="Launch a loopback-only review and export UI")
    review.add_argument("--output", type=Path, default=Path("data/processed/clipiq"))
    review.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        if args.command == "review":
            if not 1 <= args.port <= 65535:
                parser.error("port must be between 1 and 65535")
            from clipiq.review import serve
            serve(args.output, args.port)
        else:
            from clipiq.application import run as execute
            result = execute(args.video, args.output, top_k=args.top_k, max_duration=args.max_duration,
                 model=args.model, no_speech=args.no_speech, allow_download=args.allow_model_download,
                 transcript=args.transcript, legacy_dir=args.reuse_legacy, force=args.force,
                 portrait=args.portrait, with_captions=args.captions, render_clips=not args.analyze_only)
            print(f"ClipIQ: {result['status']} — {result['proposal_count']} proposals")
            print(f"Highlights: {result['output_dir']}/clips")
            print(f"Manifest: {result['output_dir']}/manifest.json")
            for warning in result["warnings"]:
                print(f"Note: {warning}")
            if result["status"] != "complete":
                raise SystemExit(1)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ClipIQ error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
