import json
from pathlib import Path


def export_pipeline_results(results, output_dir):
    """
    Export pipeline results into JSON and CSV files.

    Large numerical feature arrays are excluded from JSON.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Export transcription
    with open(output_dir / "transcription.json", "w") as file:
        json.dump(results["transcription"], file, indent=4)

    # Export speech blocks
    with open(output_dir / "speech_blocks.json", "w") as file:
        json.dump(results["speech_blocks"], file, indent=4)

    # Export audio events
    with open(output_dir / "audio_events.json", "w") as file:
        json.dump(results["audio_events"], file, indent=4)

    # Export candidate results for each strategy
    for strategy in ["audio_speech", "multimodal_activity"]:
        strategy_results = results[strategy]

        strategy_dir = output_dir / strategy
        strategy_dir.mkdir(parents=True, exist_ok=True)

        strategy_results["candidates"] and None

        with open(strategy_dir / "candidates.json", "w") as file:
            json.dump(
                strategy_results["candidates"],
                file,
                indent=4
            )

        strategy_results["features"].to_csv(
            strategy_dir / "features.csv",
            index=False
        )

        strategy_results["ranked"].to_csv(
            strategy_dir / "ranked_candidates.csv",
            index=False
        )

    # Export basic run metadata
    metadata = {
        "video_path": results["video_path"],
        "video_duration": results["video_duration"],
        "audio_path": results["audio_path"],
        "audio_event_count": len(results["audio_events"]),
        "speech_block_count": len(results["speech_blocks"]),
        "audio_speech_candidate_count": len(
            results["audio_speech"]["candidates"]
        ),
        "multimodal_activity_candidate_count": len(
            results["multimodal_activity"]["candidates"]
        )
    }

    with open(output_dir / "run_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    return metadata
