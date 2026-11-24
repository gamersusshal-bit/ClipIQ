from pathlib import Path

from clipiq.pipeline import process_video
from clipiq.evaluation.export import export_pipeline_results
from clipiq.media.batch_clips import export_top_clips


def run_clipiq(
    video_path,
    output_dir,
    model_name=None,
    top_k=5
):
    """
    Execute the complete ClipIQ workflow.

    Processes the video, exports analysis results,
    and extracts top-ranked clips from both strategies.
    """

    output_dir = Path(output_dir)

    analysis_dir = output_dir / "analysis"
    results_dir = output_dir / "results"
    clips_dir = output_dir / "clips"

    for directory in [analysis_dir, results_dir, clips_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    # 1. Process video
    if model_name is None:
        results = process_video(
            video_path=video_path,
            output_dir=analysis_dir
        )
    else:
        results = process_video(
            video_path=video_path,
            output_dir=analysis_dir,
            model_name=model_name
        )

    # 2. Export analysis results
    metadata = export_pipeline_results(
        results,
        results_dir
    )

    # 3. Extract top clips from both strategies
    audio_speech_clips = export_top_clips(
        video_path,
        results["audio_speech"]["ranked"],
        clips_dir / "audio_speech",
        top_k=top_k
    )

    activity_clips = export_top_clips(
        video_path,
        results["multimodal_activity"]["ranked"],
        clips_dir / "multimodal_activity",
        top_k=top_k
    )

    return {
        "metadata": metadata,
        "results": results,
        "exported_clips": {
            "audio_speech": audio_speech_clips,
            "multimodal_activity": activity_clips
        },
        "output_dir": str(output_dir)
    }
