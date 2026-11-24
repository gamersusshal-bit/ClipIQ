from pathlib import Path

from clipiq.media.clips import extract_clip


def export_top_clips(
    video_path,
    ranked_candidates,
    output_dir,
    top_k=5
):
    """
    Extract the top-ranked candidate moments as separate video clips.
    """

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if ranked_candidates.empty:
        return []

    required_columns = {"candidate_id", "start", "end"}

    missing = required_columns - set(ranked_candidates.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    top_candidates = ranked_candidates.head(top_k)

    exported_clips = []

    for _, candidate in top_candidates.iterrows():
        candidate_id = candidate["candidate_id"]

        output_path = output_dir / f"highlight_{candidate_id}.mp4"

        extract_clip(
            video_path=video_path,
            start=float(candidate["start"]),
            end=float(candidate["end"]),
            output_path=output_path
        )

        exported_clips.append({
            "candidate_id": candidate_id,
            "start": float(candidate["start"]),
            "end": float(candidate["end"]),
            "output_path": str(output_path)
        })

    return exported_clips
