import pandas as pd


def compare_strategies(audio_speech_ranked, activity_ranked, top_k=5):
    """
    Compare the outputs of the two candidate-generation strategies.
    """

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    results = {}

    for name, candidates in [
        ("audio_speech", audio_speech_ranked),
        ("multimodal_activity", activity_ranked)
    ]:
        if candidates is None or candidates.empty:
            results[name] = {
                "candidate_count": 0,
                "average_duration": 0.0,
                "top_candidate_ids": []
            }
            continue

        if "candidate_id" not in candidates.columns:
            raise ValueError(
                f"{name} results must contain candidate_id."
            )

        if "duration" not in candidates.columns:
            raise ValueError(
                f"{name} results must contain duration."
            )

        top_candidates = candidates.head(top_k)

        results[name] = {
            "candidate_count": int(len(candidates)),
            "average_duration": float(
                candidates["duration"].mean()
            ),
            "top_candidate_ids": (
                top_candidates["candidate_id"].tolist()
            )
        }

    audio_top = set(results["audio_speech"]["top_candidate_ids"])
    activity_top = set(
        results["multimodal_activity"]["top_candidate_ids"]
    )

    results["top_k_overlap"] = {
        "shared_candidate_ids": sorted(audio_top & activity_top),
        "shared_count": len(audio_top & activity_top)
    }

    return results
