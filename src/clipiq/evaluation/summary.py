import pandas as pd


def build_evaluation_summary(annotations, ranked_candidates):
    """
    Combine human annotations with ranked candidate results.
    """

    annotation_df = pd.DataFrame(annotations)
    candidate_df = ranked_candidates.copy()

    if annotation_df.empty:
        raise ValueError("No annotations were provided.")

    if candidate_df.empty:
        raise ValueError("No ranked candidates were provided.")

    if "candidate_id" not in annotation_df.columns:
        raise ValueError("Annotations must contain candidate_id.")

    if "candidate_id" not in candidate_df.columns:
        raise ValueError("Ranked candidates must contain candidate_id.")

    if "label" not in annotation_df.columns:
        raise ValueError("Annotations must contain label.")

    summary = candidate_df.merge(
        annotation_df,
        on="candidate_id",
        how="left"
    )

    summary["is_highlight"] = (
        summary["label"].isin(["highlight", "strong_highlight"])
    ).astype(int)

    return summary
