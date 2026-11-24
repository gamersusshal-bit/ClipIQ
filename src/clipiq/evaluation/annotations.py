import json
from pathlib import Path


def save_annotations(annotations, output_path):
    """Save human-reviewed annotations as JSON."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(annotations, file, indent=4, ensure_ascii=False)

    return output_path


def load_annotations(input_path):
    """Load previously saved human annotations."""

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {input_path}"
        )

    with input_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def annotate_candidate(candidate_id, label, notes=""):
    """
    Create a human annotation for a candidate.

    Labels should follow a consistent convention across videos.
    """

    if label not in {"not_highlight", "highlight", "strong_highlight"}:
        raise ValueError("Invalid candidate label.")

    return {
        "candidate_id": candidate_id,
        "label": label,
        "notes": notes,
        "annotator": "human"
    }
