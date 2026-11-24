import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)


def evaluate_candidate_detection(y_true, y_pred):
    """
    Evaluate binary highlight detection.
    """

    return {
        "precision": float(precision_score(
            y_true, y_pred, zero_division=0
        )),
        "recall": float(recall_score(
            y_true, y_pred, zero_division=0
        )),
        "f1_score": float(f1_score(
            y_true, y_pred, zero_division=0
        ))
    }


def evaluate_candidate_ranking(y_true, ranking_scores):
    """
    Evaluate how well ranking scores order positive candidates.
    """

    if len(set(y_true)) < 2:
        raise ValueError(
            "Ranking evaluation requires both positive and negative labels."
        )

    return {
        "average_precision": float(
            average_precision_score(y_true, ranking_scores)
        )
    }


def precision_at_k(y_true, ranking_scores, k=5):
    """Calculate the proportion of relevant candidates in the top K."""

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    order = np.argsort(ranking_scores)[::-1][:k]

    if len(order) == 0:
        return 0.0

    return float(np.mean(np.asarray(y_true)[order]))
