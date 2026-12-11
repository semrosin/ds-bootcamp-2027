"""Build context shared by the checks for ambiguous and competing prices."""

import math
from dataclasses import dataclass

from src.domain import Candidate
from src.extraction.ranking import select_candidate
from src.modeling.features import PreparedDialogue


def selected(
    item: PreparedDialogue, scores: list[float], thresholds: dict[str, float], margin: float | None
) -> Candidate | None:
    return select_candidate(
        item.candidates, scores, thresholds[item.row.vertical], score_margin=margin
    )


def sigmoid_input(score: float) -> float:
    probability = max(0.0001, min(0.9999, score))
    return math.log(probability / (1 - probability))


@dataclass(frozen=True)
class Example:
    chat_id: str
    fields: dict
    current: str
    seller: str
    turns: str
    target: int | None
    chosen: bool
