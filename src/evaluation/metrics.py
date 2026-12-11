"""Compute exact-match F1 per vertical and macro-F1 across verticals."""

from dataclasses import dataclass

from src.domain import NONE, VERTICALS, Dialogue


@dataclass(slots=True)
class Counts:
    predicted: int = 0
    expected: int = 0
    correct: int = 0

    @property
    def f1(self) -> float:
        total = self.predicted + self.expected
        return 2 * self.correct / total if total else 0.0


@dataclass(frozen=True, slots=True)
class Evaluation:
    by_vertical: dict[str, Counts]

    @property
    def macro_f1(self) -> float:
        return sum(counts.f1 for counts in self.by_vertical.values()) / len(VERTICALS)


def evaluate(rows: list[Dialogue], predictions: dict[str, str]) -> Evaluation:
    counts = {vertical: Counts() for vertical in VERTICALS}
    for row in rows:
        if row.target is None:
            raise ValueError(f"Missing target for {row.chat_id}")
        predicted = predictions[row.chat_id]
        current = counts[row.vertical]
        current.predicted += predicted != NONE
        current.expected += row.target != NONE
        current.correct += predicted != NONE and predicted == row.target
    return Evaluation(counts)
