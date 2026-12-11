"""Build context shared by the checks for ambiguous and competing prices."""

import math
import re
from dataclasses import dataclass

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.domain import Candidate
from src.extraction.ranking import select_candidate
from src.modeling.classifiers import feature_matrix
from src.modeling.features import PreparedDialogue

DIGITS = re.compile(r"\d+")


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


def amount_context(item, candidate):
    messages = item.row.messages
    text = messages[candidate.message].text
    current = f"{text[max(0, candidate.start - 100) : candidate.start]} <сумма> {text[candidate.end : candidate.end + 100]}"
    turns = messages[max(0, candidate.message - 3) : candidate.message]
    seller = next((message.text for message in reversed(turns) if message.side), "")
    return DIGITS.sub("0", current), DIGITS.sub("0", seller[-220:])


class CandidateContextModel:
    def __init__(self, *, compare_offers=False):
        self.encoder = DictVectorizer()
        self.current = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
        self.seller = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
        self.chars = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3)
        self.opponent = TfidfVectorizer(ngram_range=(1, 2), min_df=2) if compare_offers else None
        self.classifier = LogisticRegression(alpha=1, max_iter=500)

    def design(self, rows, fitting):
        columns = (
            (self.encoder, [row.fields for row in rows]),
            (self.current, [row.current for row in rows]),
            (self.seller, [row.seller for row in rows]),
            (self.chars, [row.current for row in rows]),
        )
        if self.opponent is not None:
            columns += ((self.opponent, [row.opponent for row in rows]),)
        return feature_matrix(columns, fitting=fitting)

    def fit(self, rows):
        self.classifier.fit(self.design(rows, True), [row.target for row in rows])
        return self

    def score(self, rows):
        scores = {}
        for row, probability in zip(rows, self.probabilities(rows), strict=True):
            scores[row.chat_id] = max(scores.get(row.chat_id, 0), probability)
        return scores

    def probabilities(self, rows):
        if not rows:
            return []
        return self.classifier.predict_proba(self.design(rows, False))[:, 1]
