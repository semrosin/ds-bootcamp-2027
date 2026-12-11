"""Fit candidate classifiers and combine their scores in dialogue order."""

from dataclasses import dataclass

from src.domain import NONE

from .classifiers import CatBoostModel, TextModel
from .features import Features, PreparedDialogue


def training_examples(prepared: list[PreparedDialogue]) -> tuple[list[Features], list[int]]:
    """Skip positive dialogues when extraction missed the exact target span."""
    features, labels = [], []
    for item in prepared:
        candidate_labels = [int(candidate.text == item.row.target) for candidate in item.candidates]
        if item.row.target != NONE and not any(candidate_labels):
            continue
        features.extend(item.features)
        labels.extend(candidate_labels)
    if set(labels) != {0, 1}:
        raise ValueError("Training data needs both matching and nonmatching price candidates")
    return features, labels


def score_candidates(
    model: TextModel | CatBoostModel, prepared: list[PreparedDialogue]
) -> list[list[float]]:
    flat = model.predict([features for item in prepared for features in item.features])
    scores = []
    position = 0
    for item in prepared:
        end = position + len(item.candidates)
        scores.append(flat[position:end])
        position = end
    return scores


def blend_scores(
    text_scores: list[list[float]],
    catboost_scores: list[list[float]],
    text_weight: float,
) -> list[list[float]]:
    if text_weight == 1:
        return text_scores
    if text_weight == 0:
        return catboost_scores
    return [
        [
            (text_weight * text + (1 - text_weight) * cat)
            for text, cat in zip(text_row, cat_row, strict=True)
        ]
        for text_row, cat_row in zip(text_scores, catboost_scores, strict=True)
    ]


@dataclass(frozen=True, slots=True)
class Ensemble:
    text_weight: float
    text_model: TextModel | None
    catboost_model: CatBoostModel | None

    @classmethod
    def fit(cls, training: list[PreparedDialogue], text_weight: float) -> Ensemble:
        features, labels = training_examples(training)
        text = TextModel() if text_weight > 0 else None
        tree = CatBoostModel() if text_weight < 1 else None
        if text is not None:
            text.fit(features, labels)
        if tree is not None:
            tree.fit(features, labels)
        return cls(text_weight, text, tree)

    def score(self, items: list[PreparedDialogue]) -> list[list[float]]:
        text = score_candidates(self.text_model, items) if self.text_model is not None else []
        tree = (
            score_candidates(self.catboost_model, items) if self.catboost_model is not None else []
        )
        return blend_scores(text, tree, self.text_weight)
