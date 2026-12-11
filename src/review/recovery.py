"""Recover previously excluded offers and check restored prices for delivery fees."""

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.domain import NONE
from src.extraction.amounts import EXCLUDE_AFTER
from src.extraction.candidates import EXCLUDE_BEFORE, REJECT_AFTER, REJECT_BEFORE, is_past_price

from .context import sigmoid_input

RECOVERY_THRESHOLD = 0.3


def excluded_candidates(item, scores):
    best = max(scores, default=0)
    for candidate, score, features in zip(item.candidates, scores, item.features, strict=True):
        if not candidate.excluded or is_past_price(candidate):
            continue
        yield (
            candidate.text,
            {
                **features.structured,
                "candidate_logit": sigmoid_input(score),
                "best_score_gap": score - best,
                "reject_after": int(bool(REJECT_AFTER.match(candidate.after))),
                "reject_before": int(bool(REJECT_BEFORE.search(candidate.before))),
                "exclude_after": int(bool(EXCLUDE_AFTER.match(candidate.after))),
                "exclude_before": int(bool(EXCLUDE_BEFORE.search(candidate.before))),
            },
        )


def fit_recovery(items, scores):
    fields, labels = [], []
    for item, group in zip(items, scores, strict=True):
        for text, features in excluded_candidates(item, group):
            fields.append(features)
            labels.append(int(text == item.row.target))
    if set(labels) != {0, 1}:
        return None
    model = make_pipeline(DictVectorizer(), LogisticRegression(alpha=1, max_iter=500))
    return model.fit(fields, labels)


def recover_predictions(model, predictions, items, scores):
    candidates = [
        (item.row.chat_id, text, features)
        for item, group in zip(items, scores, strict=True)
        if predictions[item.row.chat_id] == NONE
        for text, features in excluded_candidates(item, group)
    ]
    if not candidates:
        return predictions
    probabilities = model.predict_proba([features for _, _, features in candidates])[:, 1]
    best = {}
    for (chat_id, text, _), probability in zip(candidates, probabilities, strict=True):
        if probability >= RECOVERY_THRESHOLD:
            best[chat_id] = max(best.get(chat_id, (0, "")), (probability, text))
    return predictions | {chat_id: text for chat_id, (_, text) in best.items()}
