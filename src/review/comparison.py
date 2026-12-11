"""Compare the selected price with later, higher offers from the buyer."""

from dataclasses import dataclass

from src.extraction.candidates import is_past_price

from .context import CandidateContextModel, amount_context, selected, sigmoid_input

LATER_OFFER_THRESHOLD = 0.5


@dataclass(frozen=True)
class OfferPair:
    chat_id: str
    text: str
    target: int
    fields: dict
    current: str
    seller: str
    opponent: str


def offer_pairs(items, score_groups, thresholds, margin, *, training):
    for item, scores in zip(items, score_groups, strict=True):
        original = selected(item, scores, thresholds, margin)
        if original is None:
            continue
        index = item.candidates.index(original)
        original_fields = item.features[index].structured
        original_context, _ = amount_context(item, original)
        for candidate, score, features in zip(item.candidates, scores, item.features, strict=True):
            if candidate.excluded or is_past_price(candidate) or candidate.text == original.text:
                continue
            if (candidate.message, candidate.start) == (original.message, original.start):
                continue
            if not training and not (
                candidate.message > original.message
                and original.value < candidate.value <= 2 * original.value
            ):
                continue
            fields = {
                **features.structured,
                **{
                    f"diff_{key}": value - original_fields[key]
                    for key, value in features.structured.items()
                    if isinstance(value, (int, float))
                },
                "logit": sigmoid_input(score),
                "anchor_logit": sigmoid_input(scores[index]),
                "relative_turn": candidate.message - original.message,
                "same_turn": int(candidate.message == original.message),
                "anchor_before": int(original.offer_before),
                "anchor_after": int(original.offer_after),
                "same_value": int(candidate.value == original.value),
            }
            current, seller = amount_context(item, candidate)
            yield OfferPair(
                item.row.chat_id,
                candidate.text,
                int(candidate.text == item.row.target),
                fields,
                current,
                seller,
                original_context,
            )


def fit_later_offer(items, scores, thresholds, margin):
    rows = list(offer_pairs(items, scores, thresholds, margin, training=True))
    if {row.target for row in rows} != {0, 1}:
        return None
    return CandidateContextModel(compare_offers=True).fit(rows)


def prefer_later_offer(model, predictions, items, scores, thresholds, margin):
    pairs = list(offer_pairs(items, scores, thresholds, margin, training=False))
    best = {}
    for pair, probability in zip(pairs, model.probabilities(pairs), strict=True):
        if probability >= LATER_OFFER_THRESHOLD:
            best[pair.chat_id] = max(best.get(pair.chat_id, (0, "")), (probability, pair.text))
    return predictions | {key: text for key, (_, text) in best.items()}
