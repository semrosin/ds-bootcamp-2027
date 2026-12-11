"""Resolve alternate spellings and select the highest eligible offer."""

from src.domain import NONE, Candidate


def select_price(candidates: list[Candidate], scores: list[float], threshold: float) -> str:
    # Variants of one amount share a start offset and differ only in their ending.
    accepted = {}
    for candidate, score in zip(candidates, scores, strict=True):
        if candidate.excluded or score < threshold:
            continue
        key = (candidate.message, candidate.start)
        if key not in accepted or (score, candidate.end) > (accepted[key][1], accepted[key][0].end):
            accepted[key] = (candidate, score)
    if not accepted:
        return NONE
    candidate, _ = max(accepted.values(), key=lambda item: (item[0].value, item[1]))
    return candidate.text


def predict_rules(candidates: list[Candidate]) -> str:
    scores = [
        float(
            candidate.longest
            and (
                candidate.offer_before
                or candidate.offer_after
                or (candidate.standalone and (bool(candidate.unit) or candidate.market_before))
            )
        )
        for candidate in candidates
    ]
    return select_price(candidates, scores, threshold=1.0)
