"""Resolve alternate spellings and select the highest eligible offer."""

from src.domain import NONE, Candidate

from .candidates import is_past_price


def ranked_prices(
    candidates: list[Candidate], scores: list[float], *, score_margin: float | None = None
) -> list[tuple[Candidate, float]]:
    # Variants of one amount share a start offset and differ only in their ending.
    accepted = {}
    for candidate, score in zip(candidates, scores, strict=True):
        if candidate.excluded or is_past_price(candidate):
            continue
        key = (candidate.message, candidate.start)
        if key not in accepted or (score, candidate.end) > (accepted[key][1], accepted[key][0].end):
            accepted[key] = (candidate, score)
    if not accepted:
        return []
    offers = accepted.values()
    if score_margin is not None:
        cutoff = max(score for _, score in offers) - score_margin
        offers = [item for item in offers if item[1] >= cutoff]
    return sorted(offers, key=lambda item: (item[0].value, item[1]), reverse=True)


def select_candidate(
    candidates: list[Candidate],
    scores: list[float],
    threshold: float,
    *,
    score_margin: float | None = None,
) -> Candidate | None:
    ranked = ranked_prices(candidates, scores, score_margin=score_margin)
    return next((candidate for candidate, score in ranked if score >= threshold), None)


def select_price(
    candidates: list[Candidate],
    scores: list[float],
    threshold: float,
    *,
    score_margin: float | None = None,
) -> str:
    candidate = select_candidate(candidates, scores, threshold, score_margin=score_margin)
    return candidate.text if candidate is not None else NONE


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
