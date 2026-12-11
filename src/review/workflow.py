"""Fit the review stages on held-out scores and apply them in order."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

from sklearn.pipeline import Pipeline

from src.data.splits import training_folds
from src.domain import Dialogue
from src.modeling.ensemble import Ensemble
from src.modeling.features import PreparedDialogue
from src.modeling.selection import Trial

from .comparison import fit_later_offer, prefer_later_offer
from .context import CandidateContextModel
from .recovery import fit_delivery, fit_recovery, recover_predictions, verify_delivery
from .verification import Verifier, verification_examples, verify_predictions

SEEDS = (42, 137, 1729, 2027, 7331)


@dataclass(frozen=True)
class OfferReview:
    verifier: Verifier | None
    recovery: Pipeline | None
    delivery: CandidateContextModel | None
    later_offer: CandidateContextModel | None = None

    def apply(self, predictions, items, scores, thresholds, margin):
        if self.verifier is not None:
            predictions = verify_predictions(
                self.verifier, predictions, items, scores, thresholds, margin
            )
        if self.recovery is not None:
            recovered = recover_predictions(self.recovery, predictions, items, scores)
            if self.delivery is not None:
                recovered = verify_delivery(self.delivery, predictions, recovered, items, scores)
            predictions = recovered
        if self.later_offer is not None:
            predictions = prefer_later_offer(
                self.later_offer, predictions, items, scores, thresholds, margin
            )
        return predictions


def fit_offer_review(
    rows: list[Dialogue], prepared: list[PreparedDialogue], winner: Trial
) -> OfferReview:
    """Pool scores from models that did not train on the scored dialogues."""
    if winner.text_weight is None or winner.thresholds is None:
        raise ValueError("Offer review requires a calibrated model")
    by_id = {item.row.chat_id: item for item in prepared}
    observations = defaultdict(list)
    for seed in SEEDS:
        # Preserve the original 60/20 split. The fifth fold stays unused.
        parts = training_folds(rows, count=5, seed=seed)
        fitting = [by_id[row.chat_id] for part in parts[:3] for row in part]
        held = [by_id[row.chat_id] for row in parts[3]]
        scores = Ensemble.fit(fitting, winner.text_weight).score(held)
        for item, group in zip(held, scores, strict=True):
            observations[item.row.chat_id].append(group)
        print(f"Offer verifier split {seed}: scored {len(held)} held-out dialogues", flush=True)
    items = [by_id[row.chat_id] for row in rows if row.chat_id in observations]
    pooled = [
        [mean(values) for values in zip(*observations[item.row.chat_id], strict=True)]
        for item in items
    ]
    training = verification_examples(
        items, pooled, winner.thresholds, winner.score_margin, training=True
    )
    verifier = Verifier().fit(training) if {row.target for row in training} == {0, 1} else None
    recovery = fit_recovery(items, pooled)
    delivery = fit_delivery(items, pooled) if recovery is not None else None
    return OfferReview(
        verifier,
        recovery,
        delivery,
        fit_later_offer(items, pooled, winner.thresholds, winner.score_margin),
    )
