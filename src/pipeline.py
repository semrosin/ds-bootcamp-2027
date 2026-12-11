"""Train once, evaluate on validation data and write the test predictions."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .data.io import load_datasets, write_submission
from .data.splits import clean_training, training_folds
from .domain import Dialogue
from .evaluation.report import report_validation
from .modeling.ensemble import Ensemble
from .modeling.features import PreparedDialogue, prepare
from .modeling.selection import Trial, select_trial
from .modeling.selection import predict as select_prices
from .review.workflow import OfferReview, fit_offer_review


@dataclass(frozen=True, slots=True)
class PricePredictor:
    trial: Trial
    model: Ensemble | None
    review: OfferReview | None

    def predict(self, prepared: list[PreparedDialogue]) -> dict[str, str]:
        if self.model is None:
            return select_prices(prepared)
        winner = self.trial
        scores = self.model.score(prepared)
        predictions = select_prices(
            prepared, scores, winner.thresholds, score_margin=winner.score_margin
        )
        if self.review is not None:
            predictions = self.review.apply(
                predictions, prepared, scores, winner.thresholds, winner.score_margin
            )
        return predictions


def fit(cleaned: list[Dialogue]) -> PricePredictor:
    folds = [prepare(fold) for fold in training_folds(cleaned)]
    winner = select_trial(folds)
    print(
        f"Selected: {winner.name}; thresholds={winner.thresholds}; score margin={winner.score_margin}",
        flush=True,
    )
    training = [item for fold in folds for item in fold]
    model = None
    review = None
    if winner.text_weight is not None:
        start = perf_counter()
        model = Ensemble.fit(training, winner.text_weight)
        print(
            f"Refit on all {len(cleaned)} cleaned training rows: {perf_counter() - start:.2f}s",
            flush=True,
        )
        review = fit_offer_review(cleaned, training, winner)
    return PricePredictor(winner, model, review)


def prepare_for_prediction(rows: list[Dialogue]) -> list[PreparedDialogue]:
    return prepare(
        rows,
        include_reverse_thousands=True,
        prefer_offer_nearby=True,
        include_extended_formats=True,
    )


def run(data_dir: Path, output: Path) -> None:
    train, validation, test = load_datasets(data_dir, output)
    cleaned, stats = clean_training(train, validation)
    print(
        f"Training cleanup: {stats.overlaps} overlapping, {stats.conflicts} conflicting, "
        f"{stats.duplicates} duplicate rows removed. Cleaned={len(cleaned)}.",
        flush=True,
    )

    predictor = fit(cleaned)
    prepared = prepare_for_prediction(validation)
    report_validation(validation, prepared, predictor.predict(prepared))

    predictions = predictor.predict(prepare_for_prediction(test))
    write_submission(output, test, predictions)
    print(f"Wrote {len(test)} predictions to {output}")
