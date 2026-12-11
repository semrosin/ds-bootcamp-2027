"""Choose model weights, score margins and per-vertical thresholds on held-out folds."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from time import perf_counter

from src.domain import NONE, VERTICALS
from src.evaluation.metrics import Counts, Evaluation, evaluate
from src.extraction.ranking import predict_rules, ranked_prices, select_price

from .classifiers import CatBoostModel, TextModel
from .ensemble import blend_scores, score_candidates, training_examples
from .features import Features, PreparedDialogue

THRESHOLDS = tuple(step / 40 for step in range(1, 40))
TEXT_WEIGHTS = (1.0, 0.0, 0.75, 0.5, 0.25)
SCORE_MARGINS = (None, 0.06)


@dataclass(frozen=True, slots=True)
class Trial:
    name: str
    evaluation: Evaluation
    text_weight: float | None = None
    score_margin: float | None = None
    thresholds: dict[str, float] | None = None


def predict(
    prepared: list[PreparedDialogue],
    scores: list[list[float]] | None = None,
    thresholds: dict[str, float] | None = None,
    *,
    score_margin: float | None = None,
) -> dict[str, str]:
    if scores is None:
        return {item.row.chat_id: predict_rules(item.candidates) for item in prepared}
    if thresholds is None:
        raise ValueError("Model predictions require a calibrated threshold for each vertical")
    return {
        item.row.chat_id: select_price(
            item.candidates,
            item_scores,
            thresholds[item.row.vertical],
            score_margin=score_margin,
        )
        for item, item_scores in zip(prepared, scores, strict=True)
    }


def tune_thresholds(
    prepared: list[PreparedDialogue],
    scores: list[list[float]],
    *,
    score_margin: float | None,
) -> tuple[dict[str, float], Evaluation]:
    expected = Counter(item.row.vertical for item in prepared if item.row.target != NONE)
    counts = {
        vertical: [Counts(expected=expected[vertical]) for _ in THRESHOLDS]
        for vertical in VERTICALS
    }
    for item, item_scores in zip(prepared, scores, strict=True):
        used = 0
        for candidate, score in ranked_prices(
            item.candidates, item_scores, score_margin=score_margin
        ):
            upper = bisect_right(THRESHOLDS, score)
            # A higher amount has already been selected for each lower threshold.
            for entry in counts[item.row.vertical][used:upper]:
                entry.predicted += 1
                entry.correct += candidate.text == item.row.target
            used = max(used, upper)
            if used == len(THRESHOLDS):
                break

    best = {
        vertical: max(zip(THRESHOLDS, entries, strict=True), key=lambda pair: (pair[1].f1, pair[0]))
        for vertical, entries in counts.items()
    }
    return (
        {vertical: threshold for vertical, (threshold, _) in best.items()},
        Evaluation({vertical: entry for vertical, (_, entry) in best.items()}),
    )


def timed_fit(
    model: TextModel | CatBoostModel, features: list[Features], labels: list[int]
) -> float:
    start = perf_counter()
    model.fit(features, labels)
    return perf_counter() - start


def report_trial(trial: Trial) -> None:
    vertical_scores = " ".join(f"{v}={trial.evaluation.by_vertical[v].f1:.6f}" for v in VERTICALS)
    print(
        f"{trial.name}: {vertical_scores} macro={trial.evaluation.macro_f1:.6f}",
        flush=True,
    )


def select_trial(folds: list[list[PreparedDialogue]]) -> Trial:
    text_scores, catboost_scores = [], []
    for index, held in enumerate(folds):
        fit = [item for other, fold in enumerate(folds) if index != other for item in fold]
        text_model, catboost_model = TextModel(), CatBoostModel()
        features, labels = training_examples(fit)
        text_time = timed_fit(text_model, features, labels)
        catboost_time = timed_fit(catboost_model, features, labels)
        print(
            f"Fold {index + 1}/{len(folds)}: training={len(fit)} held={len(held)} "
            f"logistic={text_time:.2f}s catboost={catboost_time:.2f}s",
            flush=True,
        )
        text_scores.extend(score_candidates(text_model, held))
        catboost_scores.extend(score_candidates(catboost_model, held))

    prepared = [item for fold in folds for item in fold]
    rules = evaluate([item.row for item in prepared], predict(prepared))
    trials = [Trial("Rules", rules)]
    report_trial(trials[0])
    for weight in TEXT_WEIGHTS:
        if weight == 1:
            name = "Logistic regression"
        elif weight == 0:
            name = "CatBoost"
        else:
            name = f"Blend ({weight:.0%} logistic, {1 - weight:.0%} CatBoost)"
        scores = blend_scores(text_scores, catboost_scores, weight)
        settings = []
        for margin in SCORE_MARGINS:
            thresholds, evaluation = tune_thresholds(prepared, scores, score_margin=margin)
            settings.append(Trial(name, evaluation, weight, margin, thresholds))
        best = max(settings, key=lambda trial: trial.evaluation.macro_f1)
        report_trial(best)
        trials.append(best)
    return max(trials, key=lambda trial: trial.evaluation.macro_f1)
