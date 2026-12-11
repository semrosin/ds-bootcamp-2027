"""Check unmarked numbers against seller questions and explicit buyer intent."""

import math
import re

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.domain import NONE, Candidate, Dialogue
from src.extraction.candidates import is_past_price, message_candidates
from src.extraction.ranking import ranked_prices
from src.modeling.classifiers import feature_matrix
from src.modeling.features import Features

from .context import Example, selected, sigmoid_input

VETO_THRESHOLD = 0.4
NUMBERS = re.compile(r"\d+(?:[.,]\d+)?")
MENU_INDEX = re.compile(r"(?m)^\s*(\d+)[.)]\s+\S")
WORD = re.compile(r"\w+")
BUYER_INTENT = re.compile(
    r"\b(?:заберу|возьму|куплю|предлагаю|предложу|заплачу|дам|бюджет\w*|"
    r"готов[аы]?\s+(?:купить|забрать|взять|заплатить))"
    r"\s*(?:до|за|не больше|не более)?\s*[:=]?\s*$"
)


def verification_examples(items, scores, thresholds, margin, *, training: bool) -> list[Example]:
    result = []
    for item, group in zip(items, scores, strict=True):
        baseline = selected(item, group, thresholds, margin)
        if not training:
            if baseline is None or baseline.unit:
                continue
            if is_explicit_offer(baseline, item.row.messages[baseline.message].text):
                continue
        row = item.row
        target = row.target
        exact = [c for c in item.candidates if c.text == target]
        if training and target != NONE and not exact:
            continue
        eligible = {c for c, _ in ranked_prices(item.candidates, group)} if training else set()
        for i, (c, score) in enumerate(zip(item.candidates, group, strict=True)):
            good = any(
                c.text == gold.text
                or c.value == gold.value
                or (c.message, c.start) == (gold.message, gold.start)
                for gold in exact
            )
            if c.unit or c.excluded or is_past_price(c):
                continue
            # Extra examples only train the verifier. At prediction time it sees the selected span.
            if c is not baseline and (
                c not in eligible or (not good and score < thresholds[row.vertical])
            ):
                continue
            label = int(good) if target is not None else None
            result.append(
                build_example(row, c, item.features[i], score, label, chosen=c is baseline)
            )
    return result


def build_example(
    row: Dialogue,
    candidate: Candidate,
    features: Features,
    score: float,
    label: int | None,
    *,
    chosen: bool,
) -> Example:
    message = row.messages[candidate.message]
    prior = row.messages[max(0, candidate.message - 4) : candidate.message]
    nearby = row.messages[max(0, candidate.message - 2) : candidate.message + 3]
    previous_seller = next((turn for turn in reversed(prior) if turn.side), None)
    seller = previous_seller.text if previous_seller else ""
    seller_candidates = message_candidates(seller, 0, False, True) if seller else []
    repeated = any(
        other.value == candidate.value and not other.excluded for other in seller_candidates
    )
    menu = MENU_INDEX.findall(seller)
    menu_match = candidate.text.isdecimal() and candidate.text in menu
    fields = {
        **features.structured,
        "base_score": sigmoid_input(score),
        "num_words": math.log1p(len(WORD.findall(message.text))),
        "bare_reply": int(
            not WORD.search(message.text[: candidate.start] + message.text[candidate.end :])
        ),
        "question": int("?" in message.text),
        "preceding_seller_question": int("?" in seller),
        "repeat_seller_value": int(repeated),
        "repeat_seller_question": int(repeated and "?" in message.text),
        "seller_menu_index": int(menu_match),
        "seller_menu_length": math.log1p(len(menu)),
    }
    text = f"{message.text[max(0, candidate.start - 125) : candidate.start]} <сумма> {message.text[candidate.end : candidate.end + 125]}"
    surrounding = " ".join(
        ("продавец " if turn.side else "покупатель ") + turn.text[:200] for turn in nearby
    )
    return Example(
        row.chat_id,
        fields,
        NUMBERS.sub("0", text),
        NUMBERS.sub("0", seller[-500:]),
        NUMBERS.sub("0", surrounding),
        label,
        chosen,
    )


class Verifier:
    def __init__(self):
        self.encoder = DictVectorizer()
        self.current = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30_000)
        self.chars = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=2, max_features=35_000
        )
        self.seller = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20_000)
        self.turns = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25_000)
        self.classifier = LogisticRegression(alpha=0.8, max_iter=500)

    def design(self, rows, fitting):
        data = (
            (self.encoder, [r.fields for r in rows]),
            (self.current, [r.current for r in rows]),
            (self.chars, [r.current for r in rows]),
            (self.seller, [r.seller or "начало_диалога" for r in rows]),
            (self.turns, [r.turns for r in rows]),
        )
        return feature_matrix(data, fitting=fitting)

    def fit(self, examples):
        self.classifier.fit(
            self.design(examples, True),
            [r.target for r in examples],
            sample_weight=[1 if r.chosen else 0.5 for r in examples],
        )
        return self

    def score(self, examples):
        if not examples:
            return {}
        probabilities = self.classifier.predict_proba(self.design(examples, False))[:, 1]
        return dict(zip((row.chat_id for row in examples), probabilities, strict=True))


def is_explicit_offer(candidate: Candidate, message: str) -> bool:
    before = message[: candidate.start].strip().lower()
    after = message[candidate.end :].strip(" \r\n\t.,!?")
    return (
        (candidate.offer_before and candidate.offer_after)
        or (before == "за" and not after)
        or bool(BUYER_INTENT.search(candidate.before))
    )


def verify_predictions(model, predictions, items, scores, thresholds, margin):
    verification_rows = verification_examples(items, scores, thresholds, margin, training=False)
    probabilities = model.score(verification_rows)
    return predictions | {
        key: NONE for key, probability in probabilities.items() if probability < VETO_THRESHOLD
    }
