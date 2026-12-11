"""Build candidate features for text and tree models."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from src.domain import Candidate, Dialogue, Message
from src.extraction.candidates import BUDGET_BEFORE, PLACEHOLDER, extract_candidates

TOKEN = re.compile(r"\w+")
DIGITS = re.compile(r"\d+")
CLOCK = re.compile(r"(?:[01]?\d|2[0-3])\.[0-5]\d")
TIME_PREPOSITION = re.compile(r"\b(?:в|на|к)\s*$", re.IGNORECASE)
SCHEDULING = re.compile(
    r"\b(?:во сколько|(?:в|на) какое время|какого числа|на какой день|когда|просмотр\w*|посмотр\w*"
    r"|встреч\w*|сегодня|завтра|утром|вечером|понедельник|вторник|среду|четверг|пятницу|субботу|воскресенье)\b",
    re.IGNORECASE,
)
NON_PRICE_QUESTION = re.compile(
    r"\b(?:сколько(?:\s+(?:вам|ему|ей|реб[её]нку))?\s+лет|со скольки лет|от скольки лет|"
    r"како(?:й|го) возраст\w*|во сколько|(?:в|на) какое время|какого числа|на какой день|"
    r"(?:на\s+)?како(?:й|го) (?:айфон\w*|iphone\w*|телефон\w*|размер\w*|год\w*)|какая модель)\b",
    re.IGNORECASE,
)
REFERENCE = re.compile(
    r"\b(?:покупал[аи]?|купил[аи]?|покупали|наш[её]л[аи]?|у (?:других|другого)|"
    r"обычно (?:стоит|просят)|(?:на )?авито стоят|рыночная цена)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Features:
    structured: dict[str, str | float | int]
    context: str
    history: str


@dataclass(frozen=True, slots=True)
class PreparedDialogue:
    row: Dialogue
    candidates: list[Candidate]
    features: list[Features]


def dialogue_features(
    vertical: str, messages: tuple[Message, ...], candidates: list[Candidate]
) -> list[Features]:
    amounts = {
        (candidate.message, candidate.start): candidate.value
        for candidate in candidates
        if not candidate.excluded
    }
    max_amount = math.log1p(max(amounts.values(), default=0))
    mentions = Counter(amounts.values())
    marked_max = max(
        (
            candidate.value
            for candidate in candidates
            if not candidate.excluded and (candidate.offer_before or candidate.offer_after)
        ),
        default=0,
    )
    preceding_turns = {}
    for index in {candidate.message for candidate in candidates}:
        previous = messages[max(0, index - 2) : index]
        seller_text = " ".join(message.text[-160:] for message in previous if message.side)
        history = " ".join(
            f"{'продавец' if message.side else 'покупатель'} {PLACEHOLDER.sub(' ', message.text[-160:])}"
            for message in previous
        )
        preceding_turns[index] = (seller_text, DIGITS.sub("0", history or "начало диалога"))

    features = []
    for candidate in candidates:
        left_tokens = TOKEN.findall(candidate.before)
        right_tokens = TOKEN.findall(candidate.after)
        amount = math.log1p(candidate.value)
        seller_text, history = preceding_turns[candidate.message]
        local_text = f"{candidate.before} {candidate.after}"
        short_reply = candidate.standalone and not candidate.unit and candidate.value <= 120
        clock_in_context = (
            CLOCK.fullmatch(candidate.text)
            and TIME_PREPOSITION.search(candidate.before)
            and SCHEDULING.search(f"{local_text} {seller_text}")
        )
        structured = {
            "vertical": vertical,
            "kind": candidate.kind,
            "unit": candidate.unit,
            "written_format": DIGITS.sub("0", candidate.text.lower())
            if candidate.kind == "digits"
            else "словами",
            "left_word": left_tokens[-1] if left_tokens else "",
            "right_word": right_tokens[0] if right_tokens else "",
            "offer_before": int(candidate.offer_before),
            "offer_after": int(candidate.offer_after),
            "market_before": int(candidate.market_before),
            "standalone": int(candidate.standalone),
            "excluded": int(candidate.excluded),
            "longest": int(candidate.longest),
            "range": int(candidate.is_range),
            "short_reply_to_non_price_question": int(
                short_reply and bool(NON_PRICE_QUESTION.search(seller_text))
            ),
            "clock_in_context": int(bool(clock_in_context)),
            "budget": int(bool(BUDGET_BEFORE.search(candidate.before))),
            "reference": int(bool(REFERENCE.search(local_text))),
            "length": len(candidate.text),
            "trailing_dot": int(candidate.text.endswith(".")),
            "starts_uppercase": int(candidate.text[0].isupper()),
            "digit_groups": len(DIGITS.findall(candidate.text)),
            "decimal_separator": int("." in candidate.text or "," in candidate.text),
            "log_amount": amount,
            "log_gap_to_max": max_amount - amount,
            "log_gap_to_marked_max": math.log1p(marked_max) - amount,
            "log_amount_mentions": math.log1p(mentions[candidate.value]),
            "log_offer_count": math.log1p(len(amounts)),
            "position": candidate.message / max(1, len(messages) - 1),
            "left_two": " ".join(left_tokens[-2:]),
            "right_two": " ".join(right_tokens[:2]),
        }
        context = f"{candidate.before} <сумма> {candidate.after}"
        features.append(Features(structured, DIGITS.sub("0", context), history))
    return features


def prepare(
    rows: list[Dialogue],
    *,
    include_reverse_thousands: bool = False,
    prefer_offer_nearby: bool = False,
    include_extended_formats: bool = False,
) -> list[PreparedDialogue]:
    prepared = []
    for row in rows:
        candidates = extract_candidates(
            row.messages,
            include_reverse_thousands=include_reverse_thousands,
            prefer_offer_nearby=prefer_offer_nearby,
            include_extended_formats=include_extended_formats,
        )
        features = dialogue_features(row.vertical, row.messages, candidates)
        prepared.append(PreparedDialogue(row, candidates, features))
    return prepared
