"""Find price candidates without changing the text of the buyer's messages."""

import re
from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal

from src.domain import Candidate, Message

from .amounts import (
    CASH_AFTER,
    EXCLUDE_AFTER,
    EXPLICIT_MILLION_END,
    GROUPED_MILLION_TAIL,
    HORIZONTAL,
    SHORT_MILLION_TAIL,
    Amount,
    comparable_range_values,
    find_amounts,
    number_value,
    with_units,
)

PLACEHOLDER = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[dD][89a-fA-F][0-9a-fA-F]{2}")
NON_PRICE_TOKEN = re.compile(rf"{PLACEHOLDER.pattern}|(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)")
RANGE = re.compile(rf"{HORIZONTAL}*(?:[-–—…]|\.\.\.|до){HORIZONTAL}*", re.IGNORECASE)
OFFER_TOKEN = re.compile(r"\w+")
REVERSE_THOUSANDS = re.compile(
    rf"\bтысяч(?:а|и)?{HORIZONTAL}+(?P<number>\d{{1,3}}(?:[.,]\d+)?)(?!\w|[.,]\d)",
    re.IGNORECASE,
)
CLAUSE_BOUNDARY = re.compile(r"[!?;\r\n]|[.,](?!\d)")
OFFER_BEFORE = re.compile(
    r"(?:\b(?:за|до|дам|даю|могу|предложу|предлагаю|заплачу|есть)\s*[:=]?\s*"
    r"|\b(?:бюджет\w*|максимум\w*|потолок|договоримся|готов\w*|рассчитываю|могу предложить"
    r"|не\s+(?:больше|более|дороже|выше))"
    r"\s*(?:у меня|в районе|на|до|за|только|не больше|купить|заплатить)?\s*[:=]?\s*)$",
    re.IGNORECASE,
)
BUDGET_BEFORE = re.compile(
    r"\bбюджет(?:\s+на\s+[^:?!]{1,35})?(?:\s+(?:от|до))?\s*[:=]?\s*$", re.IGNORECASE
)
OFFER_AFTER = re.compile(
    r"^\s*(?:с доставкой\s+|сегодня\s+|завтра\s+|не\s+)?"
    r"(?:забер\w*|забирать|забрать|возьм\w*|взять|куп\w*|отдад\w*|отдать|уступ\w*"
    r"|продад\w*|продать|соглас\w*|устро\w*|готов\w*|могу|норм\w*|подойд\w*|можно|предлага\w*)\b",
    re.IGNORECASE,
)
MARKET = re.compile(r"торг|цен[ауеыой]|дешевле|дорого|отдам|уступ|бюджет", re.IGNORECASE)
EXCLUDE_BEFORE = re.compile(
    r"\b(?:скидк\w*|доставк\w*|доплат\w*|предоплат\w*|залог\w*|комисси\w*|пробег\w*)"
    r"(?:\s+(?:в|на|за|до|будет|стоит|рублей|составит))?\s*[:=]?\s*$",
    re.IGNORECASE,
)
WITH_DELIVERY = re.compile(r"\bс\s+доставк(?:ой|ою)\s+за\s*$", re.IGNORECASE)
REJECT_BEFORE = re.compile(
    r"\bне\s+(?:куплю|покупаю|возьму|заберу|буду\s+(?:покупать|брать)|"
    r"(?:готова?|могу)(?:\s+(?:покупать|купить|платить|заплатить|брать))?)\s+(?:за|по)\s*$",
    re.IGNORECASE,
)
REJECT_AFTER = re.compile(
    r"^\s*(?:дорого|не\s+(?:готова?|могу|возьму|надо|подойд\w*))\b", re.IGNORECASE
)
PAST_FIND_OR_PURCHASE = r"(?:наш(?:[её]л|ла|ли)|купил[аи]?|покупал[аи]?)"
PAST_PRICE_BEFORE = re.compile(rf"\b{PAST_FIND_OR_PURCHASE}(?:\s+уже)?\s+за$")
PAST_PRICE_AFTER = re.compile(rf"^(?:я\s+)?(?:уже\s+)?{PAST_FIND_OR_PURCHASE}\b")
PRICE_PREPOSITION = re.compile(r"\bза$")
CONDITIONAL = re.compile(r"\bбы\b")


def mask_non_prices(text: str) -> str:
    """Mask placeholders and clock times without shifting source offsets."""
    return NON_PRICE_TOKEN.sub(lambda match: "?" * len(match.group()), text)


def message_candidates(
    source: str,
    message: int,
    market_before: bool,
    include_words: bool,
    *,
    include_reverse_thousands: bool = False,
    extended_formats: bool = False,
) -> list[Candidate]:
    text = mask_non_prices(source)
    amounts = find_amounts(text, include_words, extended_formats=extended_formats)
    candidates = amount_candidates(source, text, message, market_before, amounts)
    if not include_reverse_thousands:
        return candidates

    expanded = amounts.copy()
    for match in REVERSE_THOUSANDS.finditer(text):
        overlapping = [a for a in expanded if a.start < match.end() and a.end > match.start()]
        if any(a.start < match.start() or a.end > match.end() for a in overlapping):
            continue
        value = Decimal(match["number"].replace(",", ".")) * 1_000
        expanded = [a for a in expanded if a not in overlapping]
        expanded.append(
            with_units(
                text,
                match.start(),
                match.end(),
                value,
                "digits",
                1_000,
                extended_formats=extended_formats,
            )
        )
    if expanded == amounts:
        return candidates

    existing = {(c.start, c.end) for c in candidates}
    expanded.sort(key=lambda amount: amount.start)
    candidates.extend(
        c
        for c in amount_candidates(source, text, message, market_before, expanded)
        if (c.start, c.end) not in existing and REVERSE_THOUSANDS.match(c.text)
    )
    return sorted(candidates, key=lambda c: (c.start, c.end))


def amount_candidates(
    source: str,
    text: str,
    message: int,
    market_before: bool,
    amounts: list[Amount],
) -> list[Candidate]:
    candidates = []
    index = 0
    while index < len(amounts):
        amount = amounts[index]
        context_start, context_end = amount.start, amount.end
        value = amount.value
        is_range = False
        if index + 1 < len(amounts):
            next_amount = amounts[index + 1]
            if RANGE.fullmatch(text[amount.end : next_amount.start]):
                left, right = comparable_range_values(amount, next_amount)
                context_end = next_amount.end
                if right >= left:
                    amount, value = next_amount, right
                else:
                    value = left
                is_range = True
                index += 1
        index += 1

        before = CLAUSE_BOUNDARY.split(text[max(0, context_start - 90) : context_start].rstrip())[
            -1
        ]
        after = CLAUSE_BOUNDARY.split(text[context_end : context_end + 90], maxsplit=1)[0]
        before = before.strip().lower()
        after = after.strip().lower()
        standalone = not before.strip(" :–-=") and not after.strip(" :–-=")
        offer_before = bool(OFFER_BEFORE.search(before) or BUDGET_BEFORE.search(before)) or (
            is_range and (before == "от" or before.endswith(" от"))
        )
        offer_after = bool(OFFER_AFTER.match(after))
        non_price_subject = EXCLUDE_BEFORE.search(before) and not WITH_DELIVERY.search(before)
        excluded = bool(
            non_price_subject
            or EXCLUDE_AFTER.match(after)
            or REJECT_BEFORE.search(before)
            or REJECT_AFTER.match(after)
        )
        candidates.extend(
            Candidate(
                message,
                amount.start,
                end,
                source[amount.start : end],
                value,
                amount.kind,
                amount.unit,
                before,
                after,
                offer_before,
                offer_after,
                market_before,
                standalone,
                excluded,
                end == amount.end,
                is_range,
            )
            for end in amount.ends
        )
    return candidates


def prefer_proposal_amounts(text: str, candidates: list[Candidate]) -> list[Candidate]:
    """Keep distinct offers and prefer the amounts linked to nearby proposal words."""
    if not any(c.offer_before and c.offer_after for c in candidates):
        return candidates

    mentions: dict[int, Candidate] = {}
    for candidate in candidates:
        if candidate.excluded or is_past_price(candidate):
            continue
        previous = mentions.get(candidate.start)
        if previous is None or candidate.end > previous.end:
            mentions[candidate.start] = candidate
    if len(mentions) < 2:
        return candidates

    masked = mask_non_prices(text)
    boundaries = [match.start() for match in CLAUSE_BOUNDARY.finditer(masked)]
    clauses: dict[int, list[Candidate]] = defaultdict(list)
    for candidate in mentions.values():
        clauses[bisect_right(boundaries, candidate.start)].append(candidate)
    anchors: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for token in OFFER_TOKEN.finditer(masked):
        if not token.group().isdigit() and OFFER_AFTER.match(masked[token.start() :]):
            anchors[bisect_right(boundaries, token.start())].append(token.span())

    distant = set()
    for clause, amounts in clauses.items():
        starts = {candidate.start for candidate in amounts}
        direct = {
            candidate.start
            for candidate in candidates
            if candidate.start in starts and candidate.offer_before and candidate.offer_after
        }
        if len(amounts) < 2 or not direct:
            continue
        linked = set()
        for start, end in anchors[clause]:
            distances = {}
            for candidate in amounts:
                if candidate.end <= start:
                    gap = masked[candidate.end : start]
                elif candidate.start >= end:
                    gap = masked[end : candidate.start]
                else:
                    continue
                distances[candidate.start] = len(OFFER_TOKEN.findall(gap))
            if distances:
                nearest = min(distances.values())
                linked.update(
                    offset for offset, distance in distances.items() if distance == nearest
                )
        if direct & linked:
            distant.update(starts - linked)
    return [
        c for c in candidates if c.start not in distant or c.unit or c.offer_before or c.offer_after
    ]


def compose_million_candidates(
    source: str,
    candidates: list[Candidate],
    include_words: bool,
) -> list[Candidate]:
    prefixes = [c for c in candidates if EXPLICIT_MILLION_END.search(c.text) and not c.excluded]
    if not prefixes:
        return []
    text = mask_non_prices(source)
    existing = {(c.start, c.end) for c in candidates}
    additions = []
    for candidate in prefixes:
        prefix = find_amounts(candidate.text, include_words)
        if len(prefix) != 1 or prefix[0].value <= 0 or prefix[0].value % 1_000_000:
            continue
        grouped = GROUPED_MILLION_TAIL.match(text, candidate.end)
        short = SHORT_MILLION_TAIL.match(text, candidate.end)
        if grouped:
            tail_end = grouped.end()
            tail_value = number_value(grouped[1], has_scale=False)
        elif short:
            tail_end = short.end()
            tail_value = Decimal(short["number"]) * 1_000
            after = text[tail_end:]
            clause = CLAUSE_BOUNDARY.split(after, maxsplit=1)[0].strip()
            if not (
                short["scale"] or not clause or OFFER_AFTER.match(after) or CASH_AFTER.match(after)
            ):
                continue
        else:
            continue
        if not 0 < tail_value < 1_000_000 or EXCLUDE_AFTER.match(text[tail_end:]):
            continue
        amount = with_units(
            text,
            candidate.start,
            tail_end,
            prefix[0].value + tail_value,
            candidate.kind,
            1_000_000,
        )
        units = prefix[0].unit
        if amount.unit != "scale_words":
            units = f"{units} {amount.unit}".strip()
        composed = Amount(
            amount.start, amount.ends, amount.value, amount.kind, units, amount.multiplier
        )
        for variant in amount_candidates(
            source, text, candidate.message, candidate.market_before, [composed]
        ):
            key = variant.start, variant.end
            if key not in existing:
                additions.append(variant)
                existing.add(key)
    return additions


def extract_candidates(
    messages: tuple[Message, ...],
    *,
    include_words: bool = True,
    include_reverse_thousands: bool = False,
    prefer_offer_nearby: bool = False,
    include_extended_formats: bool = False,
) -> list[Candidate]:
    def parse(index: int, *, extended: bool = False) -> list[Candidate]:
        text = messages[index].text
        market_before = index > 0 and bool(MARKET.search(messages[index - 1].text))
        found = message_candidates(
            text,
            index,
            market_before,
            include_words,
            include_reverse_thousands=include_reverse_thousands,
            extended_formats=extended,
        )
        return prefer_proposal_amounts(text, found) if prefer_offer_nearby else found

    candidates = []
    for index, message in enumerate(messages):
        if message.side:
            continue
        offers = parse(index)
        if include_extended_formats:
            extended = parse(index, extended=True)
            extended.extend(compose_million_candidates(message.text, extended, include_words))
            # Keep the original features when both parsers find the same span.
            existing = {(c.start, c.end) for c in offers}
            additions = [c for c in extended if (c.start, c.end) not in existing]
            if additions:
                offers.extend(additions)
                offers.sort(key=lambda c: (c.start, c.end))
        candidates.extend(offers)
    return candidates


def is_past_price(candidate: Candidate) -> bool:
    before, after = candidate.before, candidate.after
    past_transaction = PAST_PRICE_BEFORE.search(before) or (
        PRICE_PREPOSITION.search(before) and PAST_PRICE_AFTER.match(after)
    )
    return bool(past_transaction and not (CONDITIONAL.search(before) or CONDITIONAL.search(after)))
