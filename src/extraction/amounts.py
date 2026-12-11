"""Parse numeric and spelled-out amounts, keeping their possible endings in the source text."""

import re
from dataclasses import dataclass
from decimal import Decimal

HORIZONTAL = r"[ \t\u00a0\u202f]"
THOUSANDS_SEPARATOR = r"[ \t\u00a0\u202f'’ʼ]"
NUMBER = re.compile(
    rf"(?:(?<!\w)|(?<=\bза)|(?<=\bдо))(?:\d{{1,3}}(?:{THOUSANDS_SEPARATOR}\d{{3}})+(?:[.,]\d+)?"
    r"|\d{1,3}(?:[.,]\d{3}){2,}|\d+(?:[.,]\d+)?)(?!\d)",
    re.IGNORECASE,
)
THOUSANDS_GROUP = re.compile(r"[1-9]\d{0,2}[.,]\d{3}")
SCALE = re.compile(
    rf"{HORIZONTAL}*(?P<unit>т\.?{HORIZONTAL}*р\.?|тысяч[а-яё]*|тыс\.?"
    rf"|млрд\.?|млн\.?|миллион[а-яё]*|миллиард[а-яё]*|мил\.?|лям(?:а|ов)?"
    rf"|(?<=\d)мл\.?|(?<=\d)м(?={HORIZONTAL}+\d{{3}}(?!\d))|[кk]|т\.?)(?!\w)",
    re.IGNORECASE,
)
MILLION_TAIL = re.compile(
    rf"{HORIZONTAL}+(\d{{3}})(?:{HORIZONTAL}*(?:тыс\.?|[ткk]))?(?!\w)", re.IGNORECASE
)
CURRENCY = re.compile(
    rf"{HORIZONTAL}*(?P<unit>руб(?:л(?:ь|я|ей|ем|ю|ях|ями|ям))?\.?|рэ|р\.?"
    r"|евро|доллар[а-яё]*|[₽$€₸])(?![а-яёa-z])",
    re.IGNORECASE,
)
PREFIX_CURRENCY = re.compile(rf"[₽$€₸]{HORIZONTAL}*$")
PAYMENT_TERMS = re.compile(
    rf"(?:{HORIZONTAL}+(?:в|за){HORIZONTAL}+месяц|{HORIZONTAL}*/{HORIZONTAL}*мес\.?"
    rf"|{HORIZONTAL}*\+{HORIZONTAL}*(?:к\.?{HORIZONTAL}*у\.?|коммунал[а-яё]*))(?!\w)",
    re.IGNORECASE,
)
WORD = re.compile(r"\b[а-яё]+\b", re.IGNORECASE)
WORD_SPACE = re.compile(rf"{HORIZONTAL}+")
WORD_VALUES = {
    form: Decimal(value)
    for value, forms in (
        (0, "ноль нуль нуля"),
        (1, "один одна одну одного одной"),
        (2, "два две двух"),
        (3, "три трёх трех"),
        (4, "четыре четырёх четырех"),
        (5, "пять пяти"),
        (6, "шесть шести"),
        (7, "семь семи"),
        (8, "восемь восьми"),
        (9, "девять девяти"),
        (10, "десять десяти"),
        (11, "одиннадцать"),
        (12, "двенадцать"),
        (13, "тринадцать"),
        (14, "четырнадцать"),
        (15, "пятнадцать"),
        (16, "шестнадцать"),
        (17, "семнадцать"),
        (18, "восемнадцать"),
        (19, "девятнадцать"),
        (20, "двадцать двадцати"),
        (30, "тридцать тридцати"),
        (40, "сорок сорока"),
        (50, "пятьдесят пятидесяти полтинник"),
        (60, "шестьдесят"),
        (70, "семьдесят"),
        (80, "восемьдесят"),
        (90, "девяносто"),
        (100, "сто ста сотня сотню сотен сотни сотка сотку соток"),
        (200, "двести двухсот"),
        (250, "двестиписят"),
        (300, "триста трёхсот трехсот"),
        (400, "четыреста"),
        (500, "пятьсот пятисот"),
        (600, "шестьсот"),
        (700, "семьсот"),
        (800, "восемьсот"),
        (900, "девятьсот"),
        ("0.5", "пол"),
        ("1.5", "полтора полторы полутора"),
    )
    for form in forms.split()
}
WORD_SCALES = {
    form: value
    for value, forms in (
        (1_000, "тысяча тысячи тысячу тысяч тысяче тысячей тысячам"),
        (1_000_000, "миллион миллиона миллионов миллиону лям ляма лямов"),
        (1_000_000_000, "миллиард миллиарда миллиардов"),
    )
    for form in forms.split()
}
EXCLUDE_AFTER = re.compile(
    r"^\s*(?:%|(?:числа|лет|год(?:а|ов)?|года\s+выпуска|км|шт|метр\w*|см|мм|"
    r"января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\b"
    r"|(?:за|на)\s+(?:доставк\w*|доплат\w*|скидк\w*)\b|(?:скидк\w*|доплат\w*)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Amount:
    start: int
    ends: tuple[int, ...]
    value: Decimal
    kind: str
    unit: str
    multiplier: int

    @property
    def end(self) -> int:
        return self.ends[-1]


def number_value(raw: str, *, has_scale: bool) -> Decimal:
    value = re.sub(THOUSANDS_SEPARATOR, "", raw)
    if value.count(".") + value.count(",") >= 2 or (
        not has_scale and THOUSANDS_GROUP.fullmatch(value)
    ):
        value = value.replace(".", "").replace(",", "")
    return Decimal(value.replace(",", "."))


def scale_value(unit: str) -> int:
    if unit.startswith(("млрд", "миллиард")):
        return 1_000_000_000
    if unit.rstrip(".") in {"м", "мл"} or unit.startswith(("млн", "мил", "лям")):
        return 1_000_000
    return 1_000


def with_units(
    text: str, start: int, end: int, value: Decimal, kind: str, multiplier: int = 1
) -> Amount:
    ends = {end}
    units = []
    scale = SCALE.match(text, end) if multiplier == 1 else None
    if scale:
        unit = scale["unit"].lower()
        multiplier = scale_value(unit)
        value *= multiplier
        end = scale.end()
        ends.add(end)
        units.append(unit)
        if unit.endswith("."):
            ends.add(end - 1)
        if multiplier == 1_000_000 and value % multiplier == 0:
            tail = MILLION_TAIL.match(text, end)
            if tail and not EXCLUDE_AFTER.match(text[tail.end() :]):
                value += Decimal(tail[1]) * 1_000
                end = tail.end()
                ends.update((tail.end(1), end))

    currency = CURRENCY.match(text, end)
    if currency:
        unit = currency["unit"].lower()
        units.append(unit)
        end = currency.end()
        ends.add(end)
        if unit.endswith("."):
            ends.add(end - 1)

    prefix = PREFIX_CURRENCY.search(text[:start])
    if prefix:
        start = prefix.start()
        units.insert(0, prefix.group().strip())
    payment_terms = PAYMENT_TERMS.match(text, end)
    if payment_terms:
        ends.add(payment_terms.end())
        units.append(payment_terms.group().strip().lower())
    if not units and multiplier != 1:
        units.append("scale_words")

    return Amount(start, tuple(sorted(ends)), value, kind, " ".join(units), multiplier)


def word_value(tokens: list[str]) -> tuple[Decimal, int]:
    total = current = Decimal(0)
    multiplier = 1
    for token in tokens:
        if token in WORD_SCALES:
            multiplier = WORD_SCALES[token]
            total += (current or 1) * multiplier
            current = Decimal(0)
        else:
            current += WORD_VALUES[token]
    return total + current, multiplier


def word_amounts(text: str) -> list[Amount]:
    amounts = []
    tokens = list(WORD.finditer(text))
    index = 0
    while index < len(tokens):
        first = tokens[index]
        token = first.group().lower()
        if token not in WORD_VALUES and token not in WORD_SCALES:
            index += 1
            continue
        words = [token]
        last = first
        index += 1
        while index < len(tokens):
            next_token = tokens[index]
            token = next_token.group().lower()
            if token not in WORD_VALUES and token not in WORD_SCALES:
                break
            if not WORD_SPACE.fullmatch(text[last.end() : next_token.start()]):
                break
            words.append(token)
            last = next_token
            index += 1
        value, multiplier = word_value(words)
        amounts.append(with_units(text, first.start(), last.end(), value, "words", multiplier))
    return amounts


def find_amounts(text: str, include_words: bool) -> list[Amount]:
    amounts = []
    for match in NUMBER.finditer(text):
        if amounts and match.start() < amounts[-1].end:
            continue
        value = number_value(match.group(), has_scale=bool(SCALE.match(text, match.end())))
        amounts.append(with_units(text, match.start(), match.end(), value, "digits"))
    if include_words:
        # A scale after digits already belongs to that numeric amount.
        numeric_spans = [(amount.start, amount.end) for amount in amounts]
        amounts.extend(
            amount
            for amount in word_amounts(text)
            if not any(start <= amount.start < end for start, end in numeric_spans)
        )
    return sorted(amounts, key=lambda amount: amount.start)


def comparable_range_values(left: Amount, right: Amount) -> tuple[Decimal, Decimal]:
    left_value, right_value = left.value, right.value
    if left.multiplier == 1 and right.multiplier != 1 and left_value < right.multiplier:
        left_value *= right.multiplier
    if right.multiplier == 1 and left.multiplier != 1 and right_value < left.multiplier:
        right_value *= left.multiplier
    return left_value, right_value
