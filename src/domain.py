"""Dialogue and price types shared by the processing stages."""

from dataclasses import dataclass
from decimal import Decimal

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")


@dataclass(frozen=True, slots=True)
class Message:
    side: bool
    text: str


@dataclass(frozen=True, slots=True)
class Dialogue:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str | None = None


@dataclass(frozen=True, slots=True)
class Candidate:
    message: int
    start: int
    end: int
    text: str
    value: Decimal
    kind: str
    unit: str
    before: str
    after: str
    offer_before: bool
    offer_after: bool
    market_before: bool
    standalone: bool
    excluded: bool
    longest: bool
    is_range: bool
