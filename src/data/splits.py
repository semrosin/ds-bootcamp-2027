"""Remove training overlaps and build reproducible stratified splits."""

import random
from collections import defaultdict
from dataclasses import dataclass

from src.domain import NONE, Dialogue

SEED = 42
VALIDATION_SEED = 2027
FOLD_COUNT = 3


@dataclass(frozen=True, slots=True)
class CleaningStats:
    overlaps: int
    conflicts: int
    duplicates: int


def clean_training(
    train: list[Dialogue], validation: list[Dialogue]
) -> tuple[list[Dialogue], CleaningStats]:
    validation_ids = {row.chat_id for row in validation}
    validation_payloads = {row.messages for row in validation}
    targets_by_id = defaultdict(set)
    targets_by_payload = defaultdict(set)
    for row in train:
        targets_by_id[row.chat_id].add(row.target)
        targets_by_payload[row.messages].add(row.target)

    overlaps = conflicts = duplicates = 0
    seen_ids, seen_payloads = set(), set()
    cleaned = []
    for row in train:
        if row.chat_id in validation_ids or row.messages in validation_payloads:
            overlaps += 1
        elif len(targets_by_id[row.chat_id]) > 1 or len(targets_by_payload[row.messages]) > 1:
            conflicts += 1
        elif row.chat_id in seen_ids or row.messages in seen_payloads:
            duplicates += 1
        else:
            seen_ids.add(row.chat_id)
            seen_payloads.add(row.messages)
            cleaned.append(row)
    return cleaned, CleaningStats(overlaps, conflicts, duplicates)


def shuffled_strata(rows: list[Dialogue], seed: int) -> list[list[Dialogue]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row.vertical, row.target != NONE].append(row)
    random_source = random.Random(seed)
    strata = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda row: row.chat_id)
        random_source.shuffle(group)
        strata.append(group)
    return strata


def training_folds(
    rows: list[Dialogue], *, count: int = FOLD_COUNT, seed: int = SEED
) -> list[list[Dialogue]]:
    folds = [[] for _ in range(count)]
    offset = 0
    for group in shuffled_strata(rows, seed):
        for index, row in enumerate(group, start=offset):
            folds[index % count].append(row)
        offset += len(group)
    return folds


def split_validation_for_audit(
    rows: list[Dialogue],
) -> tuple[list[Dialogue], list[Dialogue]]:
    diagnostic, audit = [], []
    for group in shuffled_strata(rows, VALIDATION_SEED):
        cut = len(group) // 2
        diagnostic.extend(group[:cut])
        audit.extend(group[cut:])
    return diagnostic, audit
