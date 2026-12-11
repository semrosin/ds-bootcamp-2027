"""Read dialogue CSVs and write validated predictions atomically."""

import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.domain import NONE, VERTICALS, Dialogue, Message


def load_dialogues(path: Path, *, labeled: bool, unique_ids: bool = True) -> list[Dialogue]:
    expected = {"chat_id", "vertical", "payload"}
    if labeled:
        expected.add("target")
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = reader.fieldnames or []
        if set(columns) != expected or len(columns) != len(expected):
            raise ValueError(f"{path}: expected columns {', '.join(sorted(expected))}")
        for row in reader:
            try:
                if None in row or not row["chat_id"] or row["vertical"] not in VERTICALS:
                    raise ValueError("invalid chat_id or vertical")
                payload = json.loads(row["payload"])
                if not isinstance(payload, list):
                    raise ValueError("payload must be a JSON array")
                if not all(
                    isinstance(item["side"], bool) and isinstance(item["text"], str)
                    for item in payload
                ):
                    raise ValueError("expected a boolean side and a string text")
                messages = tuple(Message(item["side"], item["text"]) for item in payload)
                target = row.get("target")
                if labeled and not target:
                    raise ValueError("missing training target")
                rows.append(Dialogue(row["chat_id"], row["vertical"], messages, target))
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
    if unique_ids and len({row.chat_id for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate chat_id")
    return rows


def write_submission(path: Path, test: list[Dialogue], predictions: dict[str, str]) -> None:
    test_ids = {row.chat_id for row in test}
    if len(test_ids) != len(test) or predictions.keys() != test_ids:
        raise ValueError("Predictions must cover each unique test chat_id exactly once")
    for row in test:
        answer = predictions[row.chat_id]
        if answer == NONE:
            continue
        if (
            not answer
            or answer != answer.strip()
            or not any(not message.side and answer in message.text for message in row.messages)
        ):
            raise ValueError(f"Invalid buyer price for chat_id {row.chat_id}")

    handle = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            writer = csv.writer(handle)
            writer.writerow(("chat_id", "target_price"))
            writer.writerows((row.chat_id, predictions[row.chat_id]) for row in test)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_datasets(
    data_dir: Path, output: Path
) -> tuple[list[Dialogue], list[Dialogue], list[Dialogue]]:
    train_path, val_path, test_path = (
        data_dir / f"{name}.csv" for name in ("train", "val", "test")
    )
    if output.resolve() in {path.resolve() for path in (train_path, val_path, test_path)}:
        raise ValueError("Output must be different from the three input CSV files")
    train = load_dialogues(train_path, labeled=True, unique_ids=False)
    validation = load_dialogues(val_path, labeled=True)
    test = load_dialogues(test_path, labeled=False)
    return train, validation, test
