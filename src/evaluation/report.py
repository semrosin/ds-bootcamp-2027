"""Report candidate coverage and validation results on the diagnostic and audit splits."""

from typing import TYPE_CHECKING

from src.data.splits import split_validation_for_audit
from src.domain import NONE, Dialogue

from .metrics import evaluate

if TYPE_CHECKING:
    from src.modeling.features import PreparedDialogue


def report_coverage(prepared: list[PreparedDialogue]) -> None:
    positives = [item for item in prepared if item.row.target != NONE]
    covered = sum(
        any(candidate.text == item.row.target for candidate in item.candidates)
        for item in positives
    )
    print(f"Candidate coverage in inspected validation rows: {covered}/{len(positives)}")


def report_validation(
    validation: list[Dialogue], prepared: list[PreparedDialogue], predictions: dict[str, str]
) -> None:
    diagnostic, audit = split_validation_for_audit(validation)
    diagnostic_ids = {row.chat_id for row in diagnostic}
    report_coverage([item for item in prepared if item.row.chat_id in diagnostic_ids])
    for name, rows in (("Diagnostic", diagnostic), ("Audit", audit)):
        results = evaluate(rows, predictions)
        print(
            f"{name} validation macro-F1 on {len(rows)} rows: {results.macro_f1:.6f}",
            flush=True,
        )
    validation_result = evaluate(validation, predictions)
    print(f"Validation on {len(validation)} rows:")
    for vertical, counts in validation_result.by_vertical.items():
        print(
            f"  {vertical:<9} P={counts.predicted:<4} T={counts.expected:<4} C={counts.correct:<4} F1={counts.f1:.6f}"
        )
    print(f"Validation macro-F1: {validation_result.macro_f1:.6f}", flush=True)
