from __future__ import annotations

from typing import Any

from . import SCHEMA_VERSION
from .io import stable_hash
from .normalize import parse_soap_sections, role, text


def make_record(*, dataset: str, source_id: str, source_split: str, raw_text: str,
                reference_note: str, source_file: str, source_checksum: str,
                turns: list[dict[str, Any]] | None = None, study_partition: str = "evaluation",
                dataset_version: str | None = None,
                reporting_groups: list[str] | None = None,
                dataset_metadata: dict[str, Any] | None = None,
                warnings: list[str] | None = None) -> dict[str, Any]:
    raw_text = text(raw_text)
    reference_note = text(reference_note)
    normalized_turns = []
    for index, turn in enumerate(turns or [], 1):
        original_speaker = text(turn.get("original_speaker", turn.get("speaker", "")))
        item = {
            "turn_id": int(turn.get("turn_id", index)),
            "original_speaker": original_speaker,
            "normalized_role": turn.get("normalized_role") or role(original_speaker),
            "text": text(turn.get("text", "")),
        }
        if turn.get("start") is not None:
            item["start"] = float(turn["start"])
        if turn.get("end") is not None:
            item["end"] = float(turn["end"])
        normalized_turns.append(item)
    parsed, status = parse_soap_sections(reference_note)
    record = {
        "schema_version": SCHEMA_VERSION,
        "example_id": f"{dataset}:{source_id}",
        "source": {
            "dataset": dataset,
            "dataset_version": dataset_version,
            "source_record_id": str(source_id),
            "source_split": source_split,
            "source_file": source_file,
            "source_checksum": source_checksum,
        },
        "study": {
            "partition": study_partition,
            "reporting_groups": reporting_groups or [dataset],
            "external_api_allowed": False,
        },
        "conversation": {"raw_text": raw_text, "turns": normalized_turns},
        "reference_note": {
            "raw_text": reference_note,
            "parsed_sections": parsed,
            "parse_status": status,
        },
        "provenance": {
            "transformations": ["unicode_nfc", "newline_and_whitespace_normalization"],
            "content_hash": stable_hash({"conversation": raw_text, "reference_note": reference_note}),
            "warnings": warnings or [],
        },
    }
    if dataset_metadata:
        record["source"]["dataset_metadata"] = dataset_metadata
    return record
