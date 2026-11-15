from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..io import stable_hash
from ..record import make_record
from ..source_pins import OMI_REVISION
from .common import checksum, files_with_suffix


def _read_rows(path: Path) -> list[dict[str, Any]]:
    content = path.read_text(encoding="utf-8-sig")
    if path.suffix.casefold() == ".jsonl":
        return [json.loads(line) for line in content.splitlines() if line.strip()]
    with path.open(encoding="utf-8-sig") as stream:
        try:
            value = json.load(stream)
        except json.JSONDecodeError:
            # The published .json split files are newline-delimited JSON despite the extension.
            return [json.loads(line) for line in content.splitlines() if line.strip()]
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        for key in ("data", "examples", "records"):
            if isinstance(value.get(key), list):
                return [row for row in value[key] if isinstance(row, dict)]
        return [value]
    raise ValueError(f"Unexpected OMI Health data structure in {path}")


def _source_id(split: str, index: int, row: dict[str, Any]) -> str:
    for key in ("id", "example_id", "dialogue_id", "case_id"):
        if row.get(key) is not None:
            return str(row[key])
    content_hash = stable_hash({"dialogue": row.get("dialogue"), "soap": row.get("soap")})[:12]
    return f"{split}-{index:04d}-{content_hash}"


def load(
    root: Path, *, seed: int, test_sample_size: int = 100, validation_sample_size: int = 40
) -> tuple[list[dict], list[dict], dict]:
    paths = files_with_suffix(root, (".json", ".jsonl"))
    by_name = {path.name.casefold(): path for path in paths}
    test_path = next(
        (by_name[name] for name in ("test.json", "test.jsonl") if name in by_name), None
    )
    validation_path = next(
        (
            by_name[name]
            for name in ("validation.json", "validation.jsonl", "valid.json", "dev.json")
            if name in by_name
        ),
        None,
    )
    if test_path is None or validation_path is None:
        raise FileNotFoundError(
            f"OMI Health directory must contain test.json and validation.json: {root}"
        )
    test_rows, validation_rows = _read_rows(test_path), _read_rows(validation_path)
    if len(test_rows) < test_sample_size:
        raise ValueError(
            f"OMI test has {len(test_rows)} records, fewer than requested sample {test_sample_size}"
        )
    if len(validation_rows) < validation_sample_size:
        raise ValueError(
            f"OMI validation has {len(validation_rows)} records, fewer than requested sample "
            f"{validation_sample_size}"
        )

    def ordered(rows: list[dict], split: str) -> list[tuple[str, int, dict]]:
        keyed = [(_source_id(split, i, row), i, row) for i, row in enumerate(rows)]
        ids = [entry[0] for entry in keyed]
        if len(ids) != len(set(ids)):
            raise ValueError(f"OMI {split} has duplicate source IDs")
        return sorted(keyed, key=lambda entry: entry[0])

    test_ordered = ordered(test_rows, "test")
    validation_ordered = ordered(validation_rows, "validation")
    # Seeded sampling from sorted stable IDs makes selection independent of file enumeration order.
    import random

    test_rng = random.Random(seed)
    validation_rng = random.Random(seed + 1)
    selected_test = sorted(
        test_rng.sample(test_ordered, test_sample_size), key=lambda entry: entry[0]
    )
    selected_validation = sorted(
        validation_rng.sample(validation_ordered, validation_sample_size),
        key=lambda entry: entry[0],
    )
    cache = {test_path: checksum(test_path, {}), validation_path: checksum(validation_path, {})}

    def make(
        entries: list[tuple[str, int, dict]], split: str, partition: str, path: Path
    ) -> list[dict]:
        records = []
        for source_id, index, row in entries:
            dialogue = row.get("dialogue", row.get("conversation", ""))
            note = row.get("soap", row.get("note", row.get("summary", "")))
            if (
                not isinstance(dialogue, str)
                or not dialogue.strip()
                or not isinstance(note, str)
                or not note.strip()
            ):
                raise ValueError(f"Missing OMI dialogue/soap at {path.name} row {index}")
            turns = []
            markers = list(
                re.finditer(r"(?i)(?<!\w)(doctor|clinician|physician|patient)\s*:\s*", dialogue)
            )
            for marker_index, marker in enumerate(markers):
                end = (
                    markers[marker_index + 1].start()
                    if marker_index + 1 < len(markers)
                    else len(dialogue)
                )
                utterance = dialogue[marker.end() : end].strip()
                if utterance:
                    turns.append({"original_speaker": marker.group(1), "text": utterance})
            records.append(
                make_record(
                    dataset="omi_health",
                    source_id=source_id,
                    source_split=split,
                    raw_text=dialogue,
                    turns=turns,
                    reference_note=note,
                    source_file=path.name,
                    source_checksum=cache[path],
                    study_partition=partition,
                    dataset_version=f"omi-health/medical-dialogue-to-soap-summary@{OMI_REVISION}",
                    reporting_groups=[
                        "omi_health",
                        f"omi_health_{split}",
                        "omi_health_evaluation"
                        if partition == "evaluation"
                        else "omi_health_development",
                    ],
                    dataset_metadata={
                        "source_row_index": index,
                        "prompt": row.get("prompt"),
                        "has_messages": bool(row.get("messages")),
                    },
                    warnings=[] if turns else ["source_turn_structure_unavailable"],
                )
            )
        return records

    evaluation = make(selected_test, "test", "evaluation", test_path)
    development = make(selected_validation, "validation", "development", validation_path)
    selection = {
        "seed": seed,
        "test_source_count": len(test_rows),
        "validation_source_count": len(validation_rows),
        "selected_test_ids": [row[0] for row in selected_test],
        "selected_validation_ids": [row[0] for row in selected_validation],
        "test_source_checksum": cache[test_path],
        "validation_source_checksum": cache[validation_path],
    }
    return evaluation, development, selection
