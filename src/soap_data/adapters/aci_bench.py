from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..record import make_record
from ..source_pins import ACI_DATASET, ACI_REVISION
from .common import checksum, files_with_suffix, first_text

CONVERSATION_FIELDS = ("dialogue", "conversation", "transcript", "input", "text")
NOTE_FIELDS = ("note", "summary", "output", "target", "reference", "section_text")


def _rows(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        for key in ("data", "examples", "records", "instances"):
            if isinstance(value.get(key), list):
                return [row for row in value[key] if isinstance(row, dict)]
        if any(isinstance(v, (str, list, dict)) for v in value.values()):
            return [value]
    return []


def _guess_split(path: Path) -> str:
    matches = [
        ("train", r"(?:^|[/_.-])train(?:[/_.-]|$)"),
        ("validation", r"(?:^|[/_.-])(?:valid|validation|dev)(?:[/_.-]|$)"),
        ("test1", r"(?:^|[/_.-])test1(?:[/_.-]|$)"),
        ("test2", r"(?:^|[/_.-])test2(?:[/_.-]|$)"),
        ("test3", r"(?:^|[/_.-])test3(?:[/_.-]|$)"),
    ]
    # The filename takes precedence over ancestor directory names such as train/.
    for part in reversed(path.parts):
        for split, pattern in matches:
            if re.search(pattern, part.casefold()):
                return split
    return "unknown"


def _conversation_and_turns(row: dict[str, Any]) -> tuple[str, list[dict[str, Any]], int]:
    value: Any = next((row.get(k) for k in CONVERSATION_FIELDS if row.get(k) is not None), "")
    if isinstance(value, str):
        bracketed = list(
            re.finditer(r"\[(doctor|patient|clinician|physician)\]\s*", value, flags=re.IGNORECASE)
        )
        if bracketed:
            turns = []
            empty_turns = 0
            for index, match in enumerate(bracketed):
                end = bracketed[index + 1].start() if index + 1 < len(bracketed) else len(value)
                utterance = value[match.end() : end].strip()
                if utterance:
                    turns.append({"original_speaker": match.group(1), "text": utterance})
                else:
                    empty_turns += 1
            return value, turns, empty_turns
        turns = []
        empty_turns = 0
        for line in value.splitlines():
            match = re.match(r"\s*\[?([^:\]]{1,40})\]?:\s*(.*)$", line)
            if match:
                utterance = match.group(2).strip()
                if utterance:
                    turns.append(
                        {"original_speaker": match.group(1).strip(" []"), "text": utterance}
                    )
                else:
                    empty_turns += 1
        return value, turns, empty_turns
    if isinstance(value, list):
        turns = []
        empty_turns = 0
        for turn in value:
            if isinstance(turn, dict):
                speaker = turn.get("speaker", turn.get("role", turn.get("name", "unknown")))
                content = turn.get("text", turn.get("content", ""))
                if isinstance(content, str) and content.strip():
                    turns.append({"original_speaker": str(speaker), "text": content})
                else:
                    empty_turns += 1
        transcript = "\n".join(f"{t['original_speaker']}: {t['text']}" for t in turns)
        return transcript, turns, empty_turns
    if isinstance(value, dict):
        text_value = first_text(value, ("text", "content", "dialogue", "transcript"))
        return text_value, [], 0
    return "", [], 0


def load(root: Path) -> list[dict[str, Any]]:
    cache: dict[Path, str] = {}
    records: list[dict[str, Any]] = []
    paths = files_with_suffix(root, (".json", ".jsonl", ".parquet"))
    if not paths:
        raise FileNotFoundError(
            f"No JSON/JSONL/Parquet files found under ACI-Bench directory: {root}"
        )
    for path in paths:
        split = _guess_split(path)
        if split == "unknown":
            continue
        if path.suffix.casefold() == ".parquet":
            try:
                import pyarrow.parquet as parquet
            except ImportError as exc:
                raise RuntimeError(
                    "Reading the Hugging Face ACI-Bench Parquet mirror requires pyarrow"
                ) from exc
            raw_rows = parquet.read_table(path).to_pylist()
        elif path.suffix.casefold() == ".jsonl":
            raw_rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
        else:
            with path.open(encoding="utf-8-sig") as stream:
                raw_rows = _rows(json.load(stream))
        for index, row in enumerate(raw_rows):
            if not isinstance(row, dict):
                continue
            conversation, turns, empty_turns = _conversation_and_turns(row)
            note = first_text(row, NOTE_FIELDS)
            if not conversation or not note:
                # Some exports contain sectioned notes; keep rows when both sides can be recovered.
                conversation = conversation or first_text(row, ("dialogue_text", "transcript_text"))
                note = note or "\n".join(
                    str(v)
                    for k, v in row.items()
                    if k.casefold() in {"subjective", "objective", "assessment", "plan"} and v
                )
            warnings = []
            if empty_turns:
                warnings.append(f"empty_speaker_markers_omitted:{empty_turns}")
            if not turns:
                warnings.append("source_turn_structure_unavailable")
            if not conversation or not note:
                raise ValueError(
                    f"Could not identify conversation and note fields in {path}, row {index}; "
                    f"fields={sorted(row)}"
                )
            source_id = str(
                row.get(
                    "id",
                    row.get("encounter_id", row.get("dialogue_id", f"{path.stem}-{index:04d}")),
                )
            )
            records.append(
                make_record(
                    dataset="aci_bench",
                    source_id=source_id,
                    source_split=split,
                    raw_text=conversation,
                    turns=turns,
                    reference_note=note,
                    source_file=str(path.relative_to(root)),
                    source_checksum=checksum(path, cache),
                    dataset_version=f"{ACI_DATASET}@{ACI_REVISION}"
                    if path.suffix.casefold() == ".parquet"
                    else "local-aci-bench-import",
                    reporting_groups=["aci_bench", f"aci_bench_{split}"]
                    + (["aci_bench_official_test"] if split.startswith("test") else []),
                    dataset_metadata={
                        "source_fields": sorted(row.keys()),
                        "subset": path.parent.name if path.parent != root else None,
                        "source_mirror": "mkieffer/ACI-Bench Hugging Face mirror"
                        if path.suffix.casefold() == ".parquet"
                        else "local ACI-Bench import",
                    },
                    warnings=warnings,
                )
            )
    if not records:
        raise ValueError(
            f"No ACI-Bench records recognized under {root}; expected split-named JSON/JSONL files"
        )
    return records
