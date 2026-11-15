from __future__ import annotations

import json
import re
from pathlib import Path

from ..record import make_record
from ..source_pins import PRIMOCK57_REVISION
from .common import checksum, files_with_suffix

_INTERVAL = re.compile(
    r"intervals\s*\[\d+\]\s*:\s*\n\s*xmin\s*=\s*([0-9.eE+-]+)\s*\n\s*xmax\s*=\s*([0-9.eE+-]+)\s*\n\s*text\s*=\s*\"((?:[^\"]|\"\")*)\"",
    re.MULTILINE,
)


def parse_textgrid(path: Path, speaker: str) -> list[dict[str, object]]:
    content = path.read_text(encoding="utf-8-sig")
    if 'Object class = "TextGrid"' not in content:
        raise ValueError(f"Unsupported or malformed Praat TextGrid: {path}")
    intervals = []
    for start, end, utterance in _INTERVAL.findall(content):
        utterance = utterance.replace('""', '"').strip()
        if not utterance:
            continue
        intervals.append(
            {
                "start": float(start),
                "end": float(end),
                "original_speaker": speaker,
                "text": utterance,
            }
        )
    if not intervals:
        raise ValueError(f"No non-empty utterances found in TextGrid: {path}")
    return intervals


def _stem_key(path: Path, who: str) -> str:
    suffix = f"_{who}.TextGrid"
    return path.name[: -len(suffix)] if path.name.casefold().endswith(suffix.casefold()) else ""


def load(root: Path) -> list[dict]:
    transcript_root = root / "transcripts" if (root / "transcripts").is_dir() else root
    note_root = root / "notes" if (root / "notes").is_dir() else root
    doctor = {
        _stem_key(p, "doctor"): p
        for p in files_with_suffix(transcript_root, (".textgrid",))
        if "_doctor." in p.name.casefold()
    }
    patient = {
        _stem_key(p, "patient"): p
        for p in files_with_suffix(transcript_root, (".textgrid",))
        if "_patient." in p.name.casefold()
    }
    notes = {}
    for path in files_with_suffix(note_root, (".json",)):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid PriMock57 note JSON {path}: {exc}") from exc
        if (
            isinstance(data, dict)
            and data.get("day") is not None
            and data.get("consultation") is not None
        ):
            key = f"day{int(data['day'])}_consultation{int(data['consultation']):02d}"
            notes[key] = (path, data)
    keys = sorted(set(doctor) & set(patient) & set(notes))
    if len(keys) != 57:
        missing = {
            "doctor": sorted(set(notes) - set(doctor)),
            "patient": sorted(set(notes) - set(patient)),
            "note": sorted((set(doctor) & set(patient)) - set(notes)),
        }
        raise ValueError(
            f"Expected 57 complete PriMock57 consultations, found {len(keys)}; missing={missing}"
        )
    cache: dict[Path, str] = {}
    records = []
    for key in keys:
        doctor_path, patient_path, (note_path, note_data) = doctor[key], patient[key], notes[key]
        turns = parse_textgrid(doctor_path, "Doctor") + parse_textgrid(patient_path, "Patient")
        turns.sort(
            key=lambda turn: (
                float(turn["start"]),
                float(turn["end"]),
                str(turn["original_speaker"]),
            )
        )
        for turn_id, turn in enumerate(turns, 1):
            turn["turn_id"] = turn_id
        transcript = "\n".join(f"{turn['original_speaker']}: {turn['text']}" for turn in turns)
        records.append(
            make_record(
                dataset="primock57",
                source_id=key,
                source_split="all",
                raw_text=transcript,
                turns=turns,
                reference_note=note_data.get("note", ""),
                source_file=f"transcripts/{doctor_path.name};transcripts/{patient_path.name};notes/{note_path.name}",
                source_checksum=";".join(
                    checksum(p, cache) for p in (doctor_path, patient_path, note_path)
                ),
                dataset_version=f"babylonhealth/primock57@{PRIMOCK57_REVISION}",
                reporting_groups=["primock57", "primock57_evaluation"],
                dataset_metadata={
                    "day": int(note_data["day"]),
                    "consultation": int(note_data["consultation"]),
                    "presenting_complaint": note_data.get("presenting_complaint", ""),
                    "highlights": note_data.get("highlights", []),
                },
            )
        )
    return records
