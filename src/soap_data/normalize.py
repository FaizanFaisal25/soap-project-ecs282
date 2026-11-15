from __future__ import annotations

import re
import unicodedata
from typing import Any


def text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n")
    value = "\n".join(re.sub(r"[\t\f\v ]+", " ", line).strip() for line in value.split("\n"))
    return value.strip()


def role(value: str) -> str:
    folded = re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
    if any(token in folded for token in ("doctor", "physician", "clinician", "provider")):
        return "clinician"
    if any(token in folded for token in ("patient", "client")):
        return "patient"
    if folded in {"speaker 0", "speaker 1", "spk 0", "spk 1"}:
        return "unknown"
    return "other" if folded else "unknown"


def parse_soap_sections(note: str) -> tuple[dict[str, str] | None, str]:
    """Best-effort section extraction that always preserves the full source note."""
    labels = {
        "subjective": r"(?:subjective|S)",
        "objective": r"(?:objective|O)",
        "assessment": r"(?:assessment|A)",
        "plan": r"(?:plan|P)",
    }
    pattern = re.compile(r"(?im)^\s*(" + "|".join(labels.values()) + r")\s*[:\-]\s*")
    matches = list(pattern.finditer(note))
    if len(matches) < 2:
        return None, "unparsed"
    inverse = {
        alias.casefold(): key
        for key, value in labels.items()
        for alias in re.findall(r"\w+", value)
    }
    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        raw_label = re.sub(r"[^a-z]", "", match.group(1).casefold())
        name = inverse.get(raw_label)
        if name:
            stop = matches[i + 1].start() if i + 1 < len(matches) else len(note)
            sections[name] = note[match.end() : stop].strip()
    return (sections, "parsed") if sections else (None, "unparsed")
