"""Verifiable feedback references and the single-revision message contract."""

from __future__ import annotations

import json
import re
from typing import Any

FEEDBACK_VERSION = "indexed-evidence-v2"
REVISION_INSTRUCTIONS = """Revise the supplied draft exactly once using the feedback.
The conversation is the factual source; the draft may contain errors. Apply EVERY correction
that the conversation supports. Remove unsupported draft claims identified for removal.
Work through the issue IDs in order before assembling the final note. For each supported
add/clarify instruction, include EVERY specific fact requested, including timing, reasons,
and attribution. Do not replace a detailed correction with a vague summary.
For a correct/remove instruction, rewrite the affected sentence; do not copy the rejected
wording from the original draft. Check all occurrences, including history, assessment, and plan.
Preserve supported facts and uncertainty. Do not repeat a rejected claim elsewhere in the note.
Do not add diagnoses, reassurance, normal findings, timing, or instructions absent from the source.
If speech is garbled, retain uncertainty rather than inventing an interpretation.
Before returning, check each feedback item against the revised note. Return only the complete
final note in the requested dataset format, without explanations, a checklist, or reasoning."""


def feedback_sources(conversation: str, draft: str) -> dict[str, dict[str, str]]:
    """Index exact, bounded, contiguous source slices without changing source text."""
    sources = {}
    for prefix, source_name, text in (("C", "conversation", conversation), ("D", "draft", draft)):
        count = 0
        for turn, match in enumerate(re.finditer(r"[^\n]+", text), 1):
            remaining = match.group()
            while remaining:
                cut = len(remaining) if len(remaining) <= 300 else remaining.rfind(" ", 1, 301)
                if cut <= 0:
                    cut = 300
                span, remaining = remaining[:cut], remaining[cut:]
                if span.strip():
                    count += 1
                    sources[f"{prefix}{count}"] = {
                        "text": span,
                        "source": source_name,
                        "source_turn": f"T{turn}" if prefix == "C" else f"draft-line-{turn}",
                    }
    return sources


def feedback_messages(prompt: str, conversation: str, draft: str) -> list[dict[str, str]]:
    sources = feedback_sources(conversation, draft)
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps({"source_spans": sources}, ensure_ascii=False)},
    ]


def validate_feedback_references(data: dict[str, Any], conversation: str, draft: str) -> list[dict]:
    items = data.get("feedback")
    if not isinstance(items, list):
        raise ValueError("Feedback response must include a feedback array")
    sources = feedback_sources(conversation, draft)
    validated = []
    for n, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError("Every feedback item must be an object")
        if item.get("section") not in {"S", "O", "A", "P", "other"}:
            raise ValueError("Feedback item has an invalid SOAP section")
        if item.get("action") not in {"add", "remove", "correct", "clarify"}:
            raise ValueError("Feedback item has an invalid action")
        if not isinstance(item.get("issue"), str) or not item["issue"].strip():
            raise ValueError("Feedback needs an actionable issue")
        reference = item.get("evidence_id")
        if not isinstance(reference, str) or reference not in sources:
            raise ValueError("Feedback cites an unknown source ID")
        source = sources[reference]
        if source["source"] == "draft" and item["action"] != "remove":
            raise ValueError("Draft evidence can identify removal of unsupported claims only")
        if "evidence" in item and item["evidence"] != source["text"]:
            raise ValueError("Supplied evidence differs from the indexed source")
        validated.append(
            {
                **item,
                **(
                    {"provider_issue_id": item.get("issue_id")}
                    if item.get("issue_id") != f"I{n}"
                    else {}
                ),
                "issue_id": f"I{n}",
                "evidence": source["text"],
                "evidence_source": source["source"],
                "source_turn": source["source_turn"],
                "evidence_matches_source": True,
                "evidence_matches_conversation": source["text"] in conversation,
            }
        )
    return validated


def revision_messages(
    system: str, conversation: str, draft: str, feedback: list[dict]
) -> list[dict]:
    return [
        {"role": "system", "content": system + "\n" + REVISION_INSTRUCTIONS},
        {
            "role": "user",
            "content": "Conversation:\n"
            + conversation
            + "\n\nFirst draft:\n"
            + draft
            + "\n\nFeedback:\n"
            + json.dumps(feedback, ensure_ascii=False),
        },
    ]


def feedback_schema(conversation: str, draft: str) -> dict:
    """Constrain source IDs and actions before a hosted response is generated."""
    sources = feedback_sources(conversation, draft)
    conversation_ids = [key for key, value in sources.items() if value["source"] == "conversation"]
    common = {
        "issue_id": {"type": "string"},
        "section": {"type": "string", "enum": ["S", "O", "A", "P", "other"]},
        "issue": {"type": "string"},
    }
    variants = []
    for actions, ids in (
        (["add", "correct", "clarify"], conversation_ids),
        (["remove"], list(sources)),
    ):
        variants.append(
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["issue_id", "section", "issue", "action", "evidence_id"],
                "properties": {
                    **common,
                    "action": {"type": "string", "enum": actions},
                    "evidence_id": {"type": "string", "enum": ids},
                },
            }
        )
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["feedback"],
        "properties": {"feedback": {"type": "array", "items": {"anyOf": variants}}},
    }
