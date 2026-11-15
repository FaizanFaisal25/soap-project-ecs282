from __future__ import annotations

import random
from typing import Any


def assign_judge_subset(
    evaluation: list[dict[str, Any]], *, seed: int, counts: dict[str, int]
) -> list[str]:
    selected: list[str] = []
    groups = {
        "aci_bench": [
            r
            for r in evaluation
            if r["source"]["dataset"] == "aci_bench"
            and r["source"]["source_split"].startswith("test")
        ],
        "primock57": [r for r in evaluation if r["source"]["dataset"] == "primock57"],
        "omi_health": [r for r in evaluation if r["source"]["dataset"] == "omi_health"],
    }
    for index, name in enumerate(("aci_bench", "primock57", "omi_health")):
        candidates = sorted(groups[name], key=lambda r: r["example_id"])
        count = int(counts[name])
        if len(candidates) < count:
            raise ValueError(
                f"Judge subset requests {count} {name} records, only {len(candidates)} available"
            )
        chosen = random.Random(seed + 100 + index).sample(candidates, count)
        selected.extend(record["example_id"] for record in chosen)
    return sorted(selected)


def apply_cohort_metadata(
    records: list[dict[str, Any]], *, external_api_allowed: bool, judge_ids: set[str]
) -> None:
    if type(external_api_allowed) is not bool:
        raise ValueError("external_api_allowed must be boolean")
    for record in records:
        record["study"]["external_api_allowed"] = external_api_allowed
        record["study"]["judge_subset"] = record["example_id"] in judge_ids
