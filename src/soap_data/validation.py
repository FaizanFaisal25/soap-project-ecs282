from __future__ import annotations

from collections import Counter
from typing import Any

from .io import stable_hash


def validate_cohort(evaluation: list[dict[str, Any]], development: list[dict[str, Any]],
                    config: dict[str, Any], judge_ids: list[str]) -> dict[str, Any]:
    errors: list[str] = []
    all_records = evaluation + development
    ids = [r.get("example_id") for r in all_records]
    duplicates = sorted(k for k, value in Counter(ids).items() if value != 1)
    if duplicates:
        errors.append(f"Duplicate example IDs: {duplicates[:10]}")
    if set(r["example_id"] for r in evaluation) & set(r["example_id"] for r in development):
        errors.append("Development and evaluation IDs overlap")
    for record in all_records:
        if not record.get("conversation", {}).get("raw_text", "").strip():
            errors.append(f"Missing conversation text: {record.get('example_id')}")
        if not record.get("reference_note", {}).get("raw_text", "").strip():
            errors.append(f"Missing reference note: {record.get('example_id')}")
    eval_counts = Counter(r["source"]["dataset"] for r in evaluation)
    dev_counts = Counter(r["source"]["dataset"] for r in development)
    expected = config["counts"]
    checks = {
        "evaluation_total": len(evaluation) == 364,
        "development_total": len(development) == 40,
        "aci_bench": eval_counts["aci_bench"] == sum(expected["aci_bench"].values()) == 207,
        "primock57": eval_counts["primock57"] == expected["primock57"]["evaluation"] == 57,
        "omi_test": eval_counts["omi_health"] == expected["omi_health"]["test_evaluation"] == 100,
        "omi_validation": dev_counts["omi_health"] == expected["omi_health"]["validation_development"] == 40,
        "judge_subset_total": len(judge_ids) == sum(config["judge_subset"].values()) == 50,
        "judge_ids_are_evaluation": set(judge_ids) <= set(r["example_id"] for r in evaluation),
    }
    for name, passed in checks.items():
        if not passed:
            errors.append(f"Cohort check failed: {name}")
    split_counts = Counter(r["source"]["source_split"] for r in evaluation if r["source"]["dataset"] == "aci_bench")
    wanted_splits = {"train": 67, "validation": 20, "test1": 40, "test2": 40, "test3": 40}
    if dict(split_counts) != wanted_splits:
        errors.append(f"ACI split counts differ from proposal: observed={dict(split_counts)}, expected={wanted_splits}")
    transcript_hashes = Counter(stable_hash(r["conversation"]["raw_text"]) for r in all_records)
    duplicate_transcripts = [digest for digest, count in transcript_hashes.items() if count > 1]
    if duplicate_transcripts:
        errors.append(f"Exact duplicate normalized conversations found: {len(duplicate_transcripts)}")
    report = {
        "valid": not errors,
        "errors": errors,
        "counts": {"evaluation": len(evaluation), "development": len(development), "evaluation_by_dataset": dict(eval_counts), "development_by_dataset": dict(dev_counts), "aci_by_original_split": dict(split_counts), "judge_subset": len(judge_ids)},
        "checks": checks,
        "warning_count": sum(len(r["provenance"].get("warnings", [])) for r in all_records),
        "exact_duplicate_conversations": len(duplicate_transcripts),
    }
    return report
