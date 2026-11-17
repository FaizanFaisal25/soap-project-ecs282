"""Freeze a proportional, prompt-length-stratified 64-conversation timing pilot."""

import math
from collections import Counter
from pathlib import Path

from soap_data.generation import PROMPT_TEMPLATES, _select_prompt
from soap_data.io import read_json, read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from soap_data.telemetry import tokenizer_guard

ROOT = Path(__file__).resolve().parents[1]
SEED = 282
COUNTS = {"aci_bench": 36, "primock57": 10, "omi_health": 18}
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
TOKENIZER = Path("/data2/faizanf/hf/hub/models--Qwen--Qwen3-4B/snapshots") / REVISION


def freeze():
    source = ROOT / "data/processed/v1"
    inputs = read_jsonl(source / "evaluation_inputs.jsonl")
    metadata = {r["example_id"]: r for r in read_jsonl(source / "metadata.jsonl")}
    assert len(inputs) == len({r["example_id"] for r in inputs}) == 364
    assert Counter(metadata[r["example_id"]]["source"]["dataset"] for r in inputs) == {
        "aci_bench": 207,
        "primock57": 57,
        "omi_health": 100,
    }
    guard = tokenizer_guard(TOKENIZER, 32768)
    lengths = {}
    for row in inputs:
        src = metadata[row["example_id"]]["source"]
        _, prompt = _select_prompt(src["dataset"], src["dataset_metadata"].get("subset"))
        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": "Write the clinical note in the reference style requested above "
                "from this conversation:\n\n" + row["conversation"]["raw_text"],
            },
        ]
        lengths[row["example_id"]] = guard(
            {
                "messages": messages,
                "max_tokens": 4096,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )["input_tokens"]
    selected = []
    bins_report = []
    for dataset, count in COUNTS.items():
        candidates = sorted(
            [r for r in inputs if metadata[r["example_id"]]["source"]["dataset"] == dataset],
            key=lambda r: (lengths[r["example_id"]], r["example_id"]),
        )
        # Four disjoint, near-equal-size rank bins, including every source record.
        bins = [
            candidates[i * len(candidates) // 4 : (i + 1) * len(candidates) // 4] for i in range(4)
        ]
        exact = [count * len(b) / len(candidates) for b in bins]
        quotas = [math.floor(v) for v in exact]
        order = sorted(
            range(4),
            key=lambda i: (-(exact[i] - quotas[i]), stable_hash([SEED, dataset, "quota", i])),
        )
        for i in order[: count - sum(quotas)]:
            quotas[i] += 1
        for i, (bucket, quota) in enumerate(zip(bins, quotas, strict=True)):
            chosen = sorted(
                bucket,
                key=lambda r: stable_hash(
                    [SEED, "performance-pilot-v1", dataset, i, r["example_id"]]
                ),
            )[:quota]
            for row in chosen:
                src = metadata[row["example_id"]]["source"]
                selected.append(
                    {
                        "example_id": row["example_id"],
                        "dataset": dataset,
                        "source_split": src["source_split"],
                        "source_subtype": src["dataset_metadata"].get("subset"),
                        "length_quartile": i + 1,
                        "prompt_tokens": lengths[row["example_id"]],
                        "conversation_sha256": stable_hash(row["conversation"]),
                    }
                )
            bins_report.append(
                {
                    "dataset": dataset,
                    "quartile": i + 1,
                    "population": len(bucket),
                    "selected": quota,
                    "population_prompt_tokens_min": min(lengths[r["example_id"]] for r in bucket),
                    "population_prompt_tokens_max": max(lengths[r["example_id"]] for r in bucket),
                }
            )
    selected.sort(key=lambda r: r["example_id"])
    ids = [r["example_id"] for r in selected]
    assert len(ids) == len(set(ids)) == 64
    assert Counter(r["dataset"] for r in selected) == COUNTS
    assert all(metadata[i]["study"]["partition"] == "evaluation" for i in ids)
    config = {
        "pilot_version": 1,
        "seed": SEED,
        "total": 64,
        "counts": COUNTS,
        "purpose": "Performance-only standard versus speculative Qwen3-4B pilot.",
        "authorization": "User: Ok ignore the proposal - lets go with 64. Finalize that subset.",
        "policy": (
            "Largest-remainder allocation within four dataset-specific prompt-length rank bins; "
            "SHA256-seeded selection without replacement. "
            "No references, outputs, or quality scores used."
        ),
        "scope": (
            "Drawn from the frozen 364 evaluation conversations. "
            "Membership in the final evaluation and judge subset is unchanged. "
            "Reuse for every performance configuration; no prompt, rubric, "
            "or quality tuning on this pilot."
        ),
        "target_model": "Qwen/Qwen3-4B",
        "tokenizer_revision": REVISION,
        "prompt_sha256": stable_hash(PROMPT_TEMPLATES),
        "max_model_len": 32768,
        "max_tokens": 4096,
        "enable_thinking": False,
        "source_inputs_sha256": sha256_file(source / "evaluation_inputs.jsonl"),
        "source_metadata_sha256": sha256_file(source / "metadata.jsonl"),
        "selection_script_sha256": sha256_file(Path(__file__)),
        "example_ids": ids,
        "selection_sha256": stable_hash(selected),
        "judge_subset_overlap_count": sum(metadata[i]["study"]["judge_subset"] for i in ids),
        "length_bins": bins_report,
        "selected": selected,
    }
    output = ROOT / "data/processed/performance_pilot_v1"
    output.mkdir(parents=True, exist_ok=True)
    by_id = {r["example_id"]: r for r in inputs}
    private_outputs = {
        "evaluation_inputs.jsonl": [by_id[i] for i in ids],
        "metadata.jsonl": [metadata[i] for i in ids],
    }
    for name, rows in private_outputs.items():
        path = output / name
        if path.exists() and read_jsonl(path) != rows:
            raise ValueError(f"Frozen pilot artifact changed: {path}")
        write_jsonl(path, rows)
    config["artifact_sha256"] = {name: sha256_file(output / name) for name in private_outputs}
    path = ROOT / "configs/performance_pilot_v1.json"
    if path.exists() and read_json(path) != config:
        raise ValueError("Frozen pilot manifest changed; use a new explicit version")
    write_json(path, config)
    print(
        {
            "manifest": str(path),
            "counts": COUNTS,
            "total": len(ids),
            "prompt_tokens_min": min(r["prompt_tokens"] for r in selected),
            "prompt_tokens_max": max(r["prompt_tokens"] for r in selected),
            "selection_sha256": config["selection_sha256"],
        }
    )


if __name__ == "__main__":
    freeze()
