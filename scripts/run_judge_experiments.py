"""Run the two OpenRouter evaluators on the completed standard-decoding outputs."""

import argparse
import concurrent.futures
import json
import math
import os
import time
import traceback
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from soap_data.evaluation import score_judgments
from soap_data.inference_progress import JournalProgress
from soap_data.io import read_json, read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from soap_data.judge_progress import remaining_eta
from soap_data.judging import run_local_judging
from soap_data.providers import load_api_keys
from soap_data.telemetry import configure_endpoint_limit, utc_now


def show_status(output):
    path = output / "progress.json"
    if not path.exists():
        print(f"No judge progress yet: {path}")
        return
    state = read_json(path)
    print(f"Status: {state['status']} | OpenRouter concurrency: 64 total | reasoning: off")
    print(f"Completed: {state['done']:,}/{state['target']:,} operations")
    if state.get("estimated_finish_at_utc"):
        finish = datetime.fromisoformat(state["estimated_finish_at_utc"]).astimezone(
            ZoneInfo("America/Los_Angeles")
        )
        print("Estimated finish: " + finish.strftime("%Y-%m-%d %H:%M:%S %Z"))
    else:
        print("Estimated finish: estimating")
    print(f"\n{'Stage':<20} {'Done/Total':>12} {'Active':>8} {'Errors':>8} {'Unresolved':>12}")
    for name, row in state["stages"].items():
        print(
            f"{name:<20} {row['done']:>5}/{row['target']:<6} {row['in_flight']:>8} "
            f"{row['http_errors']:>8} {row['unresolved_failures']:>12}"
        )
    print("\nETA is approximate; extraction and judging speeds differ.")
    print("Updated: " + state["updated_at_utc"])
    if state.get("error"):
        print("ERROR: " + state["error"])
    print("Log: " + str(output / "supervisor.log"))


def execute(root, output, resume):
    load_api_keys(root / ".env")
    for key in ["OPENAI_API_KEY", "OPENROUTER_API_KEY"]:
        if not os.environ.get(key):
            raise ValueError(f"Set {key} in the project .env")
    configure_endpoint_limit("https://api.openai.com/v1", 64)
    configure_endpoint_limit("https://openrouter.ai/api/v1", 64)
    processed = root / "data/processed/v1"
    generated = [
        root / "data/runs/rq1_v5_c64" / model / "notes.jsonl"
        for model in ["gemma_e4b", "gemma_e2b", "qwen_4b", "qwen_8b"]
    ]
    profiles = read_json(root / "configs/judge_profiles.json")["profiles"]
    subset_path = processed / "judge_subset_ids.json"
    subset = read_json(subset_path)["example_ids"]
    metadata = {r["example_id"]: r for r in read_jsonl(processed / "metadata.jsonl")}
    assert len(subset) == len(set(subset)) == 50
    repeats = []
    for dataset, count in [("aci_bench", 2), ("primock57", 1), ("omi_health", 2)]:
        ids = [i for i in subset if metadata[i]["source"]["dataset"] == dataset]
        repeats.extend(sorted(ids, key=lambda i: stable_hash([282, "judge-repeat-v1", i]))[:count])
    assert len(repeats) == 5
    repeat_path = output / "repeat_subset.json"
    selection = {
        "seed": 282,
        "example_ids": sorted(repeats),
        "policy": "Repeat all 12 conditions for 5 of 50 conversations: 2 ACI, 1 PriMock, 2 OMI.",
    }
    if repeat_path.exists() and read_json(repeat_path) != selection:
        raise ValueError("Frozen repeat selection changed")
    write_json(repeat_path, selection)
    note_count = sum(sum(r["example_id"] in subset for r in read_jsonl(p)) for p in generated)
    if note_count != 600:
        raise ValueError(f"Expected 600 standard-decoding subset notes, found {note_count}")
    config = {
        "purpose": (
            "Independent final judging of 12 standard-decoding conditions, "
            "frozen 50-conversation subset"
        ),
        "authorization": "User: Did you run for the other two judges too? Do if not already done.",
        "profiles": profiles,
        "extractor": "gpt-6-luna",
        "reasoning_enabled": False,
        "concurrency_per_endpoint": 64,
        "judge_concurrency": {"deepseek": 64, "llama": 32},
        "transient_recovery": {"maximum_retries": 8, "cooldown_seconds": 60},
        "max_output_tokens": 8192,
        "generated_sha256": {str(p): sha256_file(p) for p in generated},
        "input_sha256": sha256_file(processed / "evaluation_inputs.jsonl"),
        "metadata_sha256": sha256_file(processed / "metadata.jsonl"),
        "subset_sha256": sha256_file(subset_path),
        "repeat_subset_sha256": sha256_file(repeat_path),
        "judge_code_sha256": sha256_file(root / "src/soap_data/judging.py"),
        "provider_code_sha256": sha256_file(root / "src/soap_data/providers.py"),
        "transport_code_sha256": sha256_file(root / "src/soap_data/telemetry.py"),
        "runner_sha256": sha256_file(Path(__file__)),
        "llama_import_sha256": sha256_file(output / "llama.completed_before_routing_v2.jsonl"),
        "requests": {"facts": 50, "claims": 600, "deepseek": 660, "llama": 660},
        "scope": (
            "Existing standard conditions only. "
            "Speculative conditions and GPT final scoring are separate."
        ),
    }
    config_path = output / "configuration.json"
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError("Frozen judge experiment configuration changed")
    write_json(config_path, config)
    for name, profile in profiles.items():
        url = f"https://openrouter.ai/api/v1/models/{profile['model']}/endpoints"
        with urllib.request.urlopen(url, timeout=30) as response:
            catalog = json.load(response)
        write_json(output / f"{name}.endpoints.json", catalog)
        routes = profile.get("provider_routes") or {profile["provider"]: profile}
        for route, rates in routes.items():
            matches = [
                r
                for r in catalog["data"]["endpoints"]
                if r.get("tag") == route or r.get("provider_name") == route
            ]
            if not matches:
                raise ValueError(f"Provider missing for {name}: {route}")
            for endpoint in matches:
                pricing = endpoint["pricing"]
                if not (
                    math.isclose(float(pricing["prompt"]) * 1e6, rates["input_usd_per_million"])
                    and math.isclose(
                        float(pricing["completion"]) * 1e6, rates["output_usd_per_million"]
                    )
                ):
                    raise ValueError(
                        f"Provider rates changed for {name}/{route}; refresh the profile"
                    )
    common = dict(
        inputs_path=processed / "evaluation_inputs.jsonl",
        metadata_path=processed / "metadata.jsonl",
        generated_paths=generated,
        judge_subset_path=subset_path,
        evidence_path=output / "shared.evidence.json",
        cohort_config_path=root / "configs/cohort_v1.json",
        allow_external=True,
        concurrency=64,
        max_tokens=8192,
        timeout=300,
        resume=resume,
    )
    extraction = run_local_judging(
        **common,
        model="gpt-6-luna",
        extractor_model="gpt-6-luna",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        api_input_usd_per_million=0.10,
        api_output_usd_per_million=0.50,
        prepare_only=True,
        checkpoint_dir=output / "extraction",
        output_path=output / "extraction_unused.jsonl",
    )
    write_json(output / "extraction_summary.json", extraction)

    def judge(name):
        profile = profiles[name]
        if name == "deepseek" and (output / "deepseek.summary.json").is_file():
            rows = read_jsonl(output / "deepseek.judgments.jsonl")
            evidence_hash = stable_hash(read_json(common["evidence_path"]))
            if len(rows) != 660 or any(r["evidence_sha256"] != evidence_hash for r in rows):
                raise ValueError(
                    "Saved DeepSeek judgments are incomplete or use different evidence"
                )
            score_judgments(
                [output / "deepseek.base_judgments.jsonl"],
                output / "deepseek.base_scores.json",
                require_full_subset=True,
                judge_subset_path=subset_path,
            )
            return read_json(output / "deepseek.summary.json")
        result = run_local_judging(
            **{**common, "concurrency": 32 if name == "llama" else 64},
            model=profile["model"],
            extractor_model="gpt-6-luna",
            base_url=profile["base_url"],
            api_key_env=profile["api_key_env"],
            repeats=2,
            repeat_subset_path=repeat_path,
            checkpoint_dir=output / ("llama_routing_v2" if name == "llama" else name),
            import_judgments_path=output / "llama.completed_before_routing_v2.jsonl"
            if name == "llama"
            else None,
            api_input_usd_per_million=profile["input_usd_per_million"],
            api_output_usd_per_million=profile["output_usd_per_million"],
            output_path=output / f"{name}.judgments.jsonl",
        )
        assert result["judge_result_count"] == 660
        rows = read_jsonl(output / f"{name}.judgments.jsonl")
        base = output / f"{name}.base_judgments.jsonl"
        write_jsonl(base, [r for r in rows if r["repeat"] == 1])
        assert len(read_jsonl(base)) == 600
        score_judgments(
            [base],
            output / f"{name}.base_scores.json",
            require_full_subset=True,
            judge_subset_path=subset_path,
        )
        score_judgments(
            [output / f"{name}.judgments.jsonl"],
            output / f"{name}.scores.json",
            judge_subset_path=subset_path,
        )
        write_json(output / f"{name}.summary.json", result)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        results = dict(
            zip(["deepseek", "llama"], executor.map(judge, ["deepseek", "llama"]), strict=True)
        )
    score_judgments(
        [output / f"{name}.judgments.jsonl" for name in ["deepseek", "llama"]],
        output / "combined_scores.json",
        judge_subset_path=subset_path,
    )
    write_json(output / "results.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output", type=Path, default=root / "data/evaluations/standard_judges_v1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.status:
        show_status(output)
        return
    output.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    trackers = {
        name: JournalProgress(output / path, target, rate_since=now)
        for name, path, target in [
            ("shared facts", "extraction/facts.requests.jsonl", 50),
            ("shared claims", "extraction/claims.requests.jsonl", 600),
            ("deepseek", "deepseek/judging.requests.jsonl", 660),
            ("llama", "llama_routing_v2/judging.requests.jsonl", 660),
        ]
    }
    state = {
        "status": "running",
        "pid": os.getpid(),
        "started_at_utc": now.isoformat(),
        "error": None,
        "judge_concurrency": {"deepseek": 64, "llama": 32},
    }

    def update():
        current = datetime.now(timezone.utc)
        stages = {name: tracker.read(current) for name, tracker in trackers.items()}
        done = sum(r["done"] for r in stages.values())
        target = sum(r["target"] for r in stages.values())
        eta = remaining_eta(stages)
        finish = current + timedelta(seconds=eta) if eta is not None else None
        if state["status"] == "failed":
            finish = None
        state.update(
            stages=stages,
            done=done,
            target=target,
            updated_at_utc=current.isoformat(),
            estimated_finish_at_utc=finish.isoformat() if finish else None,
        )
        temporary = output / "progress.tmp"
        write_json(temporary, state)
        temporary.replace(output / "progress.json")

    update()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            recovery = 0
            resume = args.resume
            while True:
                future = executor.submit(execute, root, output, resume)
                while not future.done():
                    update()
                    time.sleep(5)
                try:
                    result = future.result()
                    break
                except (RuntimeError, ValueError) as exc:
                    transient = isinstance(exc, json.JSONDecodeError) or any(
                        reason in str(exc)
                        for reason in [
                            "HTTP 429",
                            "HTTP 502",
                            "HTTP 503",
                            "HTTP 504",
                            "TimeoutError",
                            "code=502",
                            "code=503",
                            "code=504",
                        ]
                    )
                    transient = transient or str(exc).startswith(
                        (
                            "Judge did not return",
                            "Judge response must contain",
                            "Judge returned an invalid label",
                        )
                    )
                    if not transient or recovery >= 8:
                        raise
                    recovery += 1
                    state.update(
                        status="waiting_retry",
                        error=str(exc),
                        recovery_attempt=recovery,
                        next_retry_at_utc=(
                            datetime.now(timezone.utc) + timedelta(seconds=60)
                        ).isoformat(),
                    )
                    write_json(
                        output / f"transient_recovery_{recovery}.json",
                        {
                            "at_utc": utc_now(),
                            "error": str(exc),
                            "cooldown_seconds": 60,
                            "policy": "Reuse validated checkpoints; retry unfinished requests.",
                        },
                    )
                    for _ in range(12):
                        update()
                        time.sleep(5)
                    state.update(status="running", error=None, next_retry_at_utc=None)
                    resume = True
        state["status"] = "completed"
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise
    finally:
        state["finished_at_utc"] = utc_now()
        update()


if __name__ == "__main__":
    main()
