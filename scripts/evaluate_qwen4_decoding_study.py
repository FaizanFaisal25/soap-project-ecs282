"""Evaluate the paired Qwen3-4B runs with Luna and DeepSeek."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import statistics
import time
from datetime import datetime, timezone

from run_qwen4_decoding_study import (
    AUX_URL,
    BASELINE,
    INPUTS,
    METADATA,
    MODEL,
    MODES,
    OUT,
    PROCESSED,
    ROOT,
)

from soap_data.evaluation import (
    _bootstrap_macro_difference,
    _p95,
    evaluate_references,
    score_judgments,
)
from soap_data.inference_progress import JournalProgress
from soap_data.io import read_json, read_jsonl, sha256_file, stable_hash, write_json, write_jsonl
from soap_data.judging import run_local_judging
from soap_data.providers import load_api_keys
from soap_data.runtime import token_usage
from soap_data.telemetry import configure_endpoint_limit, utc_now

PRIOR = ROOT / "data/evaluations/standard_judges_v1"
PRIOR_RUN = ROOT / "data/runs/rq1_v5_c64"
EVAL = OUT / "evaluation"
SUBSET = PROCESSED / "judge_subset_ids.json"
JUDGES = ("gpt", "deepseek")
NEW_JUDGMENTS_PER_JUDGE = 500
STUDY_JUDGMENTS_PER_JUDGE = 850
RATES = (0.5, 1.0, 2.0)
RESAMPLES = 2000
SEED = 282


def stage(name, **details):
    print(utc_now(), name, details, flush=True)
    write_json(EVAL / "progress.json", {"stage": name, "at_utc": utc_now(), **details})


def status():
    now = datetime.now(timezone.utc)
    for path in (OUT / "progress.json", EVAL / "progress.json"):
        if path.exists():
            print(json.dumps(read_json(path)))
    for mode in MODES:
        job = JournalProgress(OUT / mode / "requests.jsonl", 4732).read(now)
        print(
            f"{mode}: {job['done']}/4732 done, {job['in_flight']} in flight, "
            f"{job['unresolved_failures']} unresolved, stage {job['stage']}"
        )
    for name, operation, target in (
        ("extraction", "claims", NEW_JUDGMENTS_PER_JUDGE),
        *((name, "judging", NEW_JUDGMENTS_PER_JUDGE) for name in JUDGES),
    ):
        job = JournalProgress(EVAL / name / f"{operation}.requests.jsonl", target).read(now)
        print(
            f"{name}: {job['done']}/{target} done, {job['in_flight']} in flight, "
            f"{job['unresolved_failures']} unresolved"
        )


def prepared_notes():
    plan = read_json(OUT / "plan.json")
    condition_names = set(plan["methods"])
    input_ids = {r["example_id"] for r in read_jsonl(INPUTS)}
    expected = {(example_id, method) for example_id in input_ids for method in condition_names}
    paths = []
    for mode in MODES:
        original = OUT / mode / "notes.jsonl"
        manifest = read_json(original.with_suffix(".jsonl.manifest.json"))
        if sha256_file(original) != manifest["output_sha256"] or manifest["phase"] != "complete":
            raise ValueError(f"Incomplete or changed {mode} notes")
        rows = read_jsonl(original)
        if len(rows) != 1820 or {(r["example_id"], r["condition"]) for r in rows} != expected:
            raise ValueError(f"Invalid {mode} note coverage")
        for row in rows:
            if (
                row["model"] != MODEL
                or row["status"] != "success"
                or not row["generated_note"].strip()
                or row["gpu_seconds"] is None
            ):
                raise ValueError(f"Incomplete generation or measurement for {mode}")
            row["decoding"] = mode
            if mode == "eagle3":
                row["condition"] = f"eagle3_{row['condition']}"
                row["candidate_id"] = f"{MODEL}::{row['condition']}"
        path = EVAL / f"{mode}.notes.jsonl"
        write_jsonl(path, rows)
        paths.append(path)
    return paths


def retry_hosted(function, **kwargs):
    for attempt in range(9):
        try:
            return function(**kwargs)
        except (RuntimeError, ValueError) as exc:
            message = str(exc)
            recoverable = (
                isinstance(exc, json.JSONDecodeError)
                or any(
                    marker in message
                    for marker in (
                        "HTTP 429",
                        "HTTP 500",
                        "HTTP 502",
                        "HTTP 503",
                        "HTTP 504",
                        "TimeoutError",
                        "code=502",
                        "code=503",
                        "code=504",
                        "Chat response omitted token usage",
                    )
                )
                or message.startswith(
                    (
                        "Judge did not return",
                        "Judge response must contain",
                        "Judge returned an invalid label",
                    )
                )
            )
            if not recoverable or attempt == 8:
                raise
            print(
                utc_now(),
                f"Retry {attempt + 1} for {kwargs['checkpoint_dir'].name}: {exc}",
                flush=True,
            )
            time.sleep(60)


def judge_new_notes(paths):
    load_api_keys(ROOT / ".env")
    for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        if not os.environ.get(key):
            raise ValueError(f"Missing study credential: {key}")
    configure_endpoint_limit(AUX_URL, 64)
    configure_endpoint_limit("https://openrouter.ai/api/v1", 64)
    profiles = read_json(ROOT / "configs/judge_profiles.json")["profiles"]
    profiles["gpt"] = {
        "model": "gpt-6-luna",
        "base_url": AUX_URL,
        "api_key_env": "OPENAI_API_KEY",
        "input_usd_per_million": 0.10,
        "output_usd_per_million": 0.50,
    }
    common = {
        "inputs_path": INPUTS,
        "metadata_path": METADATA,
        "generated_paths": paths,
        "judge_subset_path": SUBSET,
        "evidence_path": EVAL / "shared.evidence.json",
        "cohort_config_path": ROOT / "configs/cohort_v1.json",
        "allow_external": True,
        "extractor_model": "gpt-6-luna",
        "max_tokens": 8192,
        "timeout": 300,
        "resume": True,
    }

    def options(name):
        profile = profiles[name]
        return {
            "model": profile["model"],
            "base_url": profile["base_url"],
            "api_key_env": profile["api_key_env"],
            "api_input_usd_per_million": profile["input_usd_per_million"],
            "api_output_usd_per_million": profile["output_usd_per_million"],
        }

    stage("extracting claims", target=NEW_JUDGMENTS_PER_JUDGE)
    extraction = retry_hosted(
        run_local_judging,
        **common,
        **options("gpt"),
        concurrency=64,
        prepare_only=True,
        reuse_conversation_facts_path=PRIOR / "shared.evidence.json",
        checkpoint_dir=EVAL / "extraction",
        output_path=EVAL / "extraction_unused.jsonl",
    )
    write_json(EVAL / "extraction_summary.json", extraction)
    prior_evidence = read_json(PRIOR / "shared.evidence.json")
    evidence = read_json(common["evidence_path"])
    evidence_hash = stable_hash(evidence)
    if (
        evidence["facts_by_example_id"] != prior_evidence["facts_by_example_id"]
        or len(evidence["claims_by_candidate_id"]) != NEW_JUDGMENTS_PER_JUDGE
    ):
        raise ValueError("New shared evidence does not match the frozen fact lists and note count")

    def judge(name):
        output = EVAL / f"{name}.judgments.jsonl"
        summary_path = EVAL / f"{name}.summary.json"
        if not summary_path.exists():
            summary = retry_hosted(
                run_local_judging,
                **common,
                **options(name),
                concurrency=64,
                checkpoint_dir=EVAL / name,
                output_path=output,
            )
            write_json(summary_path, summary)
        rows = read_jsonl(output)
        if len(rows) != NEW_JUDGMENTS_PER_JUDGE or any(
            r["evidence_sha256"] != evidence_hash or r["repeat"] != 1 for r in rows
        ):
            raise ValueError(f"Invalid new judgments for {name}")
        return rows

    stage("judging", judges=list(JUDGES), target_per_judge=NEW_JUDGMENTS_PER_JUDGE)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(JUDGES)) as workers:
        current = dict(zip(JUDGES, workers.map(judge, JUDGES), strict=True))
    merged = []
    for name in JUDGES:
        prior = [
            r
            for r in read_jsonl(PRIOR / f"{name}.judgments.jsonl")
            if r["model_under_test"] != MODEL and r["repeat"] == 1
        ]
        rows = prior + current[name]
        if len(rows) != STUDY_JUDGMENTS_PER_JUDGE:
            raise ValueError(f"Unexpected combined study coverage for {name}")
        out = EVAL / f"{name}.study_judgments.jsonl"
        write_jsonl(out, rows)
        merged.append(out)
    return score_judgments(
        merged, EVAL / "judge_scores.json", require_full_subset=True, judge_subset_path=SUBSET
    )


def references(paths):
    import bert_score.utils

    pin = read_json(ROOT / "configs/metric_model_pin.json")
    encoder = str((ROOT / pin["path"]).resolve())
    bert_score.utils.model2layers[encoder] = 17
    generated = paths + [
        PRIOR_RUN / name / "notes.jsonl" for name in ("gemma_e2b", "gemma_e4b", "qwen_8b")
    ]
    output = EVAL / "reference_scores.json"
    stage("reference metrics and paired bootstrap", target=6188)
    evaluate_references(
        inputs_path=INPUTS,
        targets_path=PROCESSED / "evaluation_targets.jsonl",
        metadata_path=METADATA,
        generated_paths=generated,
        output_path=output,
        bertscore_model=encoder,
        ner_model="en_ner_bc5cdr_md",
        require_proposal_metrics=True,
        judgment_scores_path=EVAL / "judge_scores.json.examples.jsonl",
        api_input_usd_per_million=0.10,
        api_output_usd_per_million=0.50,
        bootstrap_resamples=RESAMPLES,
        bootstrap_seed=SEED,
    )
    return read_json(output)


def attempt_accounting(mode):
    local = {
        "attempts": 0,
        "unknown_usage": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "output_cap_attempts": 0,
        "successful_alternate_seeds": 0,
    }
    with (OUT / mode / "requests.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] != "http_attempt_finished" or not event.get("local"):
                continue
            local["attempts"] += 1
            usage = event.get("usage_raw")
            local["unknown_usage"] += int(not usage)
            for key, value in token_usage(usage).items():
                local[key] += value
            local["output_cap_attempts"] += int(
                event.get("error") == "Incomplete completion: finish_reason=length"
            )
            local["successful_alternate_seeds"] += int(
                event.get("generation_seed_attempt", 1) > 1 and event["status"] == "success"
            )
    return local


def compare_loads():
    plan = read_json(OUT / "plan.json")
    baseline_plan = BASELINE / "plan.json"
    if sha256_file(baseline_plan) != plan["baseline_plan_sha256"]:
        raise ValueError("The baseline plan changed since generation")
    runs = (BASELINE, OUT)
    plans = (read_json(baseline_plan), plan)
    notes = {}
    performance = {}
    ids = {row["example_id"] for row in read_jsonl(INPUTS)}
    for run, settings in zip(runs, plans, strict=True):
        load = settings["concurrency"]
        performance[load] = {}
        for mode in MODES:
            path = run / mode / "notes.jsonl"
            manifest = read_json(path.with_suffix(".jsonl.manifest.json"))
            if sha256_file(path) != manifest["output_sha256"] or manifest["concurrency"] != load:
                raise ValueError(f"Invalid notes for {mode} at concurrency {load}")
            for row in read_jsonl(path):
                key = (load, mode, row["condition"], row["example_id"])
                if key in notes or row["status"] != "success" or row["model"] != MODEL:
                    raise ValueError(f"Invalid note for {mode} at concurrency {load}")
                notes[key] = row
            performance[load][mode] = read_json(run / mode / "performance.json")["stages"]

    loads = [item["concurrency"] for item in plans]
    expected = {
        (load, mode, method, i)
        for load in loads
        for mode in MODES
        for method in plan["methods"]
        for i in ids
    }
    if set(notes) != expected:
        raise ValueError("The timing comparison does not cover matching cases and methods")
    by_method = {}
    for method in plan["methods"]:
        timing = {}
        per_case_deltas = {}
        for load in loads:
            timing[load] = {}
            for mode in MODES:
                rows = [notes[load, mode, method, i] for i in sorted(ids)]
                times = [r["latency_seconds"] for r in rows]
                timing[load][mode] = {
                    "mean_seconds": statistics.mean(times),
                    "median_seconds": statistics.median(times),
                    "p95_seconds": _p95(times),
                    "mean_gpu_seconds": statistics.mean(r["gpu_seconds"] for r in rows),
                }
            per_case_deltas[load] = [
                {
                    "example_id": i,
                    "dataset": notes[load, "eagle3", method, i]["dataset"],
                    **{
                        metric: notes[load, "eagle3", method, i][metric]
                        - notes[load, "standard", method, i][metric]
                        for metric in ("latency_seconds", "gpu_seconds")
                    },
                }
                for i in sorted(ids)
            ]
        by_method[method] = {
            "timing": timing,
            "change_in_eagle_minus_standard_from_64_to_16": {
                metric: _bootstrap_macro_difference(
                    per_case_deltas[loads[1]],
                    per_case_deltas[loads[0]],
                    metric=metric,
                    resamples=RESAMPLES,
                    seed=SEED,
                )
                for metric in ("latency_seconds", "gpu_seconds")
            },
        }
    write_json(
        EVAL / "concurrency_comparison.json",
        {
            "conversations": len(ids),
            "concurrency_levels": loads,
            "methods": by_method,
            "local_stage_performance": performance,
            "uncertainty": "Nominal intervals reflect variation across conversations in one run "
            "per setting. They do not measure run-to-run variability.",
        },
    )


def write_readable_report(plan, resources, quality, costs, performance):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    quality_points = [
        row
        for row in costs
        if row["aggregation"] == "macro_equal_weight_datasets"
        and row["model"] == MODEL
        and row["judge_model"].startswith("deepseek/")
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, (metric, label) in zip(
        axes,
        (
            ("unsupported_claim_rate", "Unsupported claim rate"),
            ("completeness", "Completeness"),
            ("mean_biomedical_entity_f1", "Biomedical entity F1"),
        ),
        strict=True,
    ):
        for mode, label_mode in (("standard", "Standard"), ("eagle3", "EAGLE-3")):
            matched = [
                r
                for r in quality_points
                if r["condition"].startswith("eagle3_") == (mode == "eagle3")
            ]
            matched.sort(key=lambda r: r["mean_cost_usd"])
            row_color = "#1b567e" if mode == "standard" else "#923c1e"
            ax.scatter(
                [r["mean_cost_usd"] * 1000 for r in matched],
                [r[metric] for r in matched],
                label=label_mode,
                color=row_color,
                alpha=0.85,
            )
        ax.set(xlabel="Mean cost per note (millidollars)", ylabel=label)
        ax.grid(alpha=0.18)
    axes[0].legend()
    fig.savefig(EVAL / "cost_quality.png", dpi=170)
    plt.close(fig)

    depths = plan["selection"]["pilot"]
    selected = plan["selection"]["depth"]
    eagle_caps = performance["eagle3"]["physical_local_usage"]["output_cap_attempts"]
    standard_caps = performance["standard"]["physical_local_usage"]["output_cap_attempts"]
    lines = [
        "# Matched Qwen3-4B decoding experiment",
        "",
        f"EAGLE-3 used {selected} speculative tokens at a 2,048-token batch budget. "
        "The depth matches the earlier concurrency-64 experiment. Both modes used "
        f"GPU {plan['gpu']}, concurrency {plan['concurrency']}, temperature {plan['temperature']}, "
        f"and an output cap of {plan['output_cap']:,} tokens. Hosted feedback and reranking "
        f"kept the earlier concurrency limit of {plan['hosted_auxiliary_concurrency']}.",
        "",
        "All 17 conditions cover the 364 frozen conversations. Reference metrics cover "
        "6,188 notes. Luna and DeepSeek each scored the same 850 notes. The report uses "
        "the fresh matched standard Qwen3-4B run alongside the existing other-model runs.",
        "",
        "Both modes retried capped local responses with deterministic alternate seeds. "
        "The request journals preserve all attempts and the measurements include their work. "
        f"EAGLE reached the cap {eagle_caps} times and standard reached it {standard_caps} times.",
        "",
        "| Pilot draft depth | Mean request latency (s) | Median (s) | Selection score |",
        "|---:|---:|---:|---:|",
        *[
            f"| {r['depth']} | {r['mean_seconds']:.2f} | {r['median_seconds']:.2f} | "
            f"{r['selection_score']:.4f} |"
            for r in depths
        ],
        "",
        "| Method | Standard mean / median / p95 (s) | EAGLE mean / median / p95 (s) | "
        "Standard / EAGLE mean cost (USD) |",
        "|---|---:|---:|---:|",
    ]
    all_resources = {(r["method"], r["decoding"]): r for r in resources if r["cohort"] == "all"}
    for method in plan["methods"]:
        std = all_resources[method, "standard"]
        eagle = all_resources[method, "eagle3"]
        timings = [
            " / ".join(f"{r[f'latency_{p}_s']:.2f}" for p in ("mean", "median", "p95"))
            for r in (std, eagle)
        ]
        lines.append(
            f"| {method} | {timings[0]} | {timings[1]} | "
            f"{std['mean_cost_usd_at_1']:.6f} / {eagle['mean_cost_usd_at_1']:.6f} |"
        )
    accepted = sum(r["accepted_tokens"] for r in performance["eagle3"]["stages"].values())
    proposed = sum(r["draft_tokens"] for r in performance["eagle3"]["stages"].values())
    lines += [
        "",
        f"EAGLE-3 accepted {accepted:,} of {proposed:,} proposed tokens "
        f"({accepted / proposed:.1%}). Per-stage throughput, GPU time, and peak memory are "
        "in [the audit](final_audit.json).",
        "",
        "| Method | DeepSeek unsupported rate difference (pp) | "
        "DeepSeek completeness difference (pp) |",
        "|---|---:|---:|",
    ]
    primary = [r for r in quality["judge"] if r["judge_model"].startswith("deepseek/")]
    for method in plan["methods"]:
        summaries = []
        for metric in ("unsupported_claim_rate", "completeness"):
            row = next(
                r
                for r in primary
                if r["metric"] == metric and method in (r["first_condition"], r["second_condition"])
            )
            result = row["macro_datasets_equal_weight"]
            sign = 1 if row["first_condition"].startswith("eagle3_") else -1
            low, high = sorted(100 * sign * x for x in result["ci95"])
            summaries.append(
                f"{100 * sign * result['mean_difference']:+.2f} [{low:+.2f}, {high:+.2f}]"
            )
        lines.append(f"| {method} | {summaries[0]} | {summaries[1]} |")
    lines += [
        "",
        "Quality differences are EAGLE minus standard, averaged with equal weight per dataset. "
        "Brackets show nominal 95% paired bootstrap intervals. The experiment did not specify "
        "an equivalence margin. The biomedical NER model covers chemicals and diseases, and "
        "BERTScore uses a 512-token window.",
        "",
        "Method latency reconstructs the request critical path under the observed load. "
        "GPU seconds estimate device activity apportioned to requests. The two decoding "
        "runs were sequential, one run per mode. Costs exclude final judges and claim extraction.",
        "",
        "[Cost and quality figure](cost_quality.png) · [Cost sensitivity and judge metrics]"
        "(cost_quality.csv) · [Latency and resource table](resources.csv) · "
        "[Judge agreement](judge_scores.json) · "
        "[Concurrency comparison](concurrency_comparison.json)",
    ]
    (EVAL / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(metrics, judgments):
    stage("reporting paired results")
    rows = read_jsonl(EVAL / "reference_scores.json.examples.jsonl")
    required = (
        "rouge1",
        "rouge2",
        "rougeL",
        "bertscore_f1",
        "entity_f1",
        "gpu_seconds",
        "latency_seconds",
        "api_cost_usd",
        "total_cost_usd",
    )
    if (
        len(rows) != 6188
        or len(metrics["condition_coverage"]) != 17
        or not metrics["proposal_reference_metric_bundle_complete"]
        or metrics["unverified_judge_score_count"] != 0
        or judgments["judge_results"] != len(JUDGES) * STUDY_JUDGMENTS_PER_JUDGE
        or any(
            not all(
                isinstance(r.get(key), (int, float)) and math.isfinite(r[key]) for key in required
            )
            for r in rows
        )
    ):
        raise ValueError("The combined reference, resource, or judge coverage audit failed")
    for row in rows:
        for rate in RATES:
            row[f"cost_{rate:g}"] = row["api_cost_usd"] + rate * row["gpu_seconds"] / 3600
    plan = read_json(OUT / "plan.json")
    summary = []
    deltas = {}
    for method in plan["methods"]:
        left = [r for r in rows if r["model"] == MODEL and r["condition"] == f"eagle3_{method}"]
        right = [r for r in rows if r["model"] == MODEL and r["condition"] == method]
        if len(left) != 364 or {r["example_id"] for r in left} != {r["example_id"] for r in right}:
            raise ValueError(f"Incomplete paired results for {method}")
        for mode, subset in zip(MODES, (left, right), strict=True):
            for group in ("all", "aci_bench", "primock57", "omi_health", "aci_bench_official_test"):
                cohort = [
                    r
                    for r in subset
                    if group == "all" or r["dataset"] == group or group in r["reporting_groups"]
                ]
                times = [r["latency_seconds"] for r in cohort]
                summary.append(
                    {
                        "method": method,
                        "decoding": mode,
                        "cohort": group,
                        "n": len(cohort),
                        "latency_mean_s": statistics.mean(times),
                        "latency_median_s": statistics.median(times),
                        "latency_p95_s": _p95(times),
                        "mean_gpu_seconds": statistics.mean(r["gpu_seconds"] for r in cohort),
                        "mean_aux_usd": statistics.mean(r["api_cost_usd"] for r in cohort),
                        **{
                            f"mean_cost_usd_at_{rate:g}": statistics.mean(
                                r[f"cost_{rate:g}"] for r in cohort
                            )
                            for rate in RATES
                        },
                    }
                )
        deltas[method] = {
            key: _bootstrap_macro_difference(
                left, right, metric=key, resamples=RESAMPLES, seed=SEED
            )
            for key in ("latency_seconds", "gpu_seconds", "cost_0.5", "cost_1", "cost_2")
        }

    for name, records in (
        ("resources", summary),
        ("cost_quality", metrics["cost_quality_points_by_judge"]),
    ):
        with (EVAL / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted({key for r in records for key in r}))
            writer.writeheader()
            writer.writerows(records)

    matched_quality = {}
    for kind in ("reference", "judge"):
        managed = metrics[f"paired_bootstrap_{kind}_metrics"]
        matched_quality[kind] = [
            r
            for r in managed
            if r["model"] == MODEL
            and {r["first_condition"], r["second_condition"]}
            in [{m, f"eagle3_{m}"} for m in plan["methods"]]
        ]
        if not matched_quality[kind]:
            raise ValueError(f"Missing paired {kind} quality comparisons")
    perf = {mode: read_json(OUT / mode / "performance.json") for mode in MODES}
    for mode, measurement in perf.items():
        measurement["physical_local_usage"] = attempt_accounting(mode)
    write_readable_report(
        plan, summary, matched_quality, metrics["cost_quality_points_by_judge"], perf
    )
    report_doc = {
        "at_utc": utc_now(),
        "conditions": 17,
        "notes": len(rows),
        "valid_judgments": judgments["judge_results"],
        "new_matched_qwen_notes": 3640,
        "new_judgments": len(JUDGES) * NEW_JUDGMENTS_PER_JUDGE,
        "concurrency": plan["concurrency"],
        "pilot_selection": plan["selection"],
        "output_cap_retry_policy": plan["output_cap_retry_policy"],
        "paired_cost_latency_eagle_minus_standard_macro": deltas,
        "paired_quality": matched_quality,
        "performance": perf,
        "resources": summary,
        "source_sha256": {
            name: sha256_file(EVAL / name)
            for name in (
                "judge_scores.json",
                "reference_scores.json",
                "shared.evidence.json",
                "resources.csv",
                "cost_quality.csv",
                "README.md",
                "cost_quality.png",
                "concurrency_comparison.json",
            )
        },
        "limits": [
            "Each decoding mode ran once on the same GPU, sequentially.",
            "Method latency is the reconstructed request critical path under the recorded load.",
            "Per-note GPU time is estimated from sampled device utilization.",
            "The study reports quality differences and uncertainty without an equivalence margin.",
        ],
    }
    write_json(EVAL / "final_audit.json", {"passed": True, **report_doc})
    stage("complete", notes=6188, conditions=17, valid_judgments=judgments["judge_results"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--wait-for-generation", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.status:
        status()
        return
    EVAL.mkdir(parents=True, exist_ok=True)
    try:
        if args.report_only:
            compare_loads()
            report(
                read_json(EVAL / "reference_scores.json"),
                {
                    "judge_results": read_json(EVAL / "judge_scores.json")["judge_result_count"],
                },
            )
            return
        if args.wait_for_generation:
            stage("waiting for generation")
            while True:
                progress = read_json(OUT / "progress.json")
                if progress["stage"] == "generation complete":
                    break
                if progress["stage"] == "generation failed":
                    raise RuntimeError(f"Generation failed: {progress['error']}")
                time.sleep(10)
        paths = prepared_notes()
        compare_loads()
        judgments = judge_new_notes(paths)
        metrics = references(paths)
        report(metrics, judgments)
    except Exception as exc:
        stage("evaluation failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
