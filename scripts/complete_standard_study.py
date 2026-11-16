"""Complete standard-decoding evaluation from frozen notes and shared evidence."""

from pathlib import Path

import bert_score.utils

from soap_data.evaluation import evaluate_references, score_judgments
from soap_data.io import read_json, read_jsonl, write_json, write_jsonl
from soap_data.judging import run_local_judging
from soap_data.providers import load_api_keys
from soap_data.telemetry import configure_endpoint_limit, utc_now

root = Path(__file__).resolve().parents[1]
out = root / "data/evaluations/standard_judges_v1"
processed = root / "data/processed/v1"
generated = [
    root / "data/runs/rq1_v5_c64" / m / "notes.jsonl"
    for m in ["gemma_e4b", "gemma_e2b", "qwen_4b", "qwen_8b"]
]


def stage(name):
    print(utc_now(), name, flush=True)
    write_json(out / "completion_progress.json", {"stage": name, "updated_at_utc": utc_now()})


load_api_keys(root / ".env")
configure_endpoint_limit("https://api.openai.com/v1", 64)
stage("GPT-6 Luna final judgments")
summary = run_local_judging(
    inputs_path=processed / "evaluation_inputs.jsonl",
    metadata_path=processed / "metadata.jsonl",
    generated_paths=generated,
    judge_subset_path=processed / "judge_subset_ids.json",
    output_path=out / "gpt.judgments.jsonl",
    evidence_path=out / "shared.evidence.json",
    base_url="https://api.openai.com/v1",
    model="gpt-6-luna",
    extractor_model="gpt-6-luna",
    allow_external=True,
    api_key_env="OPENAI_API_KEY",
    cohort_config_path=root / "configs/cohort_v1.json",
    api_input_usd_per_million=0.10,
    api_output_usd_per_million=0.50,
    concurrency=64,
    repeats=2,
    repeat_subset_path=out / "repeat_subset.json",
    max_tokens=8192,
    checkpoint_dir=out / "gpt",
    resume=True,
)
assert summary["judge_result_count"] == 660
write_json(out / "gpt.summary.json", summary)
stage("Three-judge agreement and coverage")
paths = [out / f"{n}.judgments.jsonl" for n in ["deepseek", "llama", "gpt"]]
for n, p in zip(["deepseek", "llama", "gpt"], paths):
    rows = read_jsonl(p)
    assert len(rows) == 660
    base = out / f"{n}.base_judgments.jsonl"
    write_jsonl(base, [r for r in rows if r["repeat"] == 1])
    score_judgments(
        [base],
        out / f"{n}.base_scores.json",
        require_full_subset=True,
        judge_subset_path=processed / "judge_subset_ids.json",
    )
score_judgments(
    paths, out / "three_judge_scores.json", judge_subset_path=processed / "judge_subset_ids.json"
)
stage("Reference metrics and paired bootstrap analysis")
pin = read_json(root / "data/evaluations/metric_model_pin.json")
encoder = str((root / pin["path"]).resolve())

bert_score.utils.model2layers[encoder] = 17
result = evaluate_references(
    inputs_path=processed / "evaluation_inputs.jsonl",
    targets_path=processed / "evaluation_targets.jsonl",
    metadata_path=processed / "metadata.jsonl",
    generated_paths=generated,
    output_path=out / "standard_evaluation.json",
    bertscore_model=encoder,
    ner_model="en_ner_bc5cdr_md",
    require_proposal_metrics=True,
    judgment_scores_path=out / "three_judge_scores.json.examples.jsonl",
    gpu_hour_usd=1.0,
    api_input_usd_per_million=0.10,
    api_output_usd_per_million=0.50,
    bootstrap_resamples=2000,
    bootstrap_seed=282,
)
write_json(out / "completion_result.json", result)
stage("Metrics complete; preparing final report")
