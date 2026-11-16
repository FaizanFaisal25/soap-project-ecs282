from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .acquire import acquire
from .build import build
from .evaluation import evaluate_references, score_judgments
from .generation import (
    DEFAULT_BASE_URL,
    DEFAULT_CONCURRENCY,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    generate,
)
from .inference_plan import execute_inference, prepare_inference, restart_inference_servers
from .inference_progress import display_progress, launch_inference
from .judging import run_local_judging
from .providers import load_api_keys
from .rq1 import RQ1_NOTE_BUDGETS, freeze_rq1_budgets, run_rq1


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="soap-data", description="Acquire and preprocess the SOAP study datasets"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("acquire", "build", "all"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--project-root", type=Path, default=Path.cwd())
        sub.add_argument("--raw-root", type=Path)
        sub.add_argument("--output-root", type=Path)
        sub.add_argument("--config", type=Path)
    generation = subparsers.add_parser(
        "generate", description="Generate SOAP notes using a local vLLM endpoint"
    )
    generation.add_argument("--project-root", type=Path, default=Path.cwd())
    generation.add_argument("--input", type=Path)
    generation.add_argument("--metadata", type=Path)
    generation.add_argument("--output", type=Path)
    generation.add_argument("--base-url", default=DEFAULT_BASE_URL)
    generation.add_argument("--model")
    generation.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    generation.add_argument("--limit", type=int)
    generation.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    generation.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    generation.add_argument("--timeout", type=float, default=300)
    generation.add_argument("--retries", type=int, default=2)
    generation.add_argument("--seed", type=int, default=282)
    generation.add_argument("--request-log", type=Path)
    generation.add_argument("--resume", action="store_true")
    evaluation = subparsers.add_parser(
        "evaluate", description="Score generated notes against the frozen references"
    )
    evaluation.add_argument("--project-root", type=Path, default=Path.cwd())
    evaluation.add_argument("--input", type=Path)
    evaluation.add_argument("--targets", type=Path)
    evaluation.add_argument("--metadata", type=Path)
    evaluation.add_argument("--generated", type=Path, action="append", required=True)
    evaluation.add_argument("--output", type=Path)
    evaluation.add_argument("--resource-metrics", type=Path)
    evaluation.add_argument("--judgment-scores", type=Path)
    evaluation.add_argument("--bertscore-model")
    evaluation.add_argument("--ner-model")
    evaluation.add_argument("--require-proposal-metrics", action="store_true")
    evaluation.add_argument("--gpu-hour-usd", type=float, default=1.0)
    evaluation.add_argument("--aux-api-input-usd-per-million", type=float, default=0.0)
    evaluation.add_argument("--aux-api-output-usd-per-million", type=float, default=0.0)
    evaluation.add_argument("--bootstrap-resamples", type=int, default=2000)
    evaluation.add_argument("--bootstrap-seed", type=int, default=282)
    judge = subparsers.add_parser(
        "judge",
        aliases=["judge-local"],
        description="Prepare shared evidence and run the shared SOAP-note judging rubric",
    )
    judge.add_argument("--project-root", type=Path, default=Path.cwd())
    judge.add_argument("--input", type=Path)
    judge.add_argument("--metadata", type=Path)
    judge.add_argument("--judge-subset", type=Path)
    judge.add_argument("--generated", type=Path, action="append", required=True)
    judge.add_argument("--output", type=Path)
    judge.add_argument("--evidence", type=Path)
    judge.add_argument("--base-url", default=DEFAULT_BASE_URL)
    judge.add_argument("--model")
    judge.add_argument("--profile", choices=("llama", "deepseek"))
    judge.add_argument("--extractor-model")
    judge.add_argument("--cohort-config", type=Path)
    judge.add_argument("--allow-external", action="store_true")
    judge.add_argument("--api-key-env", default="AUX_API_KEY")
    judge.add_argument("--api-input-usd-per-million", type=float, default=0.0)
    judge.add_argument("--api-output-usd-per-million", type=float, default=0.0)
    judge.add_argument("--concurrency", type=int, default=8)
    judge.add_argument("--repeats", type=int, default=1)
    judge.add_argument("--repeat-subset", type=Path)
    judge.add_argument("--max-tokens", type=int, default=4096)
    judge.add_argument("--checkpoint-dir", type=Path)
    judge.add_argument("--resume", action="store_true")
    judge.add_argument("--timeout", type=float, default=300)
    judge.add_argument("--prepare-only", action="store_true")
    score = subparsers.add_parser(
        "score-judgments", description="Validate and aggregate structured judge labels"
    )
    score.add_argument("--judgments", type=Path, action="append", required=True)
    score.add_argument("--project-root", type=Path, default=Path.cwd())
    score.add_argument("--judge-subset", type=Path)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--require-full-subset", action="store_true")
    rq1 = subparsers.add_parser(
        "rq1-run",
        description="Run shared-draft direct, refinement, and best-of-N RQ1 conditions",
    )
    rq1.add_argument("--project-root", type=Path, default=Path.cwd())
    rq1.add_argument("--input", type=Path)
    rq1.add_argument("--metadata", type=Path)
    rq1.add_argument("--output", type=Path, required=True)
    rq1.add_argument("--partition", choices=("development", "evaluation"), default="development")
    rq1.add_argument("--model")
    rq1.add_argument("--base-url", default=DEFAULT_BASE_URL)
    rq1.add_argument("--auxiliary-base-url")
    rq1.add_argument("--auxiliary-model")
    rq1.add_argument("--auxiliary-api-key-env", default="AUX_API_KEY")
    rq1.add_argument("--allow-external", action="store_true")
    rq1.add_argument("--gpu-index", type=int, default=5)
    rq1.add_argument("--no-gpu-measurement", action="store_true")
    rq1.add_argument("--methods", nargs="+", choices=("direct", "refinement", "best_of_n"))
    rq1.add_argument("--n-values", nargs="+", type=int, default=list(RQ1_NOTE_BUDGETS))
    rq1.add_argument("--budget-file", type=Path, help="Optional fixed-budget development snapshot")
    rq1.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    rq1.add_argument("--phase", choices=("drafts", "complete"), default="complete")
    rq1.add_argument("--request-log", type=Path)
    rq1.add_argument("--resume", action="store_true")
    rq1.add_argument("--model-revision")
    rq1.add_argument("--tokenizer-path", type=Path)
    rq1.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    rq1.add_argument("--limit", type=int)
    rq1.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    rq1.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    rq1.add_argument("--seed", type=int, default=282)
    rq1.add_argument("--gpu-hour-usd", type=float, default=1.0)
    rq1.add_argument("--aux-input-usd-per-million", type=float, default=0.0)
    rq1.add_argument("--aux-output-usd-per-million", type=float, default=0.0)
    rq1.add_argument("--timeout", type=float, default=300)
    freeze = subparsers.add_parser(
        "rq1-freeze-budgets",
        description="Record fixed N=2/4/8 note budgets and a validated development configuration",
    )
    freeze.add_argument("--pilot", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--target-multipliers", nargs=3, type=float, default=[2.0, 4.0, 8.0])
    prepare = subparsers.add_parser(
        "prepare-inference", description="Offline preparation only; never sends model requests"
    )
    prepare.add_argument("--project-root", type=Path, default=Path.cwd())
    prepare.add_argument("--plan", type=Path)
    prepare.add_argument("--output", type=Path)
    run = subparsers.add_parser("run-inference", description="Explicitly execute a prepared plan")
    run.add_argument("--prepared", type=Path, required=True)
    run.add_argument("--phase", choices=("drafts", "complete"), required=True)
    run.add_argument("--resume", action="store_true")
    restart = subparsers.add_parser(
        "restart-inference-servers", description="Explicitly restart servers with the prepared pins"
    )
    restart.add_argument("--prepared", type=Path, required=True)
    launch = subparsers.add_parser(
        "launch-inference", description="Supervise inference with progress and ETA"
    )
    launch.add_argument("--prepared", type=Path, required=True)
    launch.add_argument("--phase", choices=("drafts", "complete"), default="drafts")
    launch.add_argument("--restart-servers", action="store_true")
    launch.add_argument("--resume", action="store_true")
    status = subparsers.add_parser(
        "inference-status", description="Read progress and ETA without inference"
    )
    status.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    project_root = getattr(args, "project_root", Path.cwd()).resolve()
    if args.command in {"judge", "judge-local"}:
        load_api_keys(project_root / ".env")
        if args.profile:
            profile = json.loads((project_root / "configs/judge_profiles.json").read_text())[
                "profiles"
            ][args.profile]
            if args.model not in {None, profile["model"]} or args.base_url not in {
                DEFAULT_BASE_URL,
                profile["base_url"],
            }:
                raise ValueError(
                    "Explicit model/base URL conflicts with the selected judge profile"
                )
            args.model = profile["model"]
            args.base_url = profile["base_url"]
            if args.api_key_env == "AUX_API_KEY":
                args.api_key_env = profile["api_key_env"]
            if args.api_input_usd_per_million == 0:
                args.api_input_usd_per_million = profile["input_usd_per_million"]
            if args.api_output_usd_per_million == 0:
                args.api_output_usd_per_million = profile["output_usd_per_million"]
    if args.command == "inference-status":
        print(display_progress(args.run_dir))
        return
    if args.command == "launch-inference":
        launch_inference(
            prepared_path=args.prepared,
            phase=args.phase,
            resume=args.resume,
            restart_servers=args.restart_servers,
        )
        return
    if args.command == "prepare-inference":
        print(
            json.dumps(
                prepare_inference(
                    project_root=project_root,
                    plan_path=args.plan or project_root / "configs/rq1_full_run.json",
                    output_root=args.output or project_root / "data/runs/rq1_v5_c64",
                ),
                indent=2,
            )
        )
        return
    if args.command == "run-inference":
        print(
            json.dumps(
                execute_inference(
                    prepared_path=args.prepared,
                    phase=args.phase,
                    resume=args.resume,
                ),
                indent=2,
            )
        )
        return
    if args.command == "restart-inference-servers":
        print(json.dumps(restart_inference_servers(prepared_path=args.prepared), indent=2))
        return
    if args.command == "generate":
        input_path = args.input or project_root / "data/processed/v1/evaluation_inputs.jsonl"
        metadata_path = args.metadata or project_root / "data/processed/v1/metadata.jsonl"
        result = asyncio.run(
            generate(
                input_path=input_path,
                metadata_path=metadata_path,
                output_path=args.output,
                base_url=args.base_url,
                model=args.model,
                concurrency=args.concurrency,
                limit=args.limit,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                retries=args.retries,
                seed=args.seed,
                request_log_path=args.request_log,
                resume=args.resume,
            )
        )
        print(json.dumps(result, indent=2))
        if result["errors"]:
            raise SystemExit(1)
        return
    if args.command == "evaluate":
        result = evaluate_references(
            inputs_path=args.input or project_root / "data/processed/v1/evaluation_inputs.jsonl",
            targets_path=args.targets
            or project_root / "data/processed/v1/evaluation_targets.jsonl",
            metadata_path=args.metadata or project_root / "data/processed/v1/metadata.jsonl",
            generated_paths=args.generated,
            output_path=args.output or project_root / "data/evaluations/reference_metrics.json",
            resource_metrics_path=args.resource_metrics,
            judgment_scores_path=args.judgment_scores,
            bertscore_model=args.bertscore_model,
            ner_model=args.ner_model,
            require_proposal_metrics=args.require_proposal_metrics,
            gpu_hour_usd=args.gpu_hour_usd,
            api_input_usd_per_million=args.aux_api_input_usd_per_million,
            api_output_usd_per_million=args.aux_api_output_usd_per_million,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command in {"judge", "judge-local"}:
        result = run_local_judging(
            inputs_path=args.input or project_root / "data/processed/v1/evaluation_inputs.jsonl",
            metadata_path=args.metadata or project_root / "data/processed/v1/metadata.jsonl",
            judge_subset_path=args.judge_subset
            or project_root / "data/processed/v1/judge_subset_ids.json",
            generated_paths=args.generated,
            output_path=args.output or project_root / "data/evaluations/local_judgments.jsonl",
            evidence_path=args.evidence,
            base_url=args.base_url,
            model=args.model,
            extractor_model=args.extractor_model,
            allow_external=args.allow_external,
            api_key_env=args.api_key_env,
            cohort_config_path=args.cohort_config or project_root / "configs/cohort_v1.json",
            api_input_usd_per_million=args.api_input_usd_per_million,
            api_output_usd_per_million=args.api_output_usd_per_million,
            prepare_only=args.prepare_only,
            concurrency=args.concurrency,
            repeats=args.repeats,
            timeout=args.timeout,
            repeat_subset_path=args.repeat_subset,
            max_tokens=args.max_tokens,
            checkpoint_dir=args.checkpoint_dir,
            resume=args.resume,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "score-judgments":
        print(
            json.dumps(
                score_judgments(
                    args.judgments,
                    args.output,
                    require_full_subset=args.require_full_subset,
                    judge_subset_path=args.judge_subset
                    or project_root / "data/processed/v1/judge_subset_ids.json",
                ),
                indent=2,
            )
        )
        return
    if args.command == "rq1-run":
        default_input = (
            project_root / "data/processed/v1/development.jsonl"
            if args.partition == "development"
            else project_root / "data/processed/v1/evaluation_inputs.jsonl"
        )
        result = run_rq1(
            project_root=project_root,
            input_path=args.input or default_input,
            metadata_path=args.metadata or project_root / "data/processed/v1/metadata.jsonl",
            output_path=args.output,
            model=args.model,
            base_url=args.base_url,
            auxiliary_base_url=args.auxiliary_base_url,
            auxiliary_model=args.auxiliary_model,
            auxiliary_api_key_env=args.auxiliary_api_key_env,
            allow_external=args.allow_external,
            gpu_index=None if args.no_gpu_measurement else args.gpu_index,
            partition=args.partition,
            methods=args.methods,
            n_values=args.n_values,
            budget_file=args.budget_file,
            concurrency=args.concurrency,
            limit=args.limit,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            gpu_hour_usd=args.gpu_hour_usd,
            auxiliary_input_usd_per_million=args.aux_input_usd_per_million,
            auxiliary_output_usd_per_million=args.aux_output_usd_per_million,
            timeout=args.timeout,
            phase=args.phase,
            request_log_path=args.request_log,
            resume=args.resume,
            model_revision=args.model_revision,
            tokenizer_path=args.tokenizer_path,
            max_model_len=args.max_model_len,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "rq1-freeze-budgets":
        print(
            json.dumps(
                freeze_rq1_budgets(
                    pilot_path=args.pilot,
                    output_path=args.output,
                    target_multipliers=args.target_multipliers,
                ),
                indent=2,
            )
        )
        return
    raw_root = (args.raw_root or project_root / "data/raw").resolve()
    if args.command in {"acquire", "all"}:
        print(json.dumps(acquire(raw_root), indent=2))
    if args.command in {"build", "all"}:
        print(
            json.dumps(
                build(
                    project_root,
                    raw_root=raw_root,
                    output_root=args.output_root,
                    config_path=args.config,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
