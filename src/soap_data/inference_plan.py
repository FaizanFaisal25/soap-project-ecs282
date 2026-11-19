"""Offline full-run preparation and explicit execution of a reviewed run plan."""

from __future__ import annotations

import concurrent.futures
import importlib.metadata
import json
import os
import platform
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from .generation import PROMPT_TEMPLATES, PROMPT_VERSION, _select_prompt
from .io import read_json, read_jsonl, sha256_file, stable_hash, write_json
from .refinement import REVISION_INSTRUCTIONS
from .rq1 import (
    FEEDBACK_PROMPT,
    RERANK_PROMPT,
    RQ1_NOTE_BUDGETS,
    RQ1_RUNNER_VERSION,
    _proposal_model_role,
    _validate_aux_endpoint,
    run_rq1,
)
from .runtime import huggingface_cache
from .telemetry import configure_endpoint_limit, tokenizer_guard, utc_now


def validate_auxiliary_readiness(root: Path, plan: dict[str, Any]) -> None:
    """Gate on workflow validity; model-quality findings are study outcomes."""
    relative = plan["auxiliary"].get("readiness_report")
    if not relative or not (root / relative).is_file():
        raise ValueError(
            "A passing live auxiliary readiness report is required before the full run"
        )
    report = read_json(root / relative)
    expected = {
        "feedback": stable_hash(FEEDBACK_PROMPT),
        "revision": stable_hash(REVISION_INSTRUCTIONS),
        "reranking": stable_hash(RERANK_PROMPT),
    }
    if report.get("workflow_checks_passed") is not True:
        raise ValueError(
            "Live auxiliary parsing/transport checks have not passed; full run blocked"
        )
    if report.get("prompt_sha256") != expected:
        raise ValueError("Readiness audit prompts differ from the current prompts")
    if report.get("refinement_contract_sha256") != sha256_file(
        Path(__file__).with_name("refinement.py")
    ):
        raise ValueError("Readiness audit feedback contract differs from the current code")
    if report.get("model") != plan["auxiliary"]["model"] or report.get("base_url") != plan[
        "auxiliary"
    ].get("base_url"):
        raise ValueError("Readiness audit model/endpoint differs from the full run")


def generation_metadata_hash(rows: list[dict[str, Any]]) -> str:
    """API eligibility can be approved later without changing the generator inputs."""
    return stable_hash(
        [
            {
                **row,
                "study": {
                    k: v for k, v in row.get("study", {}).items() if k != "external_api_allowed"
                },
            }
            for row in rows
        ]
    )


def request_counts(models: list[dict[str, Any]], conversations: int = 364) -> list[dict[str, Any]]:
    counts = []
    for model in models:
        full = _proposal_model_role(model["model"]) == "proposal_full_method_model"
        drafts = conversations * (max(RQ1_NOTE_BUDGETS) if full else 1)
        revisions = conversations if full else 0
        counts.append(
            {
                "model": model["model"],
                "gpu_index": model["gpu_index"],
                "draft_requests": drafts,
                "revision_requests": revisions,
                "local_requests_total": drafts + revisions,
                "feedback_requests": conversations if full else 0,
                "reranking_requests": conversations * 3 if full else 0,
                "final_condition_outputs": conversations * (5 if full else 1),
            }
        )
    return counts


def _source_hashes(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted((root / "src").rglob("*.py"))}


def _processes() -> list[dict[str, Any]]:
    result = subprocess.run(
        ["ps", "-eo", "uid,pid,args"], check=True, capture_output=True, text=True
    )
    processes = []
    for line in result.stdout.splitlines()[1:]:
        fields = line.strip().split(None, 2)
        if len(fields) != 3:
            continue
        try:
            argv = shlex.split(fields[2])
        except ValueError:
            continue
        if len(argv) < 4 or Path(argv[1]).name != "vllm" or argv[2] != "serve":
            continue
        processes.append({"uid": int(fields[0]), "pid": int(fields[1]), "argv": argv})
    return processes


def serving_contract(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Inspect process arguments only; do not call any server endpoint."""
    processes = _processes()
    records = []
    for model in plan["models"]:
        expected = {
            "--revision": model["revision"],
            "--tokenizer-revision": model["revision"],
            "--max-model-len": str(plan["max_model_len"]),
            "--max-num-seqs": str(plan["concurrency"]),
            "--dtype": "bfloat16",
            "--generation-config": "vllm",
            "--gpu-memory-utilization": "0.97",
        }
        port = model["base_url"].split(":")[-1].split("/")[0]
        matches = [
            p
            for p in processes
            if model["model"] in p["argv"]
            and "--port" in p["argv"]
            and p["argv"][p["argv"].index("--port") + 1] == port
        ]
        mismatches = []
        if len(matches) != 1 or matches[0]["uid"] != os.getuid():
            mismatches.append("Expected exactly one matching server owned by this user")
        else:
            argv = matches[0]["argv"]
            for name, value in expected.items():
                actual = argv[argv.index(name) + 1] if name in argv else None
                if actual != value:
                    mismatches.append(f"{name}: expected {value}, observed {actual}")
            if "--enable-request-id-headers" not in argv:
                mismatches.append("Request-ID response headers are not enabled")
            if "--enable-prompt-tokens-details" not in argv:
                mismatches.append("Cached prompt-token usage details are not enabled")
            try:
                environment = Path(f"/proc/{matches[0]['pid']}/environ").read_bytes().split(b"\0")
            except OSError:
                environment = []
            visible = next(
                (
                    e.split(b"=", 1)[1].decode()
                    for e in environment
                    if e.startswith(b"CUDA_VISIBLE_DEVICES=")
                ),
                None,
            )
            if visible != str(model["gpu_index"]):
                mismatches.append("CUDA_VISIBLE_DEVICES differs from the assigned GPU")
        records.append(
            {
                "model": model["model"],
                "ready": not mismatches,
                "pid": matches[0]["pid"] if len(matches) == 1 else None,
                "mismatches": mismatches,
            }
        )
    return records


def _validate_plan(plan: dict[str, Any]) -> None:
    if (
        type(plan["concurrency"]) is not int
        or plan["concurrency"] not in {32, 64}
        or plan["temperature"] != 0.8
    ):
        raise ValueError("The full-run profile requires concurrency 32 or 64 and temperature 0.8")
    if plan["n_values"] != list(RQ1_NOTE_BUDGETS):
        raise ValueError("The full-run profile requires fixed N=2/4/8")
    expected = {"google/gemma-4-E4B-it", "google/gemma-4-E2B-it", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"}
    if {m["model"] for m in plan["models"]} != expected or len(plan["models"]) != 4:
        raise ValueError("Plan must contain exactly the four study generators")
    if sorted(m["gpu_index"] for m in plan["models"]) != [2, 3, 4, 5]:
        raise ValueError("The machine profile assigns one model to each of GPUs 2–5")
    for model in plan["models"]:
        if not isinstance(model.get("revision"), str) or len(model["revision"]) != 40:
            raise ValueError("Each model needs an immutable cached revision")


def prepare_inference(*, project_root: Path, plan_path: Path, output_root: Path) -> dict[str, Any]:
    """Freeze settings, audit token lengths, and write commands without inference or HTTP."""
    root, output = project_root.resolve(), output_root.resolve()
    plan = read_json(plan_path)
    _validate_plan(plan)
    plan["hf_cache"] = str(Path(plan.get("hf_cache", huggingface_cache())).expanduser().resolve())
    inputs_path = root / "data/processed/v1/evaluation_inputs.jsonl"
    metadata_path = root / "data/processed/v1/metadata.jsonl"
    inputs, metadata = read_jsonl(inputs_path), read_jsonl(metadata_path)
    by_id = {r["example_id"]: r for r in metadata}
    ids = [r["example_id"] for r in inputs]
    if len(inputs) != 364 or len(set(ids)) != 364:
        raise ValueError("Full inference must use all 364 unique frozen inputs")
    if any(set(r) != {"schema_version", "example_id", "conversation"} for r in inputs):
        raise ValueError("Generation input must contain only the target-free canonical fields")
    selected = [by_id[example_id] for example_id in ids]
    if any(r["study"]["partition"] != "evaluation" for r in selected):
        raise ValueError("Development data cannot enter the evaluation run")
    counts = Counter(r["source"]["dataset"] for r in selected)
    if counts != {"aci_bench": 207, "primock57": 57, "omi_health": 100}:
        raise ValueError("Evaluation dataset composition differs from the frozen cohort")
    build = read_json(root / "data/processed/v1/build_manifest.json")
    for path in (inputs_path, metadata_path):
        if sha256_file(path) != build["output_sha256"][path.name]:
            raise ValueError("Processed inputs/metadata no longer match their build manifest")
    output.mkdir(parents=True, exist_ok=True)
    token_reports = []
    for model in plan["models"]:
        path = (
            Path(plan["hf_cache"])
            / ("models--" + model["model"].replace("/", "--"))
            / "snapshots"
            / model["revision"]
        )
        guard = tokenizer_guard(path, plan["max_model_len"])
        tokens = []
        for row in inputs:
            source = by_id[row["example_id"]]["source"]
            prompt_id, prompt = _select_prompt(
                source["dataset"], source["dataset_metadata"].get("subset")
            )
            payload = {
                "messages": [
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": "Write the clinical note in the reference style requested "
                        "above from this conversation:\n\n" + row["conversation"]["raw_text"],
                    },
                ],
                "max_tokens": plan["max_tokens"],
                "chat_template_kwargs": {"enable_thinking": False},
            }
            tokens.append(
                {"example_id": row["example_id"], "prompt_id": prompt_id, **guard(payload)}
            )
        token_reports.append(
            {
                "model": model["model"],
                "revision": model["revision"],
                "tokenizer_path": str(path),
                "max_input_tokens": max(t["input_tokens"] for t in tokens),
                "requests": tokens,
            }
        )
    write_json(output / "token_audit.json", token_reports)
    write_json(
        output / "prompts.json",
        {
            "version": PROMPT_VERSION,
            "templates": PROMPT_TEMPLATES,
            "feedback": FEEDBACK_PROMPT,
            "reranking": RERANK_PROMPT,
        },
    )
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version", "--format=csv"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    versions = {}
    for package in ("vllm", "torch", "transformers", "tokenizers", "pyarrow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    servers = serving_contract(plan)
    auxiliary = plan["auxiliary"]
    auxiliary_blockers = []
    if not auxiliary.get("base_url"):
        auxiliary_blockers.append("Hosted GPT-6 Luna provider endpoint is not configured")
    if (
        auxiliary.get("input_usd_per_million") is None
        or auxiliary.get("output_usd_per_million") is None
    ):
        auxiliary_blockers.append("Verified provider input/output prices are not configured")
    if not os.environ.get(auxiliary["api_key_env"]):
        auxiliary_blockers.append("Hosted auxiliary API key is not set")
    try:
        validate_auxiliary_readiness(root, plan)
    except ValueError as exc:
        auxiliary_blockers.append(str(exc))
    if read_json(root / "configs/cohort_v1.json").get("external_api_allowed") is not True or any(
        r["study"].get("external_api_allowed") is not True for r in selected
    ):
        auxiliary_blockers.append("External processing remains disabled in cohort config/metadata")
    plan_copy = output / "run_plan.json"
    write_json(plan_copy, plan)
    prepared = {
        "prepared_version": 1,
        "rq1_runner_version": RQ1_RUNNER_VERSION,
        "prepared_at_utc": utc_now(),
        "project_root": str(root),
        "output_root": str(output),
        "plan_path": str(plan_copy),
        "plan_sha256": sha256_file(plan_copy),
        "input_path": str(inputs_path),
        "input_sha256": sha256_file(inputs_path),
        "metadata_path": str(metadata_path),
        "metadata_sha256_at_preparation": sha256_file(metadata_path),
        "generation_metadata_sha256": generation_metadata_hash(selected),
        "prompt_sha256": stable_hash(PROMPT_TEMPLATES),
        "source_sha256": _source_hashes(root),
        "serving_script_sha256": {
            str(root.parent / "vllm" / name): sha256_file(root.parent / "vllm" / name)
            for name in ("start_gemma_vllm_cluster.sh", "start_qwen3_vllm_cluster.sh")
            if (root.parent / "vllm" / name).exists()
        },
        "proposal_sha256": sha256_file(root.parent / "paper/soap_paper_ecs282.pdf")
        if (root.parent / "paper/soap_paper_ecs282.pdf").exists()
        else None,
        "cohort_artifact_sha256": {
            name: sha256_file(root / "data/processed/v1" / name)
            for name in (
                "build_manifest.json",
                "judge_subset_ids.json",
                "aci_official_test_ids.json",
            )
            if (root / "data/processed/v1" / name).exists()
        },
        "software": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            **versions,
        },
        "gpu_inventory_csv": gpu,
        "cohort_counts": dict(counts),
        "request_counts": request_counts(plan["models"]),
        "serving_contract": servers,
        "draft_phase_blockers": []
        if all(s["ready"] for s in servers)
        else ["Restart the four servers with the prepared revision/context/concurrency settings"],
        "completion_phase_additional_blockers": auxiliary_blockers,
        "inference_requests_made": 0,
        "http_requests_made": 0,
    }
    write_json(output / "prepared.json", prepared)
    _write_commands(root, output, plan, Path(sys.executable))
    return {
        "prepared_path": str(output / "prepared.json"),
        "request_counts": prepared["request_counts"],
        "draft_phase_blockers": prepared["draft_phase_blockers"],
        "completion_phase_additional_blockers": auxiliary_blockers,
        "inference_requests_made": 0,
    }


def _write_commands(root: Path, output: Path, plan: dict[str, Any], python: Path) -> None:
    launcher_dir = root.parent / "vllm"
    starts = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(launcher_dir))}",
        f"export PATH={shlex.quote(str(python.parent))}:$PATH",
    ]
    for model in plan["models"]:
        gemma = "gemma" in model["model"]
        script = "start_gemma_vllm_cluster.sh" if gemma else "start_qwen3_vllm_cluster.sh"
        variant = model["model"].split("-")[-2] if gemma else model["model"].split("-")[-1]
        starts.append(
            f"START_GPU_ID={model['gpu_index']} GPU_COUNT=1 "
            f"MODEL_REVISION={shlex.quote(model['revision'])} "
            f"MAX_MODEL_LEN={plan['max_model_len']} MAX_NUM_SEQS={plan['concurrency']} "
            f"bash {script} {variant}"
        )
    (output / "start_servers.sh").write_text("\n".join(starts) + "\n")
    restart_command = [
        str(python),
        "-m",
        "soap_data.cli",
        "restart-inference-servers",
        "--prepared",
        str(output / "prepared.json"),
    ]
    (output / "restart_servers.sh").write_text(
        f"#!/bin/bash\nset -euo pipefail\ncd {shlex.quote(str(root))}\n"
        f"export PYTHONPATH=src\n{shlex.join(restart_command)}\n"
    )
    for phase in ("drafts", "complete"):
        command = [
            str(python),
            "-m",
            "soap_data.cli",
            "run-inference",
            "--prepared",
            str(output / "prepared.json"),
            "--phase",
            phase,
        ]
        if phase == "complete":
            command.append("--resume")
        text = (
            f"#!/bin/bash\nset -euo pipefail\ncd {shlex.quote(str(root))}\n"
            f'export PYTHONPATH=src\n{shlex.join(command)} "$@"\n'
        )
        (output / f"run_{phase}.sh").write_text(text)


def restart_inference_servers(*, prepared_path: Path) -> dict[str, Any]:
    """Explicit future action; preparation never invokes this function."""
    prepared = read_json(prepared_path)
    root = Path(prepared["project_root"])
    if _source_hashes(root) != prepared["source_sha256"]:
        raise ValueError("Code changed after preparation; prepare again before restarting servers")
    plan_path = Path(prepared["plan_path"])
    if sha256_file(plan_path) != prepared["plan_sha256"]:
        raise ValueError("Plan changed")
    plan = read_json(plan_path)
    _validate_plan(plan)
    _verify_serving_scripts(prepared)
    processes = _processes()
    stop = []
    for model in plan["models"]:
        port = int(model["base_url"].split(":")[-1].split("/")[0])
        matches = [
            p
            for p in processes
            if "--port" in p["argv"] and p["argv"][p["argv"].index("--port") + 1] == str(port)
        ]
        if matches:
            if (
                len(matches) != 1
                or matches[0]["uid"] != os.getuid()
                or model["model"] not in matches[0]["argv"]
            ):
                raise ValueError(f"Port {port} is used by a different server; no processes stopped")
            stop.append(matches[0]["pid"])
        else:
            with socket.socket() as connection:
                connection.settimeout(1)
                if connection.connect_ex(("127.0.0.1", port)) == 0:
                    raise ValueError(
                        f"Port {port} is occupied by another service; no processes stopped"
                    )
    for pid in stop:
        os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 90
    while True:
        memory = subprocess.run(
            [
                "nvidia-smi",
                "--id=2,3,4,5",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        if all(float(line.strip()) < 256 for line in memory.stdout.splitlines()):
            break
        if time.monotonic() > deadline:
            raise ValueError(
                "GPUs did not become free after graceful shutdown; no new servers launched"
            )
        time.sleep(1)
    session = "soap-rq1-" + uuid.uuid4().hex[:10]
    output = Path(prepared["output_root"])
    command = "set -euo pipefail\n" + shlex.join(["bash", str(output / "start_servers.sh")])
    command += "\nexec sleep infinity"
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", session, shlex.join(["bash", "-lc", command])],
        check=True,
    )
    result = {
        "at_utc": utc_now(),
        "stopped_server_pids": stop,
        "tmux_session": session,
        "status": "launched; allow model loading and warmup before inference",
    }
    write_json(output / "server_restart.json", result)
    return result


def _verify_endpoint_models(plan: dict[str, Any]) -> None:
    """Only GET model metadata, after explicit execution; no warmup generation requests."""
    for model in plan["models"]:
        headers = {}
        if os.environ.get("VLLM_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
        request = urllib.request.Request(model["base_url"] + "/models", headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                listing = json.load(response)
        except OSError:
            raise ValueError(
                f"{model['model']} is not ready; allow server startup to complete"
            ) from None
        data = listing.get("data", [])
        if len(data) != 1 or data[0].get("id") != model["model"]:
            raise ValueError("Served model identity differs from the frozen plan")
        if data[0].get("max_model_len", plan["max_model_len"]) != plan["max_model_len"]:
            raise ValueError("Served context window differs from the frozen plan")


def _verify_serving_scripts(prepared: dict[str, Any]) -> None:
    if any(
        sha256_file(Path(path)) != digest
        for path, digest in prepared.get("serving_script_sha256", {}).items()
    ):
        raise ValueError("Serving scripts changed after preparation; prepare the plan again")


def execute_inference(*, prepared_path: Path, phase: str, resume: bool = False) -> dict[str, Any]:
    """This explicit entry point is the only plan function that can perform inference."""
    prepared = read_json(prepared_path)
    root = Path(prepared["project_root"])
    if _source_hashes(root) != prepared["source_sha256"]:
        raise ValueError("Code changed after preparation; prepare the plan again")
    plan_path = Path(prepared["plan_path"])
    if sha256_file(plan_path) != prepared["plan_sha256"]:
        raise ValueError("Frozen run plan changed; prepare the plan again")
    plan = read_json(plan_path)
    _validate_plan(plan)
    _verify_serving_scripts(prepared)
    if sha256_file(Path(prepared["input_path"])) != prepared["input_sha256"]:
        raise ValueError("Frozen inference inputs changed")
    metadata = {r["example_id"]: r for r in read_jsonl(Path(prepared["metadata_path"]))}
    inputs = read_jsonl(Path(prepared["input_path"]))
    if (
        generation_metadata_hash([metadata[r["example_id"]] for r in inputs])
        != prepared["generation_metadata_sha256"]
    ):
        raise ValueError("Generation metadata changed after preparation")
    if not all(s["ready"] for s in serving_contract(plan)):
        raise ValueError("Servers do not match the frozen serving contract; restart them first")
    if phase not in {"drafts", "complete"}:
        raise ValueError("Select drafts or complete")
    for model in plan["models"]:
        configure_endpoint_limit(model["base_url"], plan["concurrency"])
    if phase == "complete":
        auxiliary = plan["auxiliary"]
        validate_auxiliary_readiness(root, plan)
        if not auxiliary.get("base_url") or not auxiliary.get("model"):
            raise ValueError("Configure hosted GPT-6 Luna before the completion phase")
        if (
            auxiliary.get("input_usd_per_million") is None
            or auxiliary.get("output_usd_per_million") is None
        ):
            raise ValueError("Set verified auxiliary API prices before the completion phase")
        _validate_aux_endpoint(
            base_url=auxiliary["base_url"],
            api_key_env=auxiliary["api_key_env"],
            allow_external=bool(auxiliary.get("allow_external")),
            config_external_allowed=read_json(root / "configs/cohort_v1.json").get(
                "external_api_allowed"
            )
            is True,
            metadata_rows=[metadata[r["example_id"]] for r in inputs],
        )
        configure_endpoint_limit(auxiliary["base_url"], plan["concurrency"])
    _verify_endpoint_models(plan)
    output = Path(prepared["output_root"])

    def run(model: dict[str, Any]):
        full = _proposal_model_role(model["model"]) == "proposal_full_method_model"
        auxiliary = plan["auxiliary"]
        model_dir = output / model["name"]
        tokenizer = (
            Path(plan["hf_cache"])
            / ("models--" + model["model"].replace("/", "--"))
            / "snapshots"
            / model["revision"]
        )
        return run_rq1(
            project_root=root,
            input_path=Path(prepared["input_path"]),
            metadata_path=Path(prepared["metadata_path"]),
            output_path=model_dir
            / ("drafts.jsonl" if phase == "drafts" and full else "notes.jsonl"),
            model=model["model"],
            base_url=model["base_url"],
            model_revision=model["revision"],
            serving_fingerprint=stable_hash(
                {
                    "software": prepared["software"],
                    "serving_scripts": prepared["serving_script_sha256"],
                }
            ),
            tokenizer_path=tokenizer,
            max_model_len=plan["max_model_len"],
            phase=phase if full else "complete",
            partition="evaluation",
            methods=["direct", "refinement", "best_of_n"] if full else ["direct"],
            concurrency=plan["concurrency"],
            max_tokens=plan["max_tokens"],
            temperature=plan["temperature"],
            seed=plan["seed"],
            gpu_index=model["gpu_index"],
            request_log_path=model_dir / "requests.jsonl",
            resume=resume,
            auxiliary_base_url=auxiliary.get("base_url") if full and phase == "complete" else None,
            auxiliary_model=auxiliary["model"] if full and phase == "complete" else None,
            allow_external=bool(auxiliary.get("allow_external")),
            auxiliary_api_key_env=auxiliary["api_key_env"],
            auxiliary_input_usd_per_million=auxiliary.get("input_usd_per_million") or 0,
            auxiliary_output_usd_per_million=auxiliary.get("output_usd_per_million") or 0,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(run, plan["models"]))
    write_json(output / f"{phase}_execution.json", {"at_utc": utc_now(), "runs": results})
    return {"phase": phase, "runs": results}
