"""Bounded live readiness checks; development first, then frozen dataset smoke."""

import concurrent.futures as futures
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from soap_data.generation import _select_prompt
from soap_data.io import read_json, read_jsonl, sha256_file, stable_hash, write_json
from soap_data.judging import (
    SHARED_RUBRIC,
    _chat,
    _extract_claims,
    _extract_facts,
    _validate_labels,
)
from soap_data.prompt_context import CLINICAL_TASK_CONTEXT
from soap_data.refinement import (
    REVISION_INSTRUCTIONS,
    feedback_messages,
    feedback_schema,
    revision_messages,
    validate_feedback_references,
)
from soap_data.rq1 import (
    FEEDBACK_PROMPT,
    RERANK_PROMPT,
    _call_chat,
    _parse_json_object,
    _select_candidate,
    _stable_seed,
)
from soap_data.telemetry import (
    RequestLog,
    configure_endpoint_limit,
    request_context,
    tokenizer_guard,
    utc_now,
)


def main():
    root = Path(__file__).resolve().parents[1]
    out = (
        root
        / "data/evaluations"
        / ("luna_readiness_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    )
    out.mkdir()
    Path("/tmp/soap_luna_readiness_path").write_text(str(out))
    for line in (root / ".env").read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
    assert os.environ.get("OPENAI_API_KEY")
    plan = read_json(root / "configs/rq1_full_run.json")
    models = [m for m in plan["models"] if m["name"] in ("gemma_e4b", "qwen_4b")]
    config = {
        "purpose": "Live readiness, development plus confirmatory dataset audit",
        "at_utc": utc_now(),
        "openai_concurrency_limit": 64,
        "feedback_prompt_sha256": stable_hash(FEEDBACK_PROMPT),
        "revision_prompt_sha256": stable_hash(REVISION_INSTRUCTIONS),
        "rerank_prompt_sha256": stable_hash(RERANK_PROMPT),
        "authorization": (
            "User authorized a live multi-dataset pilot with up to 64 parallel OpenAI calls."
        ),
    }
    write_json(out / "configuration.json", config)
    config["source_sha256"] = {
        str(p.relative_to(root)): sha256_file(p) for p in sorted((root / "src").rglob("*.py"))
    }
    config["pilot_script_sha256"] = sha256_file(Path(__file__))
    config["readiness_policy"] = (
        "Transport/parsing/data-integrity checks only. Quality findings are experimental outcomes."
    )
    write_json(out / "configuration.json", config)
    log = RequestLog(out / "requests.jsonl", config)
    configure_endpoint_limit("https://api.openai.com/v1", 64)
    for m in models:
        configure_endpoint_limit(m["base_url"], 64)
    guards = {
        m["name"]: tokenizer_guard(
            Path(plan["hf_cache"])
            / ("models--" + m["model"].replace("/", "--"))
            / "snapshots"
            / m["revision"],
            32768,
        )
        for m in models
    }
    write_json(
        out / "prompts.json",
        {
            "feedback": FEEDBACK_PROMPT,
            "revision": REVISION_INSTRUCTIONS,
            "reranking": RERANK_PROMPT,
        },
    )
    api_executor = futures.ThreadPoolExecutor(max_workers=64)
    local_executor = futures.ThreadPoolExecutor(max_workers=64)

    def call(op, stage, ex, messages, m=None, max_tokens=2048, seed=None, response_schema=None):
        local = m is not None
        context = {"log": log, "operation_id": op, "stage": stage, "example_id": ex}
        if local:
            context["context_preflight"] = guards[m["name"]](
                {
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            )
        with request_context(context):
            result = _call_chat(
                base_url=m["base_url"] if local else "https://api.openai.com/v1",
                model=m["model"] if local else "gpt-6-luna",
                messages=messages,
                temperature=0.8 if local else 0,
                max_tokens=max_tokens,
                seed=seed,
                timeout=180,
                api_key_env="VLLM_API_KEY" if local else "OPENAI_API_KEY",
                local=local,
                json_mode=not local,
                response_schema=response_schema,
            )
        log.complete(op, result)
        assert result["finish_reason"] == "stop" and result["text"].strip()
        return result

    AUDIT = (
        CLINICAL_TASK_CONTEXT
        + """
    The user message supplies conversation, feedback, and revised_note. Feedback entries
    have issue_id,
    issue (a proposed edit), action, evidence and evidence_source. Conversation evidence
    supports facts;
    draft evidence only locates a potentially unsupported claim. Use the complete
    conversation as the
    authority. No previous messages, experiment context, or reference note are needed.
    For each feedback item, determine whether its source-supported factual change is
    reflected in the
    revised note. Check every occurrence; equivalent paraphrases count. Do not require
    unsupported
    edits, verbatim wording, clinical inferences, or unrelated additional detail.
    Return JSON only: {"items":[{"issue_id":"I1",
    "status":"applied|not_applied|not_supported|unclear","explanation":"short explanation",
    "note_quote":"exact unresolved note span or empty string"}]}.
    Use applied for a substantive correction made; not_applied for a supported correction
    still missed;
    not_supported when the proposed edit itself is unsupported; unclear for genuinely
    ambiguous evidence.
    Return exactly one item per feedback ID in supplied order, or an empty items array for
    no feedback.
    These observations are experimental outcomes and never determine technical readiness.
    """
    )

    def pool_tasks(cases):
        jobs = []
        for c in cases:
            for i in range(8):
                scope = "shared" if i == 0 else "best_of_n_shared"
                seed = _stable_seed(282, c["example_id"], f"{scope}-draft-{i}")
                msg = [
                    {"role": "system", "content": c["system"]},
                    {
                        "role": "user",
                        "content": "Write the clinical note in the reference style requested above "
                        "from this conversation:\n\n" + c["conversation"],
                    },
                ]
                jobs.append(
                    (
                        c,
                        i,
                        local_executor.submit(
                            call,
                            c["key"] + f":draft{i}",
                            "development_draft",
                            c["example_id"],
                            msg,
                            c["model"],
                            4096,
                            seed,
                        ),
                    )
                )
        for c, i, f in jobs:
            c["pool"][i] = f.result()

    def run_phase(label, cases):
        state = {"phase": label, "status": "running", "cases": len(cases), "at_utc": utc_now()}
        write_json(out / "progress.json", state)
        pending = []
        for c in cases:
            pending.append(
                (
                    c,
                    "feedback",
                    api_executor.submit(
                        call,
                        c["key"] + ":feedback",
                        label + "_feedback",
                        c["example_id"],
                        feedback_messages(FEEDBACK_PROMPT, c["conversation"], c["pool"][0]["text"]),
                        response_schema=feedback_schema(c["conversation"], c["pool"][0]["text"]),
                    ),
                )
            )
            for n in (2, 4, 8):
                pool = [
                    {"candidate_id": f"candidate-{i}", "note": p["text"]}
                    for i, p in enumerate(c["pool"][:n])
                ]
                user = (
                    "Dataset-specific note instructions:\n"
                    + c["system"]
                    + "\n\nConversation:\n"
                    + c["conversation"]
                    + "\n\nCandidate notes:\n"
                    + json.dumps(pool, ensure_ascii=False)
                )
                pending.append(
                    (
                        c,
                        n,
                        api_executor.submit(
                            call,
                            c["key"] + f":rank{n}",
                            label + f"_rank{n}",
                            c["example_id"],
                            [
                                {"role": "system", "content": RERANK_PROMPT},
                                {"role": "user", "content": user},
                            ],
                            max_tokens=256,
                        ),
                    )
                )
        for c, kind, f in pending:
            r = f.result()
            if kind == "feedback":
                c["feedback_response"] = r
                c["feedback"] = validate_feedback_references(
                    _parse_json_object(r["text"]), c["conversation"], c["pool"][0]["text"]
                )
            else:
                c["selections"][str(kind)] = {
                    "id": _select_candidate(
                        _parse_json_object(r["text"]), {f"candidate-{i}" for i in range(kind)}
                    ),
                    "response": r,
                }
        revisions = []
        for c in cases:
            messages = revision_messages(
                c["system"], c["conversation"], c["pool"][0]["text"], c["feedback"]
            )
            revisions.append(
                (
                    c,
                    local_executor.submit(
                        call,
                        c["key"] + ":revision",
                        label + "_revision",
                        c["example_id"],
                        messages,
                        c["model"],
                        4096,
                        _stable_seed(282, c["example_id"], "revision"),
                    ),
                )
            )
        for c, f in revisions:
            c["revision"] = f.result()
        audits = []
        for c in cases:
            msg = [
                {"role": "system", "content": AUDIT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "conversation": c["conversation"],
                            "feedback": c["feedback"],
                            "revised_note": c["revision"]["text"],
                        },
                        ensure_ascii=False,
                    ),
                },
            ]
            audits.append(
                (
                    c,
                    api_executor.submit(
                        call,
                        c["key"] + ":adherence",
                        label + "_adherence",
                        c["example_id"],
                        msg,
                        max_tokens=4096,
                    ),
                )
            )
        unresolved = []
        for c, f in audits:
            c["adherence_response"] = f.result()
            c["adherence"] = _parse_json_object(c["adherence_response"]["text"])["items"]
            assert [i["issue_id"] for i in c["adherence"]] == [i["issue_id"] for i in c["feedback"]]
            assert all(
                i["status"] in {"applied", "not_applied", "not_supported", "unclear"}
                for i in c["adherence"]
            )
            c["unresolved"] = [i for i in c["adherence"] if i["status"] == "not_applied"]
            unresolved.extend({"case": c["key"], **i} for i in c["unresolved"])
            write_json(out / (c["key"].replace(":", "_") + ".json"), c)
        write_json(
            out / (label + ".json"),
            {
                "cases": len(cases),
                "feedback_validation_passes": len(cases),
                "rerank_calls": 3 * len(cases),
                "revisions_completed": len(cases),
                "unresolved_supported_feedback": unresolved,
            },
        )
        print(label, json.dumps({"cases": len(cases), "unresolved": unresolved}), flush=True)
        return unresolved

    def make_case(m, r, label, group):
        s = r.get("source", {})
        _, system = _select_prompt(
            s.get("dataset", "omi_health"), s.get("dataset_metadata", {}).get("subset")
        )
        return {
            "key": label + ":" + m["name"] + ":" + r["example_id"],
            "model": m,
            "group": group,
            "example_id": r["example_id"],
            "conversation": r["conversation"]["raw_text"],
            "system": system,
            "pool": [None] * 8,
            "selections": {},
        }

    try:
        dev = read_jsonl(root / "data/processed/v1/development.jsonl")[:8]
        development = [make_case(m, r, "development", "omi_health") for m in models for r in dev]
        previous = read_json(root / "data/evaluations/luna_auxiliary_readiness.json")[
            "source_audit_directory"
        ]
        old_cases = read_json(Path(previous) / "development_cases.json")
        old_by_key = {c["key"]: c for c in old_cases}
        for c in development:
            c["pool"] = old_by_key[c["key"]]["pool"]
        unresolved = run_phase("development", development)
        write_json(out / "development_cases.json", development)
        # Freeze before confirmatory evaluation samples; do not tune on their results.
        write_json(
            out / "freeze.json",
            {**config, "frozen_at_utc": utc_now(), "development_unresolved_count": len(unresolved)},
        )
        # Quality findings do not block workflow readiness.
        development_unresolved = unresolved
        inputs = read_jsonl(root / "data/processed/v1/evaluation_inputs.jsonl")
        metadata = {
            r["example_id"]: r for r in read_jsonl(root / "data/processed/v1/metadata.jsonl")
        }
        groups = {}
        for row in sorted(inputs, key=lambda r: r["example_id"]):
            s = metadata[row["example_id"]]["source"]
            group = s["dataset"]
            if group == "aci_bench":
                group += ":" + s["dataset_metadata"]["subset"]
            groups.setdefault(group, {**row, "source": s})
        confirmation = []
        for m in models:
            saved = {
                r["example_id"]: r
                for r in read_jsonl(root / "data/runs/rq1_v5_c64" / m["name"] / "drafts.jsonl")
            }
            for group, row in groups.items():
                c = make_case(m, row, "confirmation", group)
                c["pool"] = saved[c["example_id"]]["candidates"]
                confirmation.append(c)
        unresolved = run_phase("confirmation", confirmation)
        write_json(out / "confirmation_cases.json", confirmation)
        write_json(
            out / "summary.json",
            {
                "status": "passed_workflow_checks",
                "configuration": config,
                "development_cases": 16,
                "confirmation_cases": 10,
                "unresolved_supported_feedback": development_unresolved + unresolved,
                "request_summary": log.summary(),
                "finished_at_utc": utc_now(),
            },
        )
        # Additional final-judge path uses development data and one shared fact list.
        selected = [next(c for c in development if c["model"]["name"] == m["name"]) for m in models]
        assert selected[0]["conversation"] == selected[1]["conversation"]
        judge_kw = {
            "base_url": "https://api.openai.com/v1",
            "model": "gpt-6-luna",
            "timeout": 180,
            "local": False,
            "api_key_env": "OPENAI_API_KEY",
        }
        # Keep the actual judging/extraction builders, routing their existing payloads
        # through the timed journal transport for this pilot only.
        from unittest.mock import patch

        from soap_data.telemetry import request_chat

        def traced_request(url, *, payload, timeout, api_key_env, **kwargs):
            return request_chat(
                url,
                payload=payload,
                timeout=timeout,
                api_key_env=api_key_env,
                retries=2,
                context={"log": log, "stage": "evidence_and_judging", "local": False},
            )

        with patch("soap_data.judging._request_json", side_effect=traced_request):
            facts = _extract_facts(selected[0]["conversation"], **judge_kw)
            claims = list(
                api_executor.map(
                    lambda c: _extract_claims(c["revision"]["text"], **judge_kw), selected
                )
            )
            write_json(out / "shared_facts.json", facts)

            def judge_one(pair):
                c, claim = pair
                user = json.dumps(
                    {
                        "conversation": c["conversation"],
                        "candidate_note": c["revision"]["text"],
                        "conversation_facts": facts["facts"],
                        "candidate_claims": claim["claims"],
                    },
                    ensure_ascii=False,
                )
                text, usage = _chat(**judge_kw, system=SHARED_RUBRIC, user=user, max_tokens=4096)
                labels = _validate_labels(json.loads(text), facts["facts"], claim["claims"])
                result = {
                    "model_under_test": c["model"]["model"],
                    "example_id": c["example_id"],
                    "claims": claim,
                    "judgment": labels,
                    "usage": usage,
                    "judge_payload_sha256": stable_hash(json.loads(user)),
                }
                write_json(out / (c["model"]["name"] + "_judge.json"), result)
                return result

            assert len(list(api_executor.map(judge_one, zip(selected, claims)))) == 2
        assert all(f["evidence"] in selected[0]["conversation"] for f in facts["facts"])
        write_json(
            out / "evidence_and_judging_audit.json",
            {
                "status": "passed",
                "shared_fact_lists": 1,
                "claim_lists": 2,
                "judged_notes": 2,
                "identical_facts_across_judges": True,
                "reference_note_sent": False,
                "history_messages_sent": 0,
            },
        )
        summary = read_json(out / "summary.json")
        summary["request_summary"] = log.summary()
        summary["judging_path_checks_passed"] = True
        summary["finished_at_utc"] = utc_now()
        write_json(out / "summary.json", summary)
        write_json(
            out / "progress.json",
            {"status": "completed", "phase": "all stages audited", "at_utc": utc_now()},
        )
        print("COMPLETE", out, flush=True)
    except BaseException as exc:
        write_json(
            out / "failure.json",
            {
                "at_utc": utc_now(),
                "type": type(exc).__name__,
                "error": str(exc),
                "request_summary": log.summary(),
            },
        )
        print("FAILED", out, type(exc).__name__, str(exc), flush=True)
        raise
    finally:
        api_executor.shutdown()
        local_executor.shutdown()
        log.close()


if __name__ == "__main__":
    main()
