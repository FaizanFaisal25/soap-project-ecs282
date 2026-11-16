"""Live EAGLE-3 compatibility test, separate from study outputs."""

import concurrent.futures
import json
import threading
import time
import urllib.request
from pathlib import Path

from soap_data.generation import _message_text, _select_prompt
from soap_data.io import read_json, read_jsonl, write_json
from soap_data.telemetry import RequestLog, request_chat, request_context, utc_now

root = Path(__file__).resolve().parents[1]
out = root / "data/evaluations/eagle3_validation"
base = "http://127.0.0.1:8010"
start = time.monotonic()
while True:
    try:
        with urllib.request.urlopen(base + "/v1/models", timeout=3) as r:
            listing = json.load(r)
        break
    except OSError:
        if time.monotonic() - start > 1200:
            raise TimeoutError("EAGLE startup exceeded20minutes")
        time.sleep(5)
print("Server ready", utc_now(), flush=True)
write_json(out / "models.json", listing)
assert listing["data"][0]["id"] == "Qwen/Qwen3-4B"
assert listing["data"][0]["max_model_len"] == 32768
inputs = read_jsonl(root / "data/processed/v1/evaluation_inputs.jsonl")
metadata = {r["example_id"]: r for r in read_jsonl(root / "data/processed/v1/metadata.jsonl")}
log = RequestLog(
    out / "requests.jsonl",
    {
        "purpose": "Isolated live EAGLE validation",
        "draft": read_json(out / "draft_pin.json"),
        "output_cap": 4096,
        "context": 32768,
        "batch_concurrency": 64,
    },
)


def metrics(name):
    with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
        text = r.read().decode()
    (out / (name + ".prom")).write_text(text)
    return {
        line.split("{")[0]: float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith("vllm:spec_decode_")
        and not line.startswith("#")
        and "_created" not in line
    }


def call(row, endpoint, temperature, stage, barrier=None):
    source = metadata[row["example_id"]]["source"]
    _, prompt = _select_prompt(source["dataset"], source["dataset_metadata"].get("subset"))
    payload = {
        "model": "Qwen/Qwen3-4B",
        "messages": [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": "Write the clinical note in the reference style requested above "
                "from this conversation:\n\n"
                + row["conversation"]["raw_text"],
            },
        ],
        "temperature": temperature,
        "max_tokens": 4096,
        "seed": 282,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if barrier:
        barrier.wait()
    op = log.operation_id(stage, [row["example_id"], endpoint])
    with request_context(
        {"log": log, "operation_id": op, "stage": stage, "example_id": row["example_id"]}
    ):
        response = request_chat(
            endpoint + "/v1/chat/completions", payload=payload, timeout=900, retries=0
        )
    text, finish, _ = _message_text(response)
    message = response["choices"][0]["message"]
    assert not message.get("reasoning_content") and not message.get("reasoning")
    assert len(text.strip()) > 50
    result = {
        "example_id": row["example_id"],
        "dataset": source["dataset"],
        "text": text,
        "finish_reason": finish,
        "usage": response["usage"],
        "latency_seconds": response["_telemetry"]["response_seconds"],
    }
    log.complete(op, result)
    return result


representative = [
    next(r for r in inputs if metadata[r["example_id"]]["source"]["dataset"] == dataset)
    for dataset in ["aci_bench", "primock57", "omi_health"]
]
parity = []
for row in representative:
    a = call(row, "http://127.0.0.1:8004", 0.0, "greedy_standard")
    b = call(row, base, 0.0, "greedy_eagle")
    parity.append({"example_id": row["example_id"], "exact_text_match": a["text"] == b["text"]})
write_json(out / "greedy_parity.json", parity)
print("Greedy comparisons", parity, flush=True)
# Exercise the longest available transcripts, while ensuring every dataset appears.
selected = {r["example_id"]: r for r in representative}
for row in sorted(inputs, key=lambda r: len(r["conversation"]["raw_text"]), reverse=True):
    if len(selected) == 64:
        break
    selected[row["example_id"]] = row
before = metrics("before_batch")
barrier = threading.Barrier(64)
started = time.monotonic()
with concurrent.futures.ThreadPoolExecutor(max_workers=64) as executor:
    futures = [executor.submit(call, r, base, 0.8, "batch64", barrier) for r in selected.values()]
    results = []
    for future in concurrent.futures.as_completed(futures):
        results.append(future.result())
        print("batch", len(results), "/64", flush=True)
after = metrics("after_batch")
delta = {k: after.get(k, 0) - v for k, v in before.items()}
assert delta.get("vllm:spec_decode_num_draft_tokens_total", 0) > 0
assert delta.get("vllm:spec_decode_num_accepted_tokens_total", 0) > 0
report = {
    "passed": len(results) == 64 and all(r["finish_reason"] == "stop" for r in results),
    "at_utc": utc_now(),
    "requests_in_batch": 64,
    "temperature": 0.8,
    "max_tokens": 4096,
    "context": 32768,
    "speculative_tokens": 2,
    "batch_wall_seconds": time.monotonic() - started,
    "greedy_parity": parity,
    "spec_metrics_delta": delta,
    "server_models": listing,
}
write_json(out / "report.json", report)
log.close()
print(json.dumps(report, indent=2), flush=True)
