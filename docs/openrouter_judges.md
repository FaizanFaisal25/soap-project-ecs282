# OpenRouter judges and cost comparison

Two named profiles are in `configs/judge_profiles.json`:

| Profile | Exact model ID | Provider routes | Input / million | Output / million |
|---|---|---|---:|---:|
| llama | meta-llama/llama-3.3-70b-instruct | AkashML / Parasail / CoreWeave | $0.20 / $0.22 / $0.71 | $0.52 / $0.50 / $0.71 |
| deepseek | deepseek/deepseek-v4.1-flash-1017 | deepinfra/fp8 | $0.098 | $0.294 |

Rates were fetched from OpenRouter's official per-provider endpoints API on November
15, 2026 (Pacific time). By user instruction, the dated Flash 1017 model replaces
DeepSeek V4 Pro in the active judge profile. This is a recorded proposal amendment;
the proposal PDF is retained as the original document. The moving latest alias is
not used. The exact `deepinfra/fp8` route excludes priority/flex endpoint substitutions.
Current rates include a 51% provider discount; undiscounted rates are $0.20/M input
and $0.60/M output. Profile metadata records both rates and the discount.
DeepSeek remains pinned without fallback. After DeepInfra rate limits, the owner
authorized Llama fallback through AkashML FP8, Parasail FP8, and CoreWeave FP16, in
that order. All three passed live synthetic strict-schema controls. Routing stays
inside this allowlist, caps prices at $0.75/M input and output, and requires support
for every request parameter. Provider and quantization changes are recorded in the
study's routing amendment; the earlier DeepInfra judgments retain their provenance.
The model-wide headline price may differ from the selected provider's price.

## Request behavior

OpenRouter requests use `https://openrouter.ai/api/v1`, Bearer authentication with
`OPENROUTER_API_KEY`, `max_tokens`, and the same complete prompts/shared evidence as
the GPT path. DeepSeek receives `reasoning: {enabled: false}`. Llama 3.3 is a
non-reasoning model, so unsupported reasoning options are omitted. `exclude: true`
is not used as a substitute for disabling reasoning. Returned reasoning text/details
or positive reported reasoning-token usage cause an explicit execution failure.

The CLI loads only recognized API-key names from the project root `.env` without
shell evaluation or overwriting existing environment values. Profile/model/endpoint
conflicts are rejected. Provider settings are implemented in `src/soap_data/providers.py`
and shared by auxiliary and judge transports. The API response ID, actual provider,
returned model, raw usage (including OpenRouter's reported cost), logical request
latency, and routing options are retained in final judge response metadata. The
judge cost field uses reported `usage.cost` when available and records its basis.
Multi-provider responses must supply reported cost. Llama's configured rates are
conservative price ceilings; actual route rates are in `provider_routes`. Raw
reported cost remains in `judge_response_metadata.usage_raw.cost`.

After the existing shared-evidence and external-processing prerequisites are met:

```bash
PYTHONPATH=src /home/faizanf/miniconda3/envs/monofacts/bin/python -m soap_data.cli judge \
  --project-root . --profile llama \
  --generated data/runs/rq1_v5_c64/qwen_8b/notes.jsonl \
  --evidence data/evaluations/shared.evidence.json \
  --allow-external --concurrency 64 --output data/evaluations/llama_judgments.jsonl
```

Select `--profile deepseek` for the other judge. These commands do not prepare or
approve the dataset for external processing automatically. Both judge configurations
reuse the same rubric, claim/fact IDs, and evidence; model identities are not included
in the judge's evidence payload. The later authorized full run and provider recovery
are documented in [standard judging](standard_judge_run.md).

## Live verification

The initial Pro/Llama checks remain recorded under
`data/evaluations/openrouter_smoke_20261116T040133Z/` as historical validation.
After the switch, three fresh Flash synthetic controls tested strict-schema feedback,
reranking and judging; a fourth call verified the actual `_chat` judge path and
metadata. All four passed through DeepInfra with zero reasoning tokens. The active
request uses `provider.only: ["deepinfra/fp8"]`, `allow_fallbacks: false`,
`require_parameters: true`, and `reasoning.enabled: false`. New artifacts are under
`data/evaluations/openrouter_flash_smoke_20261116T044229Z/`.
The UTC directory date is November 16; checks ran November 15 Pacific time.
These initial checks preceded the full study and judge runs. Subsequent multi-provider
controls are in `data/evaluations/llama_provider_controls/`.

## Standard-decoding feedback/reranking cost comparison

The table below preserves the initial DeepInfra-only Llama estimate. Its rates are
historical; current multi-provider judge costs come from each API response.

This comparison hypothetically substitutes each model for the auxiliary role. The
proposal still specifies GPT-6 Luna for that role; adding independent judges does
not automatically change the experiment's feedback/selection model.

The workload is 728 feedback calls and 2,184 reranking calls, covering both main
local generators and all 364 conversations. The current prompt/index/schema and
saved candidate pools give approximately 3,770,669 feedback input tokens and
9,590,084 reranking input tokens, using o200k_base as a proxy for every model's actual
tokenizer. Feedback estimates include serialized JSON schema overhead. Output
assumptions are 512 tokens per feedback call and 20 per selection.

| Model / route | Feedback | Reranking | Total standard auxiliary cost |
|---|---:|---:|---:|
| GPT-6 Luna / OpenAI | $0.56 | $0.98 | $1.54 |
| Llama 3.3 70B / DeepInfra through OpenRouter | $0.50 | $0.97 | $1.47 |
| DeepSeek V4.1 Flash 1017 / DeepInfra through OpenRouter | $0.48 | $0.95 | $1.43 |

These are token-budget estimates, not billed quotes. Real tokenizers and response
lengths differ. No retries, GPU cost, credit-purchase fees, cache savings, or Batch
discounts are included. With estimated input sizes fixed but outputs reaching the
configured 2048/256 caps, respective estimates are $2.36, $1.99, and $1.91; this is
an output-cap scenario, not an absolute spending ceiling.

For their actual full-study judge role, the proposal's 850 notes plus 85 repeats
means 935 calls per judge. At 6,000 input and 2,000 output tokens per call, the
corresponding estimates are GPT $1.50, Llama $1.16 and Flash $1.10, excluding
shared extraction. This is separate from the standard auxiliary comparison above.
If the current Flash discount ends, its standard auxiliary estimate becomes $2.92
and its judge estimate becomes $2.24 under the same assumptions.

Recalculate the comparison offline:

```bash
PYTHONPATH=src /home/faizanf/miniconda3/envs/monofacts/bin/python \
  scripts/estimate_auxiliary_api_costs.py
```

The estimator uses the profile rates, so refresh them from the endpoint catalog
before relying on estimates at a later date. Full data and assumptions are saved in
`data/evaluations/auxiliary_cost_comparison_20261115.json`.

## Official OpenRouter references

- https://openrouter.ai/docs/guides/best-practices/reasoning-tokens
- https://openrouter.ai/docs/guides/routing/provider-selection
- https://openrouter.ai/docs/guides/features/structured-outputs
- https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1017/endpoints
- https://openrouter.ai/api/v1/models/meta-llama/llama-3.3-70b-instruct/endpoints
