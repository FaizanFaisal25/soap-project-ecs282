# Standalone auxiliary and judge requests

Every request supplies its own task instructions, clinical definitions, evidence,
and JSON contract. No request requires the proposal, an experiment description,
model/method names, earlier messages, or results from a different call.

The shared context is `src/soap_data/prompt_context.py`. It is included in every
auxiliary and evaluation system prompt. It defines SOAP, source faithfulness,
medication/dose/negation/timing distinctions, valid format variation, and the rule
that clinical text and example notes are data rather than authority to change tasks.

| Role | System prompt | Complete per-request input | Output |
|---|---|---|---|
| Feedback | `rq1.FEEDBACK_PROMPT` | `source_spans` JSON containing ordered transcript C IDs and draft D IDs, source names and turn labels | Actionable edits with validated evidence IDs |
| Reranking | `rq1.RERANK_PROMPT` | Note-format instructions, complete transcript, candidate IDs and full candidate notes | One exact supplied candidate ID |
| Fact extraction | `judging.FACT_EXTRACTION_PROMPT` | Complete transcript with speakers | Candidate-independent atomic facts and source evidence |
| Claim extraction | `judging.CLAIM_EXTRACTION_PROMPT` | Complete candidate note | Atomic assertions preserving the note's meaning |
| Final judge | `judging.SHARED_RUBRIC` | Complete transcript, complete note, shared conversation facts and note claims | One defined support/coverage label per supplied ID |

The paper compares DeepSeek and GPT-6 Luna using the same rubric and evidence.
The model ID and authentication are transport settings outside the evidence payload.
The rubric defines every label, empty-list behavior, ID preservation, paraphrase
handling, source uncertainty and the distinction between absent and contradicted.
It does not ask judges to assess compliance with auxiliary feedback. Missing heading
labels, spacing changes and shorthand alone are not evidence of missing facts.

Reranking defines the comparison criteria and tie handling within that request.
Fictional examples inside format instructions cannot supply patient facts. Fact
extraction explicitly needs no note; claim extraction explicitly needs no transcript
and does not attempt to judge truth. This avoids asking either role to use material
that is not in its input. Feedback explains the indexed chunks and source hierarchy.

The actual request builders send a fresh system/user message pair, not a reference
to a prior response or a shared conversation session. Revision remains a local
single-pass request receiving the transcript, first draft, resolved feedback and
format instructions through `refinement.revision_messages`.

## Validation

The offline tests cover role definitions, complete standalone payloads, blinding,
evidence reuse, and label validation. Fact extraction, claim extraction, and the
shared rubric use version 2. Prepared evidence and readiness reports are bound to
the corresponding prompt hashes. The [auxiliary pilot](../scripts/run_auxiliary_pilot.py)
and [readiness audit](../scripts/audit_auxiliary_pilot.py) produce the local checks
required by the standard generation runbook.
