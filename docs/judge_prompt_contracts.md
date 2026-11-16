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

All three study judges use the same shared rubric and evidence payload. The model ID
and authentication are transport settings and are not evidence shown in the prompt.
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

All 80 offline tests and Ruff pass. New regression checks cover all five roles'
embedded definitions, feedback/revision payload completeness, and stateless message
construction. Existing checks cover blinding, evidence reuse and parsing fairness.

Five fresh synthetic GPT-6 Luna calls validated feedback, reranking, fact extraction,
claim extraction and final judging independently. The feedback identified wrong dose
and negation; reranking chose the supported candidate; final judging labelled the two
wrong claims contradicted and the supported follow-up supported. No dataset references
or earlier chat messages were supplied. Artifacts:
`data/evaluations/standalone_prompt_check_20261116T030728Z/`.
UTC directory date is November 16; validation ran November 15 in Pacific time.

Fact-extractor, claim-extractor and rubric versions are now v2. Prompt hashes change
with these instructions, so old evidence/readiness artifacts must not silently qualify
for the updated prompts. The five-call synthetic check validates standalone roles;
it does not replace a current multi-dataset readiness check before the full run.
First-draft generator prompts and previously saved study notes are unchanged.

The subsequent [multi-dataset pilot](pilot_2026-11-15.md) revalidated the current
prompts and refreshed workflow readiness after every stage passed.
