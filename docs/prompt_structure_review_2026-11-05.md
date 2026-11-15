# Prompt structure review — November 5, 2026

The `example-style-v6` templates in `src/soap_data/generation.py` were checked against **25 original reference notes**: five OMI Health notes, five PriMock57 notes, and five notes for each of ACI-Bench's three subtypes. Every reviewed note was read in full from the original JSON or Parquet source and checked for equality with the canonical reference after the pipeline's text normalization.

The selection was reproducible: first stable encounter ID from each source split for each ACI subtype; first consultation from each of PriMock's five days; sorted positions 0, 9, 19, 29, and 39 from the 40 selected OMI validation records. OMI examples came from development data. ACI and PriMock references belong to the proposal's evaluation cohort, so this is a documented structural inspection of evaluation references; they should not be described as completely uninspected holdouts. No original patient narrative or reference note is inserted into a generation prompt. All demonstration patient facts remain fictional.

## Findings and corrections

| Format | Observed structure in five reviewed references | Correction |
|---|---|---|
| OMI Health | All five have four inline narrative paragraphs beginning `S:`, `O:`, `A:`, `P:`. | Example uses inline content; paragraph prose replaces label-only lines. |
| PriMock57 | Two begin with unlabelled history, two with `History:`, one with `PC:`. History and background labels vary (`PMH`, `Pmhx`, `DH`, `Medication`, `Ex`, `Examination`, `Imp`, `DDx`, `Plan`, `Pln`, `Treatment`), and content commonly follows the label on the same line. | Example begins with short unlabelled history, uses inline background/impression labels and a multiline plan. Instructions allow variants and omit unsupported sections. Removed a fixed heading layout. |
| ACI subtype | All five use uppercase main headings. Three have separate `ASSESSMENT` and `PLAN`; two have `ASSESSMENT AND PLAN`. Review-of-systems and examination details occur within main sections. | Example uses uppercase headings, blank lines, narrative HPI, system examination details, results, assessment, plan, and instructions. Allows combined problem-oriented assessment/plan. Removed six-heading cap and system headings as the main layout. |
| VirtAssist subtype | All five use `CHIEF COMPLAINT`, `HISTORY OF PRESENT ILLNESS`, `REVIEW OF SYSTEMS`, and `PHYSICAL EXAMINATION`. Four use `ASSESSMENT AND PLAN`; one separates them. Reasoning/treatment/testing labels appear beneath individual problems. | Example puts these labels within the problem's combined assessment/plan. Uses `VITALS REVIEWED` when supported. Patient agreement and follow-up require conversation support. |
| VirtScribe subtype | All five use uppercase `CHIEF COMPLAINT`, `HISTORY OF PRESENT ILLNESS`, `ASSESSMENT`, `PLAN`, and `INSTRUCTIONS`. Additional history, medications, allergies, examination, and results vary with encounter content. | Replaced the simplified History/Examination/Impression/Plan example with the observed hierarchy and diagnosis-oriented plan. |
| ACI fallback | Metadata normally identifies one of the three source subtypes. | Uses their shared uppercase hierarchy and permits separate or combined assessment/plan; it is not presented as a separately sampled subtype. |

These five-note samples establish observed patterns, not a guarantee that every reference uses an identical layout. Clinical content and supported sections remain encounter-specific. The OMI missing-section policy is a fallback instruction, not an observed common feature of these five notes.

## Reviewed records

### aci_bench:aci

| Stable example ID | Original source | Observed main headings / layout |
|---|---|---|
| `aci_bench:D2N033` | `aci_bench/aci/train.parquet` | CHIEF COMPLAINT → MEDICAL HISTORY → REVIEW OF SYSTEMS → PHYSICAL EXAM → ASSESSMENT AND PLAN |
| `aci_bench:D2N077` | `aci_bench/aci/valid.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → REVIEW OF SYSTEMS → VITALS → RESULTS → ASSESSMENT → PLAN → INSTRUCTIONS |
| `aci_bench:D2N106` | `aci_bench/aci/test1.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → VITALS → PHYSICAL EXAM → RESULTS → ASSESSMENT → PLAN → INSTRUCTIONS |
| `aci_bench:D2N146` | `aci_bench/aci/test2.parquet` | CHIEF COMPLAINT → MEDICAL HISTORY → SOCIAL HISTORY → FAMILY HISTORY → REVIEW OF SYSTEMS → VITALS → PHYSICAL EXAM → RESULTS → ASSESSMENT AND PLAN → INSTRUCTIONS |
| `aci_bench:D2N186` | `aci_bench/aci/test3.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → SURGICAL HISTORY → MEDICATIONS → REVIEW OF SYSTEMS → PHYSICAL EXAM → RESULTS → ASSESSMENT → PLAN |

### aci_bench:virtassist

| Stable example ID | Original source | Observed main headings / layout |
|---|---|---|
| `aci_bench:D2N001` | `aci_bench/virtassist/train.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → REVIEW OF SYSTEMS → PHYSICAL EXAMINATION → VITALS REVIEWED → RESULTS → ASSESSMENT AND PLAN |
| `aci_bench:D2N068` | `aci_bench/virtassist/valid.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → REVIEW OF SYSTEMS → PHYSICAL EXAMINATION → RESULTS → ASSESSMENT AND PLAN |
| `aci_bench:D2N088` | `aci_bench/virtassist/test1.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → REVIEW OF SYSTEMS → PHYSICAL EXAMINATION → RESULTS → ASSESSMENT AND PLAN |
| `aci_bench:D2N128` | `aci_bench/virtassist/test2.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → REVIEW OF SYSTEMS → PHYSICAL EXAMINATION → ASSESSMENT AND PLAN |
| `aci_bench:D2N168` | `aci_bench/virtassist/test3.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → REVIEW OF SYSTEMS → PHYSICAL EXAMINATION → VITALS REVIEWED → RESULTS → ASSESSMENT → PLAN |

### aci_bench:virtscribe

| Stable example ID | Original source | Observed main headings / layout |
|---|---|---|
| `aci_bench:D2N021` | `aci_bench/virtscribe/train.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → PAST HISTORY → CURRENT MEDICATIONS → ALLERGIES → RESULTS → ASSESSMENT → PLAN → INSTRUCTIONS |
| `aci_bench:D2N073` | `aci_bench/virtscribe/valid.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → PAST HISTORY → SOCIAL HISTORY → CURRENT MEDICATIONS → PHYSICAL EXAM → ASSESSMENT → PLAN → INSTRUCTIONS |
| `aci_bench:D2N098` | `aci_bench/virtscribe/test1.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → SOCIAL HISTORY → PHYSICAL EXAM → ASSESSMENT → PLAN → INSTRUCTIONS |
| `aci_bench:D2N138` | `aci_bench/virtscribe/test2.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → PAST HISTORY → SOCIAL HISTORY → CURRENT MEDICATIONS → ALLERGIES → RESULTS → ASSESSMENT → PLAN → INSTRUCTIONS |
| `aci_bench:D2N178` | `aci_bench/virtscribe/test3.parquet` | CHIEF COMPLAINT → HISTORY OF PRESENT ILLNESS → PAST HISTORY → SOCIAL HISTORY → CURRENT MEDICATIONS → VITALS → PHYSICAL EXAM → RESULTS → ASSESSMENT → PLAN → INSTRUCTIONS |

### primock57

| Stable example ID | Original source | Observed main headings / layout |
|---|---|---|
| `primock57:day1_consultation01` | `primock57/.../notes/day1_consultation01.json` | Unlabelled history; PMH; DH; SH; Imp; Plan |
| `primock57:day2_consultation01` | `primock57/.../notes/day2_consultation01.json` | History; Ex; Imp; Pln; free-text advice/agreement |
| `primock57:day3_consultation01` | `primock57/.../notes/day3_consultation01.json` | History; Examination; Past medical history; Medication; Treatment |
| `primock57:day4_consultation01` | `primock57/.../notes/day4_consultation01.json` | PC; unlabelled history; HPC; PMHx; DHx; SHx; DDx; Plan |
| `primock57:day5_consultation01` | `primock57/.../notes/day5_consultation01.json` | Unlabelled history; PMH; DH; FH; SH; Imp; Plan |

### omi_health

| Stable example ID | Original source | Observed main headings / layout |
|---|---|---|
| `omi_health:validation-0006-de5765960c11` | `omi_health/validation.json` | Inline S → O → A → P paragraphs |
| `omi_health:validation-0158-35a99746b098` | `omi_health/validation.json` | Inline S → O → A → P paragraphs |
| `omi_health:validation-0263-e3b688ae2742` | `omi_health/validation.json` | Inline S → O → A → P paragraphs |
| `omi_health:validation-0432-d2a8eb4bef19` | `omi_health/validation.json` | Inline S → O → A → P paragraphs |
| `omi_health:validation-0498-8399a613271e` | `omi_health/validation.json` | Inline S → O → A → P paragraphs |

## Reproducibility and validation

The ignored local artifact `data/evaluations/validation_2026-11-05/prompt_structure_source_review.json` retains the complete reviewed source notes, source paths, IDs, and selection policy. The raw datasets and cohort selections were not changed. Dataset identities remain internal prompt-selection metadata; the text sent as the generation system prompt contains no dataset or subtype names.

The prompt version was advanced from `example-style-v5` to `example-style-v6`. Prompt hashes in manifests and RQ1 calibration contracts change automatically. The later RQ1 protocol v4 amendment fixes N=2/4/8 independently of cost; any optional development configuration snapshot must be regenerated after prompt changes.

All **46 existing tests passed**, including original-data equality/rebuild checks and shared RQ1 generation integration. Ruff formatting, lint, and whitespace checks passed.

The actual `generate` pipeline also completed **24/24 requests**: all six prompt selections on Gemma E4B, Gemma E2B, Qwen3-4B, and Qwen3-8B, using an unrelated fictional ear-pain conversation. Every completion ended with `stop`. OMI outputs used inline S/O/A/P; ACI outputs used uppercase main sections; PriMock outputs used narrative/shorthand layouts. A targeted check found none of the example-only ankle, sore-throat, asthma, or other selected demonstration facts in outputs. This lexical check is not a full factuality evaluation.

Manual inspection also found residual model errors: some ACI outputs included unsupported empty results or counseling labels, Qwen outputs sometimes added unstated negative history or advice, and Qwen3-8B's PriMock output added unstated examination findings. One fallback Gemma note used `EXAMINATION` instead of the demonstrated `PHYSICAL EXAM`. The examples and instructions therefore reflect observed source structure, but model compliance and factuality are not guaranteed. The evaluation pipeline must continue assessing the generated notes; the formatting smoke is not a clinical-quality result.

Complete smoke inputs, metadata, generated notes, prompt hashes, and run manifests are stored locally under ignored `data/evaluations/validation_2026-11-05/reference_structure_v6_smoke/`.
