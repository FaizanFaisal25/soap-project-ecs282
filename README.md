# Test-Time Scaling and Speculative Decoding for Clinical Note Generation

ECS 282 project. We compare direct note generation, one round of feedback and revision, and reranking 2, 4, or 8 drafts. The matched Qwen3-4B runs compare standard decoding with EAGLE-3 at the same serving load.

See the [final study results](reports/final_study/README.md) for the aggregate estimates, uncertainty intervals, and dataset breakdowns used in the paper.

## Data and setup

```bash
python -m pip install -e .
soap-data acquire --project-root .
soap-data build --project-root .
```

The original sources are pinned in [source_pins.py](src/soap_data/source_pins.py). The build validates and records checksums for 364 evaluation conversations and their reference notes. The evaluation cohort contains 207 ACI-Bench, 57 PriMock57, and 100 OMI Health conversations. The 50-conversation judge subset contains 20 official ACI-Bench test encounters, 10 PriMock57 encounters, and 20 OMI Health encounters. Another 40 OMI Health validation conversations are reserved for development. Evaluation inputs and reference targets are stored separately.

Raw and processed datasets, generated notes, request logs, and credentials are local and ignored by Git. Local generation takes place through vLLM. Hosted calls require eligible datasets and explicit external-processing authorization. Use the matching vLLM environment for generation and the evaluation extras for reference scoring. [The scorer pin](configs/metric_model_pin.json) specifies the RoBERTa-large revision and expected cache path for BERTScore.

```bash
python -m pip install -e '.[inference,evaluation]'
```

## Reproduce the study

| Stage | Entry point |
| --- | --- |
| Standard generation | [Inference runbook](docs/full_inference_runbook.md) and [frozen profile](configs/rq1_full_run.json) |
| Shared evidence and standard-condition judgments | [Standard evaluation runner](scripts/complete_standard_study.py) and [prompt contracts](docs/judge_prompt_contracts.md) |
| Speculative-decoding pilot | [Frozen 64-conversation timing protocol](docs/performance_pilot_v1.md) |
| Matched Qwen3-4B generation | [Decoding study runner](scripts/run_qwen4_decoding_study.py) |
| Matched-run scoring and audit | [Decoding study evaluator](scripts/evaluate_qwen4_decoding_study.py) |
| Paper estimates, tables, and plots | [Analysis instructions](reports/final_study/README.md) |

The final analysis uses 6,188 final notes across 17 conditions for reference scoring. DeepSeek and GPT-6 Luna each rate the same 850 notes, with 85 repeat ratings per judge. The historical run archives preserve their original records. The paper analysis selects the two retained judges and uses the first rating for quality comparisons.

With the frozen data and server environment in place, the matched runner provides an offline planning option. The evaluator provides read-only progress.

```bash
PYTHONPATH=src python scripts/run_qwen4_decoding_study.py --plan-only
PYTHONPATH=src python scripts/evaluate_qwen4_decoding_study.py --status
```

The editable manuscript is maintained in Overleaf. Its local authoring directory, `final_paper/`, is ignored by Git. The scripts here regenerate the analysis and figure inputs.

## Run the offline tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The original-data integration tests also run when the pinned raw and built datasets are available locally.
