"""Export audited standard-decoding tables, figures, and a readable report."""

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from soap_data.io import read_json, read_jsonl, sha256_file, write_json

root = Path(__file__).resolve().parents[1]
source = root / "data/evaluations/standard_judges_v1"
out = root / "reports/standard_decoding"
out.mkdir(parents=True, exist_ok=True)
r = read_json(source / "standard_evaluation.json")
assert r["selection"]["generated_note_count"] == 4368 and r["selection"]["is_full_cohort"]
assert r["proposal_reference_metric_bundle_complete"]
assert len(r["condition_coverage"]) == 12 and all(
    x["complete_conversation_coverage"] for x in r["condition_coverage"]
)
assert r["unverified_judge_score_count"] == 0
rows = read_jsonl(Path(r["per_example_path"]))
assert len(rows) == 4368


def export(name, values):
    if not values:
        return
    with (out / (name + ".csv")).open("w") as f:
        fields = sorted({k for row in values for k in row})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in values:
            w.writerow(
                {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}
            )


for key in [
    "aggregates_by_dataset",
    "aggregates_by_reporting_group",
    "macro_averages_equal_weight_by_dataset",
    "cost_quality_points_by_judge",
    "paired_bootstrap_reference_metrics",
    "paired_bootstrap_judge_metrics",
    "rq1_incremental_gain_signals_by_generated_note_count",
    "rq1_closest_best_of_n_to_refinement_by_actual_cost",
]:
    export(key, r[key])
points = [
    p
    for p in r["cost_quality_points_by_judge"]
    if p["aggregation"] == "macro_equal_weight_datasets"
]
judges = sorted({p["judge_model"] for p in points})
for axis, label in [
    ("generation_note_count", "Notes generated (N)"),
    ("mean_cost_usd", "Mean cost per note (USD)"),
]:
    fig, axes = plt.subplots(2, len(judges), figsize=(15, 8), squeeze=False, sharey="row")
    for col, judge in enumerate(judges):
        for model_index, model in enumerate(sorted({p["model"] for p in points})):
            base = [
                p
                for p in points
                if p["judge_model"] == judge
                and p["model"] == model
                and p["method"] in ["direct", "best_of_n"]
                and p.get(axis) is not None
            ]
            base.sort(key=lambda p: p[axis])
            for row, metric in enumerate(["unsupported_claim_rate", "completeness"]):
                axes[row, col].plot(
                    [p[axis] for p in base],
                    [p[metric] for p in base],
                    marker="o",
                    color=f"C{model_index}",
                    label=model.split("/")[-1],
                )
                for p in points:
                    if (
                        p["judge_model"] == judge
                        and p["model"] == model
                        and p["method"] == "refinement"
                        and p.get(axis) is not None
                    ):
                        axes[row, col].scatter(
                            p[axis],
                            p[metric],
                            marker="X",
                            s=80,
                            color=f"C{model_index}",
                            label=model.split("/")[-1] + " refinement",
                        )
                axes[row, col].set(
                    xlabel=label, ylabel=metric.replace("_", " "), title=judge.split("/")[-1]
                )
                axes[row, col].grid(alpha=0.2)
        axes[0, col].legend(fontsize=7)
    fig.suptitle("Equal-weight dataset means; refinement shown separately")
    fig.tight_layout()
    fig.savefig(out / (axis + ".png"), dpi=180)
    fig.savefig(out / (axis + ".svg"))
    plt.close(fig)
resources = []
for key in sorted({(x["model"], x["condition"]) for x in rows}):
    selected = [x for x in rows if (x["model"], x["condition"]) == key]
    times = sorted(x["latency_seconds"] for x in selected if x.get("latency_seconds") is not None)
    resources.append(
        {
            "model": key[0],
            "condition": key[1],
            "n": len(selected),
            "latency_median_seconds": statistics.median(times) if times else None,
            "latency_p95_seconds": times[int(0.95 * (len(times) - 1))] if times else None,
            "mean_gpu_seconds": statistics.mean(x["gpu_seconds"] for x in selected)
            if all(x.get("gpu_seconds") is not None for x in selected)
            else None,
        }
    )
export("resources", resources)
fig, ax = plt.subplots(figsize=(12, 6))
ax.barh(
    [p["model"].split("/")[-1] + " " + p["condition"] for p in resources],
    [p["latency_median_seconds"] or 0 for p in resources],
)
ax.set_xlabel("Median reconstructed request latency (seconds)")
fig.tight_layout()
fig.savefig(out / "latency.png", dpi=180)
plt.close(fig)
lines = [
    "# Standard-decoding results",
    "",
    (
        "All 4,368 notes across 364 conversations and 12 conditions were evalua"
        "ted. Each of the three judges scored the same 600 notes on the frozen "
        "50-conversation subset, plus 60 repeats (1,980 valid judgments total)."
    ),
    "",
    "## Reference metrics (equal-weight dataset means)",
    "",
    "| Model | Condition | ROUGE-L | BERTScore F1 | Entity F1 |",
    "|---|---|---:|---:|---:|",
]
for p in r["macro_averages_equal_weight_by_dataset"]:
    lines.append(
        f"| {p['model']} | {p['condition']} | {p['rougeL']:.4f} "
        f"| {p['bertscore_f1']:.4f} | {p['entity_f1']:.4f} |"
    )
lines += [
    "",
    "## Judge metrics (equal-weight dataset means)",
    "",
    "| Judge | Model | Condition | Unsupported rate | Completeness |",
    "|---|---|---|---:|---:|",
]
for p in points:
    lines.append(
        f"| {p['judge_model']} | {p['model']} | {p['condition']} "
        f"| {p['unsupported_claim_rate']:.4f} | {p['completeness']:.4f} |"
    )
lines += [
    "",
    "## Incremental scaling findings",
    "",
    "| Judge | Model | Budget change | Signal |",
    "|---|---|---|---|",
]
for signal in r["rq1_incremental_gain_signals_by_generated_note_count"]:
    lines.append(
        f"| {signal['judge_model']} | {signal['model']} | "
        f"{signal['previous_budget']} to {signal['current_budget']} | {signal['signal']} |"
    )
agreement = read_json(source / "three_judge_scores.json")["agreement"]
write_json(out / "judge_agreement.json", agreement)
lines += [
    "",
    "Interpretation: the primary DeepSeek judge gives refinement lower mean "
    "unsupported-claim rates and higher mean completeness than direct or best-of-N "
    "for both full-method generators. Best-of-N gains depend on metric and budget; "
    "the paired intervals do not establish one universal plateau. Llama gives "
    "near-ceiling completeness scores and differs materially from the other judges. "
    "These are evaluator outputs, not validated clinical accuracy.",
]
lines += [
    "",
    "## Analysis and artifacts",
    "",
    (
        "- [Scaling by generated-note count](generation_note_count.png) and [me"
        "asured cost](mean_cost_usd.png)."
    ),
    "- [Median latency](latency.png), with median/p95 values in resources.csv.",
    (
        "- Paired bootstrap CSVs contain 2,000-resample, nominal 95% intervals,"
        " by dataset and equal-weight macro-average."
    ),
    (
        "- Incremental gain signals compare direct and best-of-N at N=1,2,4,8; "
        "refinement is a separate two-note condition. No detected gain is not p"
        "roof of equivalence or a universal plateau."
    ),
    (
        "- Cost sensitivity at $0.50/$1/$2 per GPU-hour is in cost_quality_poin"
        "ts_by_judge.csv. Judge/extractor spending is separate from generation-"
        "method cost."
    ),
    (
        "- Three-judge agreement, correlations, rankings, and repeat consistenc"
        "y: data/evaluations/standard_judges_v1/three_judge_scores.json."
    ),
    "",
    "## Metric and measurement limits",
    "",
    (
        "BERTScore uses pinned RoBERTa-large, layer 17, with its standard 512-t"
        "oken limit; long notes can be truncated for this metric. Biomedical ov"
        "erlap uses en_ner_bc5cdr_md 0.5.4 (chemicals and diseases), not a comp"
        "lete symptom or medication-correctness evaluator. Doses and negation l"
        "exical checks are supplementary. GPU seconds allocated to individual r"
        "equests are estimates from sampled device activity. Llama provider cha"
        "nges and interrupted requests with unknown billing remain in the audit"
        " journals. Judge agreement does not establish clinical validity."
    ),
    "",
    "This report covers standard decoding only. Speculative decoding remains outside its scope.",
]
(out / "README.md").write_text("\n".join(lines) + "\n")
write_json(
    out / "manifest.json",
    {
        "evaluation_sha256": sha256_file(source / "standard_evaluation.json"),
        "judge_scores_sha256": sha256_file(source / "three_judge_scores.json"),
        "metric_pin": read_json(root / "data/evaluations/metric_model_pin.json"),
        "files": {
            p.name: sha256_file(p)
            for p in out.iterdir()
            if p.is_file() and p.name != "manifest.json"
        },
    },
)
print(out / "README.md")
