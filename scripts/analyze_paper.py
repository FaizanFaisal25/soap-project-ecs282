"""Produce the manuscript's aggregate statistics, LaTeX tables, and vector figures."""

from __future__ import annotations

import csv
import hashlib
import itertools as it
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import rankdata

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "final_paper"
REPORT = ROOT / "reports/final_study"
RUN = ROOT / "data/runs/qwen4_decoding_study_v1"
DATA = RUN / "evaluation"
DATA_C16 = ROOT / "data/runs/qwen4_decoding_study_c16_v1/evaluation"
GEMINI_DATA = DATA / "gemini_flash_v1"
LOADS = (16, 64)
METHODS = ("direct", "refinement", "best_of_n_n2", "best_of_n_n4", "best_of_n_n8")
LABELS = ("Direct", "Refine", "Best-of-2", "Best-of-4", "Best-of-8")
MODELS = {
    "google/gemma-4-E2B-it": "Gemma E2B",
    "google/gemma-4-E4B-it": "Gemma E4B",
    "Qwen/Qwen3-4B": "Qwen3-4B",
    "Qwen/Qwen3-8B": "Qwen3-8B",
}
FAMILIES = ("Gemma E4B", "Qwen3-4B")
DATASETS = ("aci_bench", "primock57", "omi_health")
JUDGES = {
    "deepseek/deepseek-v4.1-flash-1017": "DeepSeek",
    "gpt-6-luna": "Luna",
    "google/gemini-3.8-flash": "Gemini",
}
JUDGMENT_FILES = {
    "DeepSeek": "deepseek.study_judgments.jsonl",
    "Luna": "gpt.study_judgments.jsonl",
    "Gemini": "gemini_flash_v1/gemini_flash.study_judgments.jsonl",
}
ENDPOINTS = ("unsupported_claim_rate", "completeness")
REFERENCES = ("rouge1", "rouge2", "rougeL", "bertscore_f1", "entity_f1")
SOURCES = ("full", "aci_bench", "primock57", "omi_health", "aci_bench_official_test")
BOOT, RANK_BOOT, SEED = 10000, 3000, 98172
BLUE, ORANGE, GREY = "#006590", "#a24912", "#585858"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "font.size": 10.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 10.8,
        "axes.titlesize": 11.3,
        "legend.fontsize": 9.5,
        "savefig.facecolor": "white",
    }
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def condition(model, method, mode="standard"):
    return (model, method, mode)


def key(row, model_field="model"):
    method = row["condition"]
    mode = "eagle3" if method.startswith("eagle3_") else "standard"
    return condition(MODELS[row[model_field]], method.removeprefix("eagle3_"), mode)


def number(value):
    return float("nan") if value is None else float(value)


class Cohort:
    """A fixed ordered set of conversations with shared within-dataset draws."""

    def __init__(self, dataset_by_id):
        self.ids = [i for ds in DATASETS for i in sorted(dataset_by_id) if dataset_by_id[i] == ds]
        self.groups = [
            np.array([k for k, i in enumerate(self.ids) if dataset_by_id[i] == ds], dtype=int)
            for ds in DATASETS
        ]
        self.groups = [g for g in self.groups if len(g)]
        rng = np.random.default_rng(SEED)
        self.draws = [rng.choice(g, size=(BOOT, len(g))) for g in self.groups]

    def actual(self, values):
        return np.mean([np.nanmean(values[g], axis=0) for g in self.groups], axis=0)

    def sampled(self, values):
        return np.mean([np.nanmean(values[g], axis=1) for g in self.draws], axis=0)


def interval(point, replicates):
    lo, hi = np.nanquantile(replicates, [0.025, 0.975])
    return [float(point), float(lo), float(hi)]


def simultaneous(cohort, differences):
    """Bootstrap intervals and two-sided single-step adjusted p-values."""
    data = np.column_stack(list(differences.values()))
    effects, draws = cohort.actual(data), cohort.sampled(data)
    se = draws.std(axis=0, ddof=1)
    standardized = np.divide(draws - effects, se, out=np.zeros_like(draws), where=se > 0)
    max_deviations = np.max(np.abs(standardized), axis=1)
    critical = np.quantile(max_deviations, 0.95)

    results = {}
    for k, (name, effect, error) in enumerate(zip(differences, effects, se, strict=True)):
        p_value = None
        if error > 0:
            statistic = abs(effect) / error
            exceedances = np.count_nonzero(max_deviations >= statistic)
            p_value = (exceedances + 1) / (len(max_deviations) + 1)
        results[name] = {
            "simultaneous": [
                float(effect),
                float(effect - critical * error),
                float(effect + critical * error),
            ],
            "pointwise": interval(effect, draws[:, k]),
            "pairs": int(np.isfinite(data[:, k]).sum()),
            "p_value_adjusted": p_value,
        }
    return results


def rho(x, y):
    xr = rankdata(x, method="average", axis=-1)
    yr = rankdata(y, method="average", axis=-1)
    xr -= xr.mean(axis=-1, keepdims=True)
    yr -= yr.mean(axis=-1, keepdims=True)
    denom = np.sqrt(np.square(xr).sum(axis=-1) * np.square(yr).sum(axis=-1))
    return np.divide(
        (xr * yr).sum(axis=-1), denom, out=np.full_like(denom, np.nan), where=denom > 0
    )


def audited_results(directory):
    audit = read(directory / "final_audit.json")
    if not audit["passed"]:
        raise ValueError(f"The final study audit did not pass: {directory}")
    for name, digest in audit["source_sha256"].items():
        if sha(directory / name) != digest:
            raise ValueError(f"Audit hash changed: {directory / name}")
    return audit


def load_references(directory):
    fields = set(REFERENCES) | {
        "latency_seconds",
        "gpu_seconds",
        "api_cost_usd",
        "entity_precision",
        "entity_recall",
        "dose_f1",
        "negation_marker_f1",
    }
    references = {}
    datasets, aci_test = {}, set()
    for row in jsonl(directory / "reference_scores.json.examples.jsonl"):
        i = row["example_id"]
        datasets[i] = row["dataset"]
        if "aci_bench_official_test" in row["reporting_groups"]:
            aci_test.add(i)
        k = (i, key(row))
        assert k not in references
        references[k] = {f: row[f] for f in fields}
    assert len(references) == 6188 and len(aci_test) == 120
    assert Counter(datasets.values()) == dict(zip(DATASETS, (207, 57, 100), strict=True))
    return references, datasets, aci_test


def load_judgments(directory):
    judgments = {}
    provenance = {}
    for row in jsonl(directory / "judge_scores.json.examples.jsonl"):
        if row["judge_model"] not in JUDGES or row["repeat"] != 1:
            continue
        k = (
            JUDGES[row["judge_model"]],
            row["example_id"],
            key(row, "model_under_test"),
        )
        assert k not in judgments
        hashes = (row["candidate_note_sha256"], row["input_sha256"], row["evidence_sha256"])
        assert provenance.setdefault(k[1:], hashes) == hashes
        judgments[k] = {f: number(row[f]) for f in ENDPOINTS}
    assert len(provenance) == 850
    return judgments


def load():
    audit = audited_results(DATA)
    references, datasets, aci_test = load_references(DATA)
    gemini = read(GEMINI_DATA / "summary.json")
    assert gemini["ratings"] == 850
    assert sha(DATA / JUDGMENT_FILES["Gemini"]) == gemini["judgments_sha256"]
    judgments = load_judgments(GEMINI_DATA)
    assert Counter(j for j, _, _ in judgments) == dict.fromkeys(JUDGES.values(), 850)
    return audit, references, datasets, aci_test, judgments


def values(prefix, rows, ids, config, field):
    return np.array([rows[(*prefix, i, config)][field] for i in ids])


def symbol(key_tuple):
    model, method, decode = key_tuple
    return f"{model}|{decode}|{method}"


def format_interval(row, digits=2, multiplier=1):
    point, lo, hi = [multiplier * value for value in row]
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def bold_best_estimates(rows, start_column, choose_by_column):
    """Bold best values at displayed precision, leaving interval bounds plain."""
    for column, choose in enumerate(choose_by_column, start=start_column):
        parts = [row[column].partition(" ") for row in rows]
        estimates = [float(estimate) for estimate, _, _ in parts]
        best = choose(estimates)
        for row, value, (estimate, separator, suffix) in zip(rows, estimates, parts, strict=True):
            if value == best:
                row[column] = rf"\textbf{{{estimate}}}{separator}{suffix}"


def table(name, align, header, rows, group_headers=()):
    def line(cells):
        return " & ".join(map(str, cells)) + r" \\"

    (PAPER / "tables" / f"{name}.tex").write_text(
        "\n".join(
            [
                r"\begin{tabular}{" + align + "}",
                r"\toprule",
                *group_headers,
                line(header),
                r"\midrule",
                *[line(row) for row in rows],
                r"\bottomrule",
                r"\end{tabular}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def compilation_summary(audit, references, datasets, aci_test, judgments):
    eval_cohort = Cohort(datasets)
    judge_ids = {i for _, i, _ in judgments}
    qc = Cohort({i: datasets[i] for i in judge_ids})
    assert tuple(map(len, qc.groups)) == (20, 10, 20)
    configs = sorted(
        {cfg for _, cfg in references},
        key=lambda c: (c[0], c[2] != "standard", METHODS.index(c[1])),
    )
    assert len(configs) == 17 and len(judgments) == len(JUDGES) * len(qc.ids) * len(configs)
    ref, judges, cost, times = {}, {}, {}, {}
    missing = 0
    for cfg in configs:
        keys = symbol(cfg)
        assert all((i, cfg) in references for i in datasets)
        ref[keys] = {}
        for metric in REFERENCES:
            v = values((), references, eval_cohort.ids, cfg, metric)
            assert np.isfinite(v).all()
            ref[keys][metric] = interval(eval_cohort.actual(v), eval_cohort.sampled(v))
        gpu = values((), references, eval_cohort.ids, cfg, "gpu_seconds")
        api = values((), references, eval_cohort.ids, cfg, "api_cost_usd")
        lat = values((), references, eval_cohort.ids, cfg, "latency_seconds")
        cost[keys] = {
            str(rate): float(eval_cohort.actual(1000 * (api + gpu * rate / 3600)))
            for rate in (0.5, 1.0, 2.0)
        }
        times[keys] = [float(np.mean(lat)), float(np.median(lat)), float(np.quantile(lat, 0.95))]
        judges[keys] = {}
        for judge in JUDGES.values():
            judges[keys][judge] = {}
            for metric in ENDPOINTS:
                v = values((judge,), judgments, qc.ids, cfg, metric)
                missing += int(np.isnan(v).sum())
                judges[keys][judge][metric] = interval(qc.actual(v), qc.sampled(v))

    contrasts, closest = {}, {}
    comparisons = (
        ("Refine vs. direct", 1, 0),
        ("1 to 2", 2, 0),
        ("2 to 4", 3, 2),
        ("4 to 8", 4, 3),
    )
    for model in FAMILIES:
        target = cost[symbol(condition(model, "refinement"))]["1.0"]
        closest[model] = min(
            METHODS[2:],
            key=lambda m: abs(np.log(cost[symbol(condition(model, m))]["1.0"] / target)),
        )
    for judge in JUDGES.values():
        family = {}
        for model in FAMILIES:
            for label, a, b in (
                *comparisons,
                ("Refine vs. closest", 1, METHODS.index(closest[model])),
            ):
                for metric in ENDPOINTS:
                    first, second = (
                        values(
                            (judge,), judgments, qc.ids, condition(model, METHODS[index]), metric
                        )
                        for index in (a, b)
                    )
                    family[f"{model}|{label}|{metric}"] = 100 * (first - second)
        contrasts[judge] = simultaneous(qc, family)

    scaling = {}
    for model, metric in it.product(FAMILIES, ENDPOINTS):
        base = values(("DeepSeek",), judgments, qc.ids, condition(model, "direct"), metric)
        for method in METHODS[1:]:
            score = values(("DeepSeek",), judgments, qc.ids, condition(model, method), metric)
            scaling[f"{model}|{method}|{metric}"] = 100 * (score - base)

    per_dataset = []
    for cfg in configs:
        for group in SOURCES:
            ids = [
                i
                for i in eval_cohort.ids
                if group in ("full", datasets[i])
                or group == "aci_bench_official_test"
                and i in aci_test
            ]
            item = {"condition": symbol(cfg), "cohort": group, "n": len(ids)}
            item.update(
                {m: float(np.mean(values((), references, ids, cfg, m))) for m in REFERENCES}
            )
            item["latency_median_s"] = float(
                np.median(values((), references, ids, cfg, "latency_seconds"))
            )
            item["cost_milliusd"] = float(
                np.mean(
                    1000
                    * (
                        values((), references, ids, cfg, "api_cost_usd")
                        + values((), references, ids, cfg, "gpu_seconds") / 3600
                    )
                )
            )
            for judge, metric in it.product(JUDGES.values(), ENDPOINTS):
                both = [i for i in ids if i in judge_ids]
                item[f"{judge}_{metric}"] = float(
                    np.nanmean(values((judge,), judgments, both, cfg, metric))
                )
            per_dataset.append(item)
    with (REPORT / "by_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_dataset[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_dataset)
    return (
        qc,
        configs,
        {
            "reference": ref,
            "judge": judges,
            "cost": cost,
            "time": times,
            "closest_cost_method": closest,
            "rq1": contrasts,
            "rq1_vs_direct": simultaneous(qc, scaling),
            "unavailable_base_scores": missing,
            "pilot": audit["pilot_selection"],
        },
        per_dataset,
    )


def decoding_summary(audit, qc, datasets, references, judgments):
    lower_audit = audited_results(DATA_C16)
    assert lower_audit["concurrency"] == 16
    earlier_plan, later_plan = (read(p.parent / "plan.json") for p in (DATA, DATA_C16))
    assert earlier_plan["concurrency"] == 64
    assert all(later_plan[k] == v for k, v in earlier_plan.items() if k != "concurrency")
    assert later_plan["hosted_auxiliary_concurrency"] == 64
    lower_refs, lower_datasets, _ = load_references(DATA_C16)
    lower_judgments = load_judgments(DATA_C16)
    assert lower_datasets == datasets
    assert Counter(j for j, _, _ in lower_judgments) == {"DeepSeek": 850, "Luna": 850}
    eval_cohort = Cohort(datasets)
    paired_cases = np.concatenate(eval_cohort.draws, axis=1)
    audits = {16: lower_audit, 64: audit}
    ref = {16: lower_refs, 64: references}
    judge = {16: lower_judgments, 64: judgments}
    times, median_effects, resources, ref_effects = {}, {}, {}, {}
    quality = {name: {} for name in JUDGES.values()}
    configs = [(m, condition("Qwen3-4B", m)) for m in METHODS]
    for load, (method, standard) in it.product(LOADS, configs):
        eagle = condition("Qwen3-4B", method, "eagle3")
        prefix = f"{load}|{method}"

        def by_mode(metric):
            return [
                values((), ref[load], eval_cohort.ids, cfg, metric) for cfg in (standard, eagle)
            ]

        base, spec = by_mode("latency_seconds")
        times[prefix] = [
            [float(np.mean(v)), float(np.median(v)), float(np.quantile(v, 0.95))]
            for v in (base, spec)
        ]
        median_effects[prefix] = interval(
            np.median(spec) - np.median(base),
            np.median(spec[paired_cases], axis=1) - np.median(base[paired_cases], axis=1),
        )
        resources[f"{prefix}|latency"] = spec - base
        gpu0, gpu1 = by_mode("gpu_seconds")
        api0, api1 = by_mode("api_cost_usd")
        for rate in (0.5, 1.0, 2.0):
            resources[f"{prefix}|cost|{rate}"] = 1000 * (api1 - api0 + (gpu1 - gpu0) * rate / 3600)
        for metric in REFERENCES:
            r0, r1 = by_mode(metric)
            ref_effects[f"{prefix}|{metric}"] = 100 * (r1 - r0)
        for name, metric in it.product(JUDGES.values(), ENDPOINTS):
            if (name, qc.ids[0], standard) not in judge[load]:
                continue
            v0, v1 = (
                values((name,), judge[load], qc.ids, cfg, metric) for cfg in (standard, eagle)
            )
            quality[name][f"{prefix}|{metric}"] = 100 * (v1 - v0)
    interaction = {m: resources[f"16|{m}|latency"] - resources[f"64|{m}|latency"] for m in METHODS}
    return {
        "rq2_latency": times,
        "rq2_quality": {name: simultaneous(qc, contrasts) for name, contrasts in quality.items()},
        "rq2_resources": simultaneous(eval_cohort, resources),
        "rq2_median_latency": median_effects,
        "rq2_reference": simultaneous(eval_cohort, ref_effects),
        "rq2_latency_interaction": simultaneous(eval_cohort, interaction),
        "performance": {load: audits[load]["performance"] for load in LOADS},
    }


def agreement(qc, configs, judgments):
    paths = {name: DATA / filename for name, filename in JUDGMENT_FILES.items()}
    labels = {
        judge: {
            (row["example_id"], key(row, "model_under_test")): {
                kind: {entry[f"{kind}_id"]: entry["label"] for entry in row[f"{kind}_labels"]}
                for kind in ("claim", "fact")
            }
            for row in jsonl(path)
            if row["repeat"] == 1
        }
        for judge, path in paths.items()
    }

    def matrices(a, b, cohort, kind):
        alphabet = sorted(
            {label for group in (a, b) for r in group.values() for label in r[kind].values()}
        )
        index = {label: i for i, label in enumerate(alphabet)}
        counts = np.zeros((len(cohort.ids), len(index), len(index)), dtype=int)
        for n, i in enumerate(cohort.ids):
            for cfg in configs:
                left, right = (group[(i, cfg)][kind] for group in (a, b))
                assert left.keys() == right.keys()
                for item, state in left.items():
                    counts[n, index[state], index[right[item]]] += 1
        return counts

    def agreements(counts, cohort):
        def compute(confusion):
            total = confusion.sum(axis=(-1, -2))
            raw = np.trace(confusion, axis1=-2, axis2=-1) / total
            expected = (confusion.sum(axis=-1) * confusion.sum(axis=-2)).sum(
                axis=-1
            ) / total.astype(float) ** 2
            return raw, (raw - expected) / (1 - expected)

        point = compute(counts.sum(axis=0))
        draws = compute(sum(counts[idx].sum(axis=1) for idx in cohort.draws))
        return {
            "agreement": interval(point[0], draws[0]),
            "kappa": interval(point[1], draws[1]),
            "labels": int(counts.sum()),
        }

    def score_matrix(judge, cohort, metric, selected=configs):
        return np.array(
            [[judgments[(judge, i, cfg)][metric] for cfg in selected] for i in cohort.ids]
        )

    def score_rho(left, right, cohort):
        def estimator(x, y):
            valid = np.isfinite(x) & np.isfinite(y)
            if not valid.all():
                return float(rho(x[valid], y[valid]))
            return float(rho(x.ravel(), y.ravel()))

        point = estimator(left, right)
        indexes = np.concatenate([g[:RANK_BOOT] for g in cohort.draws], axis=1)
        draws = np.array([estimator(left[g], right[g]) for g in indexes])
        return interval(point, draws)

    pairs = {}
    for a, b in it.combinations(JUDGES.values(), 2):
        row = {
            kind: agreements(matrices(labels[a], labels[b], qc, kind), qc)
            for kind in ("claim", "fact")
        }
        row["scores"] = {
            m: score_rho(score_matrix(a, qc, m), score_matrix(b, qc, m), qc) for m in ENDPOINTS
        }
        row["ranks"] = {}
        for model, mode in (
            ("Gemma E4B", "standard"),
            ("Qwen3-4B", "standard"),
            ("Qwen3-4B", "eagle3"),
        ):
            selected = [condition(model, method, mode) for method in METHODS]
            row["ranks"][f"{model}|{mode}"] = {}
            for m in ENDPOINTS:
                x, y = (score_matrix(j, qc, m, selected) for j in (a, b))
                draws = rho(qc.sampled(x)[:RANK_BOOT], qc.sampled(y)[:RANK_BOOT])
                row["ranks"][f"{model}|{mode}"][m] = interval(
                    rho(qc.actual(x), qc.actual(y)), draws
                )
        pairs[f"{a}/{b}"] = row

    distributions = {}
    score_gaps = {}
    for judge in JUDGES.values():
        distributions[judge] = {}
        for metric in ENDPOINTS:
            scores = score_matrix(judge, qc, metric)
            distributions[judge][metric] = {
                "equal_dataset_mean_percent": 100 * float(qc.actual(np.nanmean(scores, axis=1))),
                "zero_scores": int(np.count_nonzero(scores == 0)),
                "perfect_scores": int(np.count_nonzero(scores == 1)),
            }
    for (left, right), metric in it.product(it.combinations(JUDGES.values(), 2), ENDPOINTS):
        diff = score_matrix(left, qc, metric) - score_matrix(right, qc, metric)
        score_gaps[f"{left}/{right}|{metric}"] = 100 * np.nanmean(diff, axis=1)
    return {
        "pairs": pairs,
        "rank_resamples": RANK_BOOT,
        "distributions": distributions,
        "score_gaps_percentage_points": simultaneous(qc, score_gaps),
    }


def save(fig, name):
    fig.savefig(PAPER / "figures" / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def label_effect_directions(ax, negative, positive):
    ax.axvline(0, color="0.36", lw=0.9, ls="--")
    left, right = ax.get_xlim()
    # Reserve at least 40% of the panel for each sign so both labels fit.
    ax.set_xlim(min(left, -2 * right / 3), max(right, -2 * left / 3))
    ax.text(0.02, 1.02, f"← {negative}", transform=ax.transAxes, fontsize=9.5)
    ax.text(0.98, 1.02, f"{positive} →", transform=ax.transAxes, ha="right", fontsize=9.5)


def scaling_figure(contrasts):
    fig, axes = plt.subplots(
        2, 2, sharex=True, sharey="col", figsize=(6.29, 3.22), layout="constrained"
    )
    x = np.arange(4)
    bounds = (-0.16, 3.16)
    band_color, refine_color = "#e4e7eb", "#333333"

    for row, (model, color, marker) in enumerate(
        zip(FAMILIES, (BLUE, ORANGE), ("o", "s"), strict=True)
    ):
        for col, (metric, title) in enumerate(
            zip(
                ENDPOINTS,
                ("Unsupported claim rate\n(lower is better)", "Completeness\n(higher is better)"),
                strict=True,
            )
        ):
            ax = axes[row, col]
            point, lo, hi = contrasts[f"{model}|refinement|{metric}"]["simultaneous"]
            selection = np.array(
                [contrasts[f"{model}|{method}|{metric}"]["simultaneous"] for method in METHODS[2:]]
            )
            ax.axhspan(lo, hi, color=band_color, lw=0)
            ax.axhline(0, color="0.61", lw=0.7)
            ax.axhline(point, color=refine_color, lw=1.5, ls=":")
            ax.plot(x, np.r_[0, selection[:, 0]], color=color, marker=marker, ms=4.3, lw=1.45)
            ax.errorbar(
                x[1:],
                selection[:, 0],
                yerr=[selection[:, 0] - selection[:, 1], selection[:, 2] - selection[:, 0]],
                fmt="none",
                ecolor=color,
                elinewidth=1.0,
                capsize=2.5,
            )
            ax.set(xlim=bounds, xticks=x, xticklabels=(1, 2, 4, 8))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="0.88", lw=0.55)
            if row == 0:
                ax.set_title(title, fontsize=10.6)
            if col == 0:
                ax.set_ylabel(model, fontsize=10.4)

    fig.supxlabel("Drafts available for selection", fontsize=10.5)
    fig.supylabel("Change from one draft (percentage points)", fontsize=10.5)
    fig.legend(
        handles=[
            Line2D([], [], color=GREY, marker="o", lw=1.45, ms=4.2, label="Draft selection"),
            Line2D([], [], color=refine_color, ls=":", lw=1.5, label="One revision"),
            Patch(facecolor=band_color, edgecolor="none", label="Revision 95% interval"),
        ],
        frameon=False,
        loc="outside upper center",
        ncol=3,
    )
    save(fig, "scaling_effects")


def figures(s):
    fig, axes = plt.subplots(1, 3, figsize=(6.29, 2.67), layout="constrained")
    for ax, metric, title in zip(
        axes,
        (*ENDPOINTS, "entity_f1"),
        ("Unsupported claims", "Completeness", "Biomedical overlap"),
        strict=True,
    ):
        for n, model in enumerate(FAMILIES):
            keys = [symbol(condition(model, m)) for m in METHODS]
            cost = [s["cost"][k]["1.0"] for k in keys]
            y = (
                np.array(
                    [
                        s["reference"][k][metric]
                        if metric == "entity_f1"
                        else s["judge"][k]["DeepSeek"][metric]
                        for k in keys
                    ]
                )
                * 100
            )
            color, marker = (BLUE, "o") if n == 0 else (ORANGE, "s")
            ix = [0, 2, 3, 4]
            ax.errorbar(
                np.array(cost)[ix],
                y[ix, 0],
                yerr=[y[ix, 0] - y[ix, 1], y[ix, 2] - y[ix, 0]],
                label=model,
                color=color,
                marker=marker,
                ms=3.7,
                lw=1.2,
                capsize=2,
            )
            ax.errorbar(
                cost[1],
                y[1, 0],
                yerr=[[y[1, 0] - y[1, 1]], [y[1, 2] - y[1, 0]]],
                color=color,
                marker="D",
                ms=5,
                mfc="white",
                lw=1.0,
                capsize=2,
            )
        ax.set(
            title=title,
            xlabel="USD per 1,000 notes",
            ylabel="F1 (%)" if metric == "entity_f1" else "Rate (%)",
        )
        ax.grid(axis="y", color="0.87", lw=0.6)
    fig.legend(
        *axes[0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncol=2
    )
    save(fig, "cost_quality")

    scaling_figure(s["rq1_vs_direct"])

    fig, (ax, bx) = plt.subplots(1, 2, sharey=True, figsize=(6.29, 2.66), layout="constrained")
    for metric, axis, title, xlabel, negative, positive in (
        ("latency", ax, "Mean method latency", "EAGLE-3 minus standard (s)", "Faster", "Slower"),
        (
            "cost|1.0",
            bx,
            "Mean cost per 1,000 notes",
            "EAGLE-3 minus standard (USD)",
            "Lower cost",
            "Higher cost",
        ),
    ):
        for load, (color, marker, offset) in zip(
            LOADS, ((BLUE, "o", -0.16), (ORANGE, "s", 0.16)), strict=True
        ):
            arr = np.array(
                [s["rq2_resources"][f"{load}|{m}|{metric}"]["simultaneous"] for m in METHODS]
            )
            axis.errorbar(
                arr[:, 0],
                np.arange(len(METHODS)) + offset,
                xerr=[arr[:, 0] - arr[:, 1], arr[:, 2] - arr[:, 0]],
                marker=marker,
                ms=4.0,
                ls="none",
                color=color,
                capsize=2,
                label=f"{load} concurrent requests",
            )
        axis.set(xlabel=xlabel, yticks=range(5), yticklabels=LABELS)
        axis.set_title(title, pad=17)
        label_effect_directions(axis, negative, positive)
        axis.grid(axis="x", color="0.89", lw=0.6)
    ax.invert_yaxis()
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside upper center", ncol=2)
    save(fig, "decoding_resources")


def tables(s, configs, per_dataset):
    ref = s["reference"]
    contents = []
    for model, method, mode in configs:
        k = symbol(condition(model, method, mode))
        d = s["judge"][k]
        label = LABELS[METHODS.index(method)]
        contents.append(
            [
                model,
                "EAGLE-3" if mode == "eagle3" else "Standard",
                label,
                *[f"{100 * ref[k][m][0]:.1f}" for m in ("rougeL", "bertscore_f1", "entity_f1")],
                *[f"{100 * d[j][m][0]:.1f}" for j in JUDGES.values() for m in ENDPOINTS],
            ]
        )
    bold_best_estimates(contents, 3, (max, max, max) + (min, max) * len(JUDGES))
    table(
        "conditions",
        "lll" + "r" * (3 + 2 * len(JUDGES)),
        [
            "Model",
            "Decode",
            "Method",
            "ROUGE-L",
            "BERTScore",
            "Entity F1",
        ]
        + ["Unsup.", "Comp."] * len(JUDGES),
        contents,
        (
            r"& & & \multicolumn{3}{c}{Reference Scores} & \multicolumn{2}{c}{DeepSeek}"
            r" & \multicolumn{2}{c}{GPT-6 Luna} & \multicolumn{2}{c}{Gemini} \\",
            r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}",
        ),
    )
    loads = []
    for method, label in zip(METHODS, LABELS, strict=True):
        loads.append(
            [
                label,
                *[
                    f"{x:.2f}"
                    for load in LOADS
                    for stats in s["rq2_latency"][f"{load}|{method}"]
                    for x in stats
                ],
            ]
        )
    bold_best_estimates(loads, 1, (min,) * 12)
    table(
        "latency",
        "l" + "r" * 12,
        ["Method"] + ["Mean", "Med.", "P95"] * 4,
        loads,
        (
            r"& \multicolumn{6}{c}{16 concurrent requests} "
            r"& \multicolumn{6}{c}{64 concurrent requests} \\",
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
            (r"& \multicolumn{3}{c}{Standard} & \multicolumn{3}{c}{EAGLE-3} " * 2) + r"\\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
        ),
    )
    decoding_rows = [
        (
            load,
            judge,
            label,
            *[
                format_interval(contrasts[f"{load}|{method}|{metric}"]["simultaneous"])
                for metric in ENDPOINTS
            ],
        )
        for load, (judge, contrasts), (method, label) in it.product(
            LOADS, s["rq2_quality"].items(), zip(METHODS, LABELS, strict=True)
        )
        if f"{load}|{method}|completeness" in contrasts
    ]
    table(
        "decoding_quality",
        "rllrr",
        ["Load", "Judge", "Method", "Unsupported rate", "Completeness"],
        decoding_rows,
    )
    rows = []
    for name, pair in s["agreement"]["pairs"].items():
        rows.append(
            (
                name.replace("/", "--"),
                *[format_interval(pair[k]["kappa"]) for k in ("claim", "fact")],
                *[format_interval(pair["scores"][m]) for m in ENDPOINTS],
            )
        )
    table(
        "agreement",
        "lrrrr",
        [
            "Judges",
            r"Claim $\kappa$",
            r"Fact $\kappa$",
            r"Unsupported $\rho$",
            r"Completeness $\rho$",
        ],
        rows,
    )
    rank_rows = []
    for pair, data in s["agreement"]["pairs"].items():
        for model, ranks in data["ranks"].items():
            rank_rows.append(
                (
                    pair.replace("/", "--"),
                    model.replace("|standard", " (std.)").replace("|eagle3", " (EAGLE)"),
                    *[format_interval(ranks[m]) for m in ENDPOINTS],
                )
            )
    table(
        "ranks",
        "llrr",
        ["Judges", "Model", r"Unsupported $\rho$", r"Completeness $\rho$"],
        rank_rows,
    )
    rows = []
    for model in FAMILIES:
        for cohort in (*DATASETS, "aci_bench_official_test"):
            a, b = (
                next(
                    r
                    for r in per_dataset
                    if r["cohort"] == cohort and r["condition"] == symbol(condition(model, m))
                )
                for m in ("direct", "refinement")
            )
            rows.append(
                (
                    model,
                    {
                        "aci_bench": "ACI all",
                        "primock57": "PriMock57",
                        "omi_health": "OMI",
                        "aci_bench_official_test": "ACI official test",
                    }[cohort],
                    a["n"],
                    *[f"{100 * a[k]:.1f} / {100 * b[k]:.1f}" for k in ("rougeL", "entity_f1")],
                )
            )
    table("datasets", "llrrr", ["Model", "Dataset", "Cases", "ROUGE-L", "Entity F1"], rows)


def main():
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    loaded = load()
    qc, configs, summary, per_dataset = compilation_summary(*loaded)
    summary["agreement"] = agreement(qc, configs, loaded[-1])
    audit, references, datasets, _, judgments = loaded
    summary.update(decoding_summary(audit, qc, datasets, references, judgments))
    summary["resamples"] = BOOT
    summary["seed"] = SEED
    summary["source_hashes"] = {
        str(path.relative_to(ROOT)): sha(path)
        for path in (
            DATA / "reference_scores.json.examples.jsonl",
            DATA_C16 / "reference_scores.json.examples.jsonl",
            DATA_C16 / "judge_scores.json.examples.jsonl",
            GEMINI_DATA / "judge_scores.json.examples.jsonl",
            *(DATA / name for name in JUDGMENT_FILES.values()),
        )
    }
    (REPORT / "statistics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tables(summary, configs, per_dataset)
    figures(summary)


if __name__ == "__main__":
    main()
