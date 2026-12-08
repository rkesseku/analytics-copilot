"""
bench/analysis.py

Turn the per-question benchmark records into the reported metrics:

  - execution accuracy per model and configuration, with percentile bootstrap
    95% intervals over questions
  - paired bootstrap differences between configurations (same questions)
  - accuracy by BIRD difficulty label and by database
  - cost of self-correction: LLM calls, tokens and latency per question
  - what the validator blocked on first attempts, and why
  - retriever recall: share of questions whose retrieved tables cover every
    table the gold query reads
  - the error taxonomy, from hand labels in evals/bird/error_labels.csv

Outputs: docs/results/bird_metrics.json plus tidy CSVs under docs/brief/data
for the R figures. Only questions that finished under every configuration for
a model are used, so all comparisons are paired.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from analytics_copilot.bench.runner import CONFIGS

N_BOOT = 10_000
ERROR_LABELS = Path("evals") / "bird" / "error_labels.csv"
TAXONOMY = (
    "schema_linking",
    "wrong_join",
    "wrong_filter",
    "wrong_aggregation",
    "output_shape",
    "other",
)


def load_records(results_dir: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(results_dir).glob("*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def complete_questions(records: list[dict[str, Any]], model: str) -> list[int]:
    """Question ids that have a record for every configuration of `model`."""
    seen: dict[int, set[str]] = defaultdict(set)
    for r in records:
        if r["model"] == model:
            seen[r["question_id"]].add(r["config"])
    return sorted(q for q, cfgs in seen.items() if set(CONFIGS) <= cfgs)


def bootstrap_mean_ci(
    values: Sequence[float], *, n_boot: int = N_BOOT, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and percentile 95% interval from resampling the values."""
    n = len(values)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (sum(values) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], *, n_boot: int = N_BOOT, seed: int = 0
) -> dict[str, float]:
    """Mean of b - a with a paired percentile 95% interval and a two-sided p-value."""
    if len(a) != len(b):
        raise ValueError("Paired samples must have the same length.")
    diffs = [y - x for x, y in zip(a, b)]
    mean, lo, hi = bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed)
    n = len(diffs)
    rng = random.Random(seed + 1)
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    # Share of bootstrap means on the far side of zero, doubled (sign-flip style).
    if mean >= 0:
        tail = sum(1 for m in boots if m <= 0) / n_boot
    else:
        tail = sum(1 for m in boots if m >= 0) / n_boot
    return {
        "diff": mean,
        "lo": lo,
        "hi": hi,
        "p_boot": min(1.0, 2 * tail),
        "b_wins": sum(1 for d in diffs if d > 0),
        "a_wins": sum(1 for d in diffs if d < 0),
        "n": n,
    }


def _index(records: list[dict[str, Any]]) -> dict[tuple[str, str, int], dict[str, Any]]:
    return {(r["model"], r["config"], r["question_id"]): r for r in records}


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def load_error_labels(path: str | Path = ERROR_LABELS) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as fh:
        return [row for row in csv.DictReader(fh) if row.get("category")]


def summarize(
    records: list[dict[str, Any]],
    *,
    labels: list[dict[str, str]] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute every reported number from the records."""
    idx = _index(records)
    models = sorted({r["model"] for r in records})
    out: dict[str, Any] = {"models": {}, "cross_model": {}}

    for model in models:
        qids = complete_questions(records, model)
        if not qids:
            continue
        m: dict[str, Any] = {"n_questions": len(qids), "configs": {}, "paired": {}}
        correct = {
            c: [float(idx[(model, c, q)]["correct"]) for q in qids] for c in CONFIGS
        }
        for c in CONFIGS:
            recs = [idx[(model, c, q)] for q in qids]
            ex, lo, hi = bootstrap_mean_ci(correct[c], seed=seed)
            first = Counter(r["first_outcome"] for r in recs)
            final = Counter(r["outcome"] for r in recs)
            blocks = Counter(r["first_block_reason"] for r in recs if r["first_block_reason"])
            retried = [r for r in recs if r["llm_calls"] > 1]
            m["configs"][c] = {
                "correct": int(sum(correct[c])),
                "ex": ex,
                "ex_lo": lo,
                "ex_hi": hi,
                "ex_if_extra_columns_allowed": _mean(
                    [float(r["correct"] or r["extra_columns_match"]) for r in recs]
                ),
                "first_outcomes": dict(first),
                "final_outcomes": dict(final),
                "first_block_reasons": dict(blocks),
                "llm_calls_mean": _mean([r["llm_calls"] for r in recs]),
                "extra_calls_mean": _mean([r["llm_calls"] - 1 for r in recs]),
                "share_retried": len(retried) / len(recs),
                "retries_repaired": sum(1 for r in retried if r["correct"]),
                "retried": len(retried),
                "prompt_tokens_mean": _mean([r["prompt_tokens"] for r in recs]),
                "completion_tokens_mean": _mean([r["completion_tokens"] for r in recs]),
                "total_tokens_mean": _mean(
                    [r["prompt_tokens"] + r["completion_tokens"] for r in recs]
                ),
                "latency_ms_mean": _mean([r["latency_ms"] for r in recs]),
                "latency_ms_median": sorted(r["latency_ms"] for r in recs)[len(recs) // 2],
                "schema_tables_mean": _mean([r["schema_tables"] for r in recs]),
            }
            if c != "full_schema":
                with_gold = [r for r in recs if r.get("gold_tables")]
                m["configs"][c]["retrieval_recall_all_gold_tables"] = _mean(
                    [
                        float(set(r["gold_tables"]) <= {t.lower() for t in r["retrieved_tables"]})
                        for r in with_gold
                    ]
                )
                m["configs"][c]["share_schema_narrowed"] = _mean(
                    [float(r["schema_tables"] < r["schema_tables_total"]) for r in recs]
                )
        for name, (a, b) in {
            "retrieved_vs_full": ("full_schema", "retrieved"),
            "self_correct_vs_retrieved": ("retrieved", "self_correct"),
            "self_correct_vs_full": ("full_schema", "self_correct"),
        }.items():
            m["paired"][name] = paired_bootstrap_diff(correct[a], correct[b], seed=seed)

        by_diff: dict[str, dict[str, Any]] = {}
        for diff in sorted({idx[(model, CONFIGS[0], q)]["difficulty"] for q in qids}):
            dq = [q for q in qids if idx[(model, CONFIGS[0], q)]["difficulty"] == diff]
            by_diff[diff] = {
                "n": len(dq),
                **{c: _mean([float(idx[(model, c, q)]["correct"]) for q in dq]) for c in CONFIGS},
            }
        m["by_difficulty"] = by_diff
        by_db: dict[str, dict[str, Any]] = {}
        for db in sorted({idx[(model, CONFIGS[0], q)]["db_id"] for q in qids}):
            dq = [q for q in qids if idx[(model, CONFIGS[0], q)]["db_id"] == db]
            by_db[db] = {
                "n": len(dq),
                **{c: _mean([float(idx[(model, c, q)]["correct"]) for q in dq]) for c in CONFIGS},
            }
        m["by_database"] = by_db

        # Split by whether the retriever kept every table the gold query reads.
        by_recall: dict[str, dict[str, Any]] = {}
        for label, want in (("all_gold_tables_retrieved", True), ("gold_table_missed", False)):
            dq = [
                q for q in qids
                if idx[(model, "retrieved", q)].get("gold_tables")
                and (set(idx[(model, "retrieved", q)]["gold_tables"])
                     <= {t.lower() for t in idx[(model, "retrieved", q)]["retrieved_tables"]}) == want
            ]
            by_recall[label] = {
                "n": len(dq),
                **{c: _mean([float(idx[(model, c, q)]["correct"]) for q in dq]) for c in CONFIGS},
            }
        m["by_retrieval_recall"] = by_recall

        # What the self-correction retries turned first-attempt failures into.
        transitions = Counter(
            (idx[(model, "self_correct", q)]["first_outcome"], idx[(model, "self_correct", q)]["outcome"])
            for q in qids
            if idx[(model, "self_correct", q)]["llm_calls"] > 1
        )
        m["retry_transitions"] = [
            {"first": a, "final": b, "count": k} for (a, b), k in sorted(transitions.items())
        ]
        out["models"][model] = m

    if len(models) == 2:
        a_model, b_model = models  # alphabetical: openai/gpt-oss-120b, openai/gpt-oss-20b
        shared = sorted(
            set(complete_questions(records, a_model)) & set(complete_questions(records, b_model))
        )
        for c in CONFIGS:
            a = [float(idx[(a_model, c, q)]["correct"]) for q in shared]
            b = [float(idx[(b_model, c, q)]["correct"]) for q in shared]
            out["cross_model"][c] = {
                "a": a_model,
                "b": b_model,
                **paired_bootstrap_diff(a, b, seed=seed),
            }

    if labels:
        counts = Counter(row["category"] for row in labels)
        out["error_taxonomy"] = {
            "n_labelled": len(labels),
            "counts": {k: counts.get(k, 0) for k in TAXONOMY},
            "by_model": {
                model: dict(Counter(r["category"] for r in labels if r["model"] == model))
                for model in sorted({r["model"] for r in labels})
            },
        }
    return out


def failure_sample(
    records: list[dict[str, Any]], *, per_model: int = 25, config: str = "self_correct", seed: int = 0
) -> list[dict[str, Any]]:
    """A reproducible random sample of wrong answers to label by hand."""
    rng = random.Random(seed)
    sample: list[dict[str, Any]] = []
    for model in sorted({r["model"] for r in records}):
        qids = set(complete_questions(records, model))
        misses = sorted(
            (r for r in records
             if r["model"] == model and r["config"] == config and r["question_id"] in qids
             and r["outcome"] == "wrong_result"),
            key=lambda r: r["question_id"],
        )
        sample.extend(rng.sample(misses, min(per_model, len(misses))))
    return sample


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def write_figure_data(summary: dict[str, Any], data_dir: Path) -> None:
    acc, paired, outcomes, cost, diff_rows, db_rows = [], [], [], [], [], []
    recall_rows, retry_rows = [], []
    for model, m in summary["models"].items():
        for c, s in m["configs"].items():
            acc.append([model, c, m["n_questions"], s["correct"], s["ex"], s["ex_lo"], s["ex_hi"]])
            for o, k in s["first_outcomes"].items():
                outcomes.append([model, c, "first", o, k])
            for o, k in s["final_outcomes"].items():
                outcomes.append([model, c, "final", o, k])
            cost.append([
                model, c, s["llm_calls_mean"], s["prompt_tokens_mean"],
                s["completion_tokens_mean"], s["latency_ms_mean"],
            ])
        for name, p in m["paired"].items():
            paired.append([model, name, p["diff"], p["lo"], p["hi"], p["p_boot"]])
        for d, s in m["by_difficulty"].items():
            diff_rows.extend([model, d, s["n"], c, s[c]] for c in CONFIGS)
        for d, s in m["by_database"].items():
            db_rows.extend([model, d, s["n"], c, s[c]] for c in CONFIGS)
        for d, s in m.get("by_retrieval_recall", {}).items():
            recall_rows.extend([model, d, s["n"], c, s[c]] for c in CONFIGS)
        for t in m.get("retry_transitions", []):
            retry_rows.append([model, t["first"], t["final"], t["count"]])
    _write_csv(data_dir / "bird_retrieval_split.csv",
               ["model", "split", "n", "config", "ex"], recall_rows)
    _write_csv(data_dir / "bird_retries.csv", ["model", "first", "final", "count"], retry_rows)
    _write_csv(data_dir / "bird_accuracy.csv",
               ["model", "config", "n", "correct", "ex", "lo", "hi"], acc)
    _write_csv(data_dir / "bird_paired.csv",
               ["model", "comparison", "diff", "lo", "hi", "p_boot"], paired)
    _write_csv(data_dir / "bird_outcomes.csv",
               ["model", "config", "stage", "outcome", "count"], outcomes)
    _write_csv(data_dir / "bird_cost.csv",
               ["model", "config", "calls", "prompt_tokens", "completion_tokens", "latency_ms"],
               cost)
    _write_csv(data_dir / "bird_difficulty.csv",
               ["model", "difficulty", "n", "config", "ex"], diff_rows)
    _write_csv(data_dir / "bird_database.csv", ["model", "db_id", "n", "config", "ex"], db_rows)
    if "error_taxonomy" in summary:
        tax = summary["error_taxonomy"]
        _write_csv(data_dir / "bird_errors.csv", ["category", "count"],
                   [[k, v] for k, v in tax["counts"].items()])


def analyze(
    *,
    results_dir: Path,
    out_dir: Path,
    data_dir: Path = Path("docs") / "brief" / "data",
    labels_path: Path = ERROR_LABELS,
    seed: int = 0,
) -> dict[str, Any]:
    records = load_records(results_dir)
    summary = summarize(records, labels=load_error_labels(labels_path), seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bird_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_figure_data(summary, data_dir)
    sample = failure_sample(records, seed=seed)
    _write_csv(
        Path("evals") / "bird" / "failure_sample.csv",
        ["model", "question_id", "db_id", "final_sql"],
        [[r["model"], r["question_id"], r["db_id"], r["final_sql"]] for r in sample],
    )
    for model, m in summary["models"].items():
        line = ", ".join(
            f"{c} {s['ex']:.3f} [{s['ex_lo']:.3f}, {s['ex_hi']:.3f}]"
            for c, s in m["configs"].items()
        )
        print(f"{model} (n={m['n_questions']}): {line}")
    return summary
