"""
Command line for the BIRD Mini-Dev benchmark.

    python -m analytics_copilot.bench run --n 120          # calls Groq on cache misses
    python -m analytics_copilot.bench run --n 120 --offline  # cache only, no network
    python -m analytics_copilot.bench analyze               # metrics + figure data

Data: run scripts/download_bird.sh first (raw files stay out of git).
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

from analytics_copilot.bench.bird import (
    DEFAULT_DATA_DIR,
    database_path,
    load_examples,
    load_schemas,
    stratified_sample,
)
from analytics_copilot.bench.cache import CachedLLMClient
from analytics_copilot.bench.runner import CONFIGS, BirdRunner, run_model

DEFAULT_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
DEFAULT_CACHE = Path("evals") / "bird" / "cache"
DEFAULT_RESULTS = Path("evals") / "bird" / "results"


def _slug(model: str) -> str:
    return model.replace("/", "_")


def cmd_run(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    examples = load_examples(data_dir / "mini_dev_sqlite.jsonl")
    schemas = load_schemas(data_dir / "sqlite_schemas.json")
    sample = stratified_sample(examples, args.n, seed=args.seed)
    if args.limit:
        sample = sample[: args.limit]
    db_paths = {db: database_path(data_dir, db) for db in {e.db_id for e in sample}}
    missing = [str(p) for p in db_paths.values() if not p.exists()]
    if missing:
        print(f"Missing databases (run scripts/download_bird.sh): {missing}", file=sys.stderr)
        return 2
    configs = tuple(args.configs.split(",")) if args.configs else CONFIGS
    models = args.models.split(",")
    print(f"{len(sample)} questions x {len(configs)} configs x {len(models)} models")

    errors: list[BaseException] = []

    def work(model: str) -> None:
        try:
            inner = None
            if not args.offline:
                from analytics_copilot.llm.client import GroqClient

                inner = GroqClient(model=model, reasoning_effort=args.reasoning_effort)
            client = CachedLLMClient(
                model=model,
                cache_dir=args.cache_dir,
                inner=inner,
                reasoning_effort=args.reasoning_effort,
            )
            runner = BirdRunner(client=client, model=model, max_retries=args.max_retries)
            t0 = time.time()

            def log(msg: str) -> None:
                print(f"[{model} {time.time() - t0:6.0f}s] {msg}", flush=True)

            run_model(
                runner=runner,
                examples=sample,
                schemas=schemas,
                db_paths=db_paths,
                out_path=Path(args.out_dir) / f"{_slug(model)}.jsonl",
                configs=configs,
                log=log,
            )
            log(f"done, {client.api_calls} new API calls")
        except BaseException as exc:  # noqa: BLE001 - surface thread failures
            errors.append(exc)
            print(f"[{model}] FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    threads = [threading.Thread(target=work, args=(m,)) for m in models]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 1 if errors else 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from analytics_copilot.bench.analysis import analyze

    analyze(results_dir=Path(args.out_dir), out_dir=Path(args.report_dir), seed=args.seed)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m analytics_copilot.bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Generate, validate and execute SQL for the sample.")
    run.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    run.add_argument("--models", default=",".join(DEFAULT_MODELS))
    run.add_argument("--configs", default="", help=f"comma list, default {','.join(CONFIGS)}")
    run.add_argument("--n", type=int, default=120, help="questions in the stratified sample")
    run.add_argument("--limit", type=int, default=0, help="only the first N sampled questions")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--max-retries", type=int, default=2)
    run.add_argument("--reasoning-effort", default="low")
    run.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    run.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    run.add_argument("--offline", action="store_true", help="cache only; fail on a miss")
    run.set_defaults(func=cmd_run)

    ana = sub.add_parser("analyze", help="Compute metrics and write figure data.")
    ana.add_argument("--out-dir", default=str(DEFAULT_RESULTS))
    ana.add_argument("--report-dir", default=str(Path("docs") / "results"))
    ana.add_argument("--seed", type=int, default=0)
    ana.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
