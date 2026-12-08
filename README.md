# Analytics Copilot

[![CI](https://github.com/rkesseku/analytics-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/rkesseku/analytics-copilot/actions/workflows/ci.yml)

A plain-English data assistant. You ask a business question and get back validated SQL, the result table, an optional chart and a short written summary. A parser-based validator is the only path from the language model to the database.

## The problem

Business teams have far more data questions than analysts can answer. A text-to-SQL assistant could close that gap, but before handing one to staff a manager needs to know two things: that it cannot damage or leak data, and how often its answers are right. This project answers both, and it measures the second on a public benchmark rather than on its own test questions.

## Headline result

**On hard questions against real databases it has never seen, the copilot returns the correct answer about 3 times in 10** (29.2%, 95% CI 20.8 to 37.5) using the open model gpt-oss-120b. That was measured on 120 questions sampled from the 2026 BIRD Mini-Dev SQLite benchmark, 116 of them rated challenging.

**Against the known bar.** The BIRD team's [published 2026 baselines](https://huggingface.co/datasets/birdsql/bird_mini_dev) on the same SQLite set run from 21.2% (Qwen3.6-35B-A3B) to 90.0% (Claude Opus 5.5). This pipeline sits just above the weakest of them and about 22 points below the next one up. The comparison is approximate because BIRD's baselines use its own prompt on all 500 questions, but the gap to the stronger models is far wider than the uncertainty. In practice that makes the copilot, with this model, a drafting aid that needs review.

![Execution accuracy beside the BIRD 2026 baselines](docs/brief/figures/bird_accuracy.png)

What drives the number:

- **Schema retrieval saved tokens but cost accuracy.** Sending only the three tables a keyword retriever picked cut prompt tokens by 29% and lowered accuracy to 24.2% (paired difference -5.0 points, 95% CI -10.8 to 0.0). On the 75 questions where the retriever kept every needed table, accuracy matched the full schema exactly. All of the loss came from the 45 questions where it dropped one.
- **Error-driven self-correction barely helped.** Feeding validator and database errors back to the model for up to two retries added 0.23 calls per question and repaired 1 of 19 retried questions (25.0% overall). Twelve retries turned a visible error into a clean-running wrong answer.
- **Most failures are schema linking and filters.** In a hand-labelled random sample of 25 wrong answers, 11 were schema linking (the needed table was missing or the wrong one was used) and 8 were wrong filters, five of which treated placeholder values such as a weight of 0 as real data.
- **The validator held.** It blocked 9 of 240 first attempts: six correctly (placeholder queries, invented tables, a parse error) and three safe `UNION` queries that it rejects by design.

The smaller gpt-oss-20b finished only 28 of the 120 questions before its shared free-tier quota ran out, so its results are partial (32.1%, 14.3% and 21.4% on those 28) and are not used for any claim above.

The two-page brief is [docs/brief/brief.pdf](docs/brief/brief.pdf). The [technical report](docs/brief/technical_report.pdf) has the full method, costs, paired statistics, retry outcomes and error taxonomy.

## Technical details

### Benchmark setup

- **Data.** BIRD Mini-Dev 2026 SQLite annotations (500 questions, 11 databases, CC BY-SA 4.0). `scripts/download_bird.sh` fetches them into `data/raw/bird/` (about 1.4 GB, gitignored).
- **Sample.** 120 questions stratified by database (largest-remainder allocation, seed 0), shuffled so an early stop stays random. The free Groq tier (about 200K tokens per model per day, shared with other projects) set the size.
- **Model.** `openai/gpt-oss-120b` on Groq with low reasoning effort, temperature 0 and a 4,096-token cap. Llama models, the original plan, are no longer served on Groq.
- **Configurations.** Full schema, retrieved schema (keyword retriever, top 3 tables), and retrieved schema with self-correction (retry on validator block, database error, timeout or missing SQL, at most 2 extra calls). All three use the production `SQLValidator` with the database's tables as the allow list and the auto `LIMIT` turned off.
- **Scoring.** BIRD execution accuracy: predicted and gold result rows must match as sets. Percentile bootstrap 95% CIs over questions and paired bootstrap differences between configurations (10,000 resamples).
- **Caching.** Every model response is cached under `evals/bird/cache/`, so the run replays offline at no cost. Per-question records are in `evals/bird/results/` and the metrics in `docs/results/bird_metrics.json`.

| Configuration | Correct / 120 | Accuracy (95% CI) | Mean tokens | Mean calls | Median latency |
|:--|--:|:--|--:|--:|--:|
| Full schema | 35 | 29.2% (20.8 to 37.5) | 2,721 | 1.00 | 3.9 s |
| Retrieved schema | 29 | 24.2% (16.7 to 31.7) | 1,988 | 1.00 | 3.7 s |
| Retrieved + self-correction | 30 | 25.0% (17.5 to 33.3) | 2,369 | 1.23 | 4.2 s |

Reproduce it:

```bash
bash scripts/download_bird.sh                                   # BIRD data + databases
python -m analytics_copilot.bench run --n 120 --models openai/gpt-oss-120b --offline   # replay from cache
python -m analytics_copilot.bench analyze                       # metrics + figure data
Rscript docs/brief/make_figures.R                               # figures
```

Drop `--offline` and set `GROQ_API_KEY` to call the model on cache misses.

### Demo

```bash
$ python -m analytics_copilot.cli "What are the top 3 product categories by revenue for delivered orders?" --today 2026-05-22

==============================================================================
Question: What are the top 3 product categories by revenue for delivered orders?
==============================================================================

Generated SQL
------------------------------------------------------------------------------
SELECT p.category, SUM(oi.quantity * oi.unit_price) AS revenue
FROM order_items oi
JOIN orders o ON oi.order_id = o.order_id
JOIN products p ON oi.product_id = p.product_id
WHERE o.status = 'delivered'
GROUP BY p.category
ORDER BY revenue DESC
LIMIT 3

  Tables used: products, orders, order_items, customers
  Confidence:  0.99
  Rationale:   Join order_items with orders and products to calculate revenue by category.

Result
------------------------------------------------------------------------------
category    | revenue
------------+--------
Home Goods  | 23,305.03
Outdoor     | 10,987.50
Electronics | 10,024.32

  3 row(s).

Summary
------------------------------------------------------------------------------
Home Goods led delivered-order revenue at $23.3K, followed by Outdoor ($11K)
and Electronics ($10K). Note: these figures reflect delivered orders only and
exclude pending or cancelled orders.
```

### What's implemented today

- ✅ **Hand-curated schema metadata** with business-meaning descriptions and example values, formatted for LLM consumption
- ✅ **Keyword-based schema RAG** behind a `SchemaRetriever` protocol (embedding-based retrievers can be swapped in without changes elsewhere)
- ✅ **LLM text-to-SQL generator** with structured (Pydantic) output and confidence scoring
- ✅ **Three-layer SQL safety validator**: parse → statement-type → table allow-list, with CTE awareness and auto LIMIT injection
- ✅ **DuckDB execution layer** with context-manager-safe connection lifecycle
- ✅ **Pluggable SQL backends** behind a small `Backend` protocol (`db/backend.py`): DuckDB is the default, and a **Databricks SQL Warehouse adapter** (`db/databricks.py`) is selectable via `--backend databricks` or `ANALYTICS_BACKEND`. The validator parses in the backend's dialect. The adapter uses the optional `databricks-sql-connector` extra, reads `DATABRICKS_*` env vars, and supports Unity Catalog `catalog.schema` schema introspection via `information_schema`. It is unit-tested against a fake connection but has not been exercised against a live workspace in CI.
- ✅ **Charts**: `viz.py` picks a chart type from the shape of the result (date + number -> line, category + number -> bar, single value -> none), renders a PNG with matplotlib (Agg), and exposes it as `AnswerResult.chart_path` and through the CLI `--chart out.png` flag
- ✅ **Regression harness** (`analytics_copilot.evals`): a versioned held-out query bank (`evals/query_bank.yaml`, 25 questions with gold SQL against the demo schema). Each run scores (a) execution accuracy, comparing result sets with those of the gold SQL (order-insensitive, with a numeric tolerance), and (b) an LLM-as-judge rubric score for the written commentary (faithfulness / relevance / clarity, structured JSON parsed with pydantic). It writes JSON + Markdown reports and exits non-zero when accuracy falls below a configurable threshold. A CI job runs it only when a `GROQ_API_KEY` secret is configured. Harness logic is tested with stub LLM clients.
- ✅ **Result summarizer** producing executive-friendly prose with caveats
- ✅ **CLI** with single-question and interactive modes
- ✅ **Unit tests** covering every layer, including end-to-end pipeline tests using fake LLM clients (zero network in CI)

### Roadmap

- [ ] Embedding-based schema retriever for large schemas
- [x] Self-correction loop that feeds validator and database errors back to the LLM (in the benchmark runner, not yet wired into the interactive CLI)
- [x] Eval harness: held-out query bank + execution accuracy + LLM-as-judge commentary scoring
- [x] Chart output (PNG) chosen from the result shape
- [x] Databricks SQL Warehouse backend via adapter (tested with a fake connection, with live-workspace validation still to do)
- [x] Publish measured accuracy on a public benchmark (BIRD Mini-Dev, above)
- [ ] Finish the gpt-oss-20b run (28 of 120 questions so far)
- [ ] Retriever that keeps foreign-key neighbours and is judged by table recall
- [ ] Streamlit UI for non-CLI demos
- [ ] Additional LLM providers (OpenAI, Anthropic, Ollama)
- [ ] More database backends (Postgres, Snowflake, BigQuery) behind the same `Backend` protocol

### Quick start

```bash
# Clone and set up
git clone git@github.com:rkesseku/analytics-copilot.git
cd analytics-copilot
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
# source .venv/bin/activate      # Mac / Linux

# Install (with dev tools: pytest, ruff, mypy)
pip install -e ".[dev]"

# Configure
cp .env.example .env
# Edit .env and add your GROQ_API_KEY (free at https://console.groq.com)

# Run the demo
python -m analytics_copilot.cli "What are the top 3 product categories by revenue?"

# Or interactively
python -m analytics_copilot.cli --interactive

# Charts: save a PNG when the result shape supports one
python -m analytics_copilot.cli "Monthly revenue in 2025" --chart revenue.png

# Databricks SQL Warehouse (optional extra; set DATABRICKS_* vars in .env)
pip install -e ".[databricks]"
python -m analytics_copilot.cli "Top 3 categories by revenue" --backend databricks

# Regression harness over the held-out query bank (needs GROQ_API_KEY)
python -m analytics_copilot.evals --min-accuracy 0.8   # reports in evals/reports/
python -m analytics_copilot.evals --no-judge --limit 5  # quick run, no judge calls

# Run tests
pytest -v
```

On Databricks the warehouse must already contain the allow-listed tables
(`customers`, `products`, `orders`, `order_items`). Nothing is seeded there, and
the schema metadata the LLM sees is still the hand-curated demo metadata.

### Architecture

```
src/analytics_copilot/
├── schema/
│   ├── metadata.py        # Hand-curated table & column metadata
│   └── retrieval.py       # SchemaRetriever protocol + KeywordSchemaRetriever
├── llm/
│   ├── client.py          # LLMClient protocol (Groq + fake-for-tests)
│   ├── text_to_sql.py     # Structured-output SQL generation
│   └── summarizer.py      # Result summarization in prose
├── sql/
│   ├── validator.py       # Three-layer SQL safety check
│   └── executor.py        # Validator + database executor
├── db/
│   ├── backend.py         # Backend protocol + QueryResult
│   ├── database.py        # DuckDB backend (default)
│   ├── databricks.py      # Databricks SQL Warehouse backend (optional extra)
│   ├── sqlite.py          # Read-only SQLite backend with a query timeout (benchmark)
│   ├── factory.py         # Backend selection (--backend / ANALYTICS_BACKEND)
│   └── schema.py          # Seed-data generator
├── viz.py                 # Chart selection + matplotlib PNG rendering
├── bench/
│   ├── bird.py            # BIRD loader, schema parser, stratified sample
│   ├── cache.py           # Cached, rate-limit-aware LLM client
│   ├── runner.py          # Three configurations, scoring, self-correction loop
│   └── analysis.py        # Bootstrap CIs, paired tests, taxonomy, figure data
├── evals/
│   ├── bank.py            # Query bank loader (pydantic-validated YAML)
│   ├── compare.py         # Order-insensitive, tolerant result-set comparison
│   ├── judge.py           # LLM-as-judge rubric + verdict parsing
│   └── runner.py          # Harness, JSON/Markdown reports, CLI
├── pipeline.py            # AnalyticsCopilot facade (ties it all together)
└── cli.py                 # Command-line entry point

evals/query_bank.yaml      # Versioned held-out questions + gold SQL
evals/bird/                # BIRD response cache, per-question results, error labels

tests/                     # Unit tests, no network calls in CI
```

#### Design notes

- **Trusted boundary at the validator.** The LLM never executes SQL directly. Every SQL string passes through `sql.validator` first, which parses it with sqlglot, rejects anything but SELECT, enforces the table allow-list and injects a row limit. Even prompt injection that successfully manipulates the LLM can't reach the database.
- **`Protocol` everywhere.** `LLMClient`, `SchemaRetriever`, and `Backend` are structurally typed. Tests inject fake implementations and run with zero network calls in well under a second per test.
- **Structured LLM outputs.** Both the SQL generator and the summarizer are constrained to JSON/prose with an explicit shape. Pydantic enforces the contract, and the parser guards against markdown fences.
- **Hand-written schema metadata is intentional.** Auto-introspected schemas miss the business semantics (`unit_price` is "price at time of order, not current") that make text-to-SQL actually work. A production system would pull from a data catalog with these same fields.

## References

- BIRD Team. (2026). *BIRD SQL Mini-Dev, 2026 update* [Data set]. Hugging Face. https://huggingface.co/datasets/birdsql/bird_mini_dev
- Li, J., Hui, B., Qu, G., Yang, J., Li, B., Li, B., Wang, B., Qin, B., Geng, R., Huo, N., et al. (2024). Can LLM already serve as a database interface? A big bench for large-scale database grounded text-to-SQLs. *Advances in Neural Information Processing Systems, 36*.

## License

MIT