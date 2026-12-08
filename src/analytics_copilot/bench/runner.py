"""
bench/runner.py

Run the copilot's generate -> validate -> execute loop over BIRD Mini-Dev in
three configurations and record one row per (question, configuration):

  full_schema  every table of the database in the prompt
  retrieved    the top-k tables from the copilot's keyword retriever
  self_correct retrieved schema, and when the validator rejects the SQL or it
               fails to execute, the error goes back to the model for another
               try (at most `max_retries` extra calls)

Execution accuracy follows BIRD's definition: the predicted and gold result
sets are equal as sets of rows. The validator is the production one, with the
table allow-list set to the database's tables. The automatic LIMIT is turned
off here because it would truncate answers longer than the limit.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from textwrap import dedent
from typing import Any

import sqlglot
from sqlglot import exp

from analytics_copilot.bench.bird import BirdExample, DatabaseSchema
from analytics_copilot.db.sqlite import QueryTimeoutError, SQLiteBackend
from analytics_copilot.llm.client import LLMClient
from analytics_copilot.schema.retrieval import KeywordSchemaRetriever
from analytics_copilot.sql.validator import SQLValidationError, SQLValidator

CONFIGS: tuple[str, ...] = ("full_schema", "retrieved", "self_correct")
MAX_TOKENS = 4096  # reasoning models spend part of this budget on hidden reasoning
RETRYABLE = frozenset({"blocked", "exec_error", "timeout", "no_sql"})

SYSTEM_PROMPT = dedent("""
    You are an expert SQL analyst working on a SQLite database. Convert the
    question into one correct, read-only SQLite query.

    Rules:
      1. Use only the tables and columns in the SCHEMA.
      2. Write exactly one SELECT statement (a WITH clause is fine). No comments.
      3. Quote identifiers that contain spaces or symbols with backticks.
      4. Return only the columns the question asks for, in the order it asks.
      5. Treat the EVIDENCE as definitions and hints for this database.

    Respond with JSON only, no markdown: {"sql": "<one SQLite query, no trailing semicolon>"}
""").strip()

RETRY_TEMPLATE = dedent("""
    {base}

    YOUR PREVIOUS QUERY:
    {sql}

    IT FAILED WITH THIS ERROR:
    {error}

    Write a corrected query. Respond with JSON only: {{"sql": "<corrected query>"}}
""").strip()


def build_user_prompt(schema_text: str, ex: BirdExample) -> str:
    # Schema first: questions on the same database then share a long prompt prefix.
    evidence = ex.evidence or "(none)"
    return f"SCHEMA:\n{schema_text}\n\nEVIDENCE:\n{evidence}\n\nQUESTION:\n{ex.question}"


_FENCE_RE = re.compile(r"```(?:sql|json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SQL_START = re.compile(r"(?is)\s*(select|with)\b")


def extract_sql(text: str) -> str | None:
    """Pull the SQL out of a model response (JSON object, fenced block or bare SQL)."""
    cleaned = text.strip()
    fenced = _FENCE_RE.search(cleaned)
    candidates = [cleaned] + ([fenced.group(1).strip()] if fenced else [])
    for cand in candidates:
        start, end = cand.find("{"), cand.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(cand[start : end + 1])
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict) and isinstance(data.get("sql"), str):
                sql = data["sql"].strip().rstrip(";").strip()
                return sql or None
    if fenced and _SQL_START.match(fenced.group(1)):
        return fenced.group(1).strip().rstrip(";").strip()
    if _SQL_START.match(cleaned):
        return cleaned.rstrip(";").strip()
    return None


def gold_tables(sql: str) -> list[str]:
    """Base tables a query reads (CTE names excluded), lower-cased and sorted."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return []
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    return sorted({t.name.lower() for t in tree.find_all(exp.Table)} - ctes)


def classify_block(message: str) -> str:
    """Map a validator error message onto a short reason code."""
    if message.startswith("Failed to parse") or "did not parse" in message:
        return "parse_error"
    if message.startswith("Only SELECT"):
        kind = message.rsplit("got ", 1)[-1].rstrip(".").lower()
        return f"non_select:{kind}"
    if message.startswith("Mutation"):
        return "mutation"
    if message.startswith("Reference to disallowed table"):
        return "disallowed_table"
    if message.startswith("Query does not reference"):
        return "no_table"
    if message.startswith("Empty SQL"):
        return "empty"
    return "other"


def results_equal(pred: list[tuple[Any, ...]], gold: list[tuple[Any, ...]]) -> bool:
    """BIRD execution accuracy: equal as sets of rows."""
    return set(map(tuple, pred)) == set(map(tuple, gold))


def matches_with_extra_columns(
    pred: list[tuple[Any, ...]], gold: list[tuple[Any, ...]], max_width: int = 8
) -> bool:
    """True when some subset of the predicted columns, in order, reproduces the gold set.

    This is a secondary, lenient check used only to measure how many misses come
    from returning extra columns. It never changes the headline accuracy.
    """
    if not pred or not gold:
        return False
    p_width, g_width = len(pred[0]), len(gold[0])
    if p_width <= g_width or p_width > max_width:
        return False
    gold_set = set(map(tuple, gold))
    return any(
        {tuple(row[i] for i in cols) for row in pred} == gold_set
        for cols in combinations(range(p_width), g_width)
    )


@dataclass(slots=True)
class Attempt:
    sql: str | None
    outcome: str  # correct | wrong_result | blocked | exec_error | timeout | no_sql
    detail: str = ""
    extra_columns_match: bool = False
    from_cache: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    latency_ms: float = 0.0


@dataclass(slots=True)
class CaseRecord:
    question_id: int
    db_id: str
    difficulty: str
    model: str
    config: str
    correct: bool
    outcome: str
    extra_columns_match: bool
    final_sql: str | None
    first_outcome: str
    first_block_reason: str | None
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int
    latency_ms: float
    schema_tables: int
    schema_tables_total: int
    gold_rows: int
    retrieved_tables: list[str] = field(default_factory=list)
    gold_tables: list[str] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, default=str)


class BirdRunner:
    """Answers one question under one configuration."""

    def __init__(
        self,
        *,
        client: LLMClient,
        model: str,
        top_k: int = 3,
        max_retries: int = 2,
    ) -> None:
        self._client = client
        self._model = model
        self._top_k = top_k
        self._max_retries = max_retries

    def schema_for(self, config: str, ex: BirdExample, schema: DatabaseSchema) -> list[str]:
        if config == "full_schema":
            return list(schema.table_names)
        retriever = KeywordSchemaRetriever(schema.tables)
        query = f"{ex.question} {ex.evidence}"
        result = retriever.retrieve(query, top_k=min(self._top_k, len(schema.tables)))
        return [t.name for t in result.tables]

    def _attempt(
        self,
        user: str,
        db: SQLiteBackend,
        validator: SQLValidator,
        gold: list[tuple[Any, ...]],
    ) -> Attempt:
        completion = self._client.complete(
            system=SYSTEM_PROMPT, user=user, temperature=0.0, max_tokens=MAX_TOKENS
        )
        att = Attempt(
            sql=extract_sql(completion.text),
            outcome="no_sql",
            from_cache=bool(getattr(self._client, "last_from_cache", False)),
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cached_prompt_tokens=completion.cached_prompt_tokens,
            latency_ms=completion.latency_ms,
        )
        if att.sql is None:
            att.detail = "Response contained no SQL (possibly truncated)."
            return att
        try:
            safe_sql = validator.validate(att.sql).sql
        except SQLValidationError as exc:
            att.outcome, att.detail = "blocked", str(exc)
            return att
        try:
            rows = db.query(safe_sql).rows
        except QueryTimeoutError as exc:
            att.outcome, att.detail = "timeout", str(exc)
            return att
        except Exception as exc:  # noqa: BLE001 - any engine error is an execution failure
            att.outcome, att.detail = "exec_error", f"{type(exc).__name__}: {exc}"
            return att
        if results_equal(rows, gold):
            att.outcome = "correct"
        else:
            att.outcome = "wrong_result"
            att.extra_columns_match = matches_with_extra_columns(rows, gold)
        return att

    def run(
        self,
        ex: BirdExample,
        config: str,
        schema: DatabaseSchema,
        db: SQLiteBackend,
        gold: list[tuple[Any, ...]],
    ) -> CaseRecord:
        names = self.schema_for(config, ex, schema)
        validator = SQLValidator(
            allowed_tables=frozenset(schema.table_names),
            default_row_limit=None,
            dialect="sqlite",
        )
        base = build_user_prompt(schema.render(names), ex)
        attempts = [self._attempt(base, db, validator, gold)]
        if config == "self_correct":
            while attempts[-1].outcome in RETRYABLE and len(attempts) <= self._max_retries:
                prev = attempts[-1]
                user = RETRY_TEMPLATE.format(
                    base=base, sql=prev.sql or "(no SQL found)", error=prev.detail
                )
                attempts.append(self._attempt(user, db, validator, gold))
        first, last = attempts[0], attempts[-1]
        return CaseRecord(
            question_id=ex.question_id,
            db_id=ex.db_id,
            difficulty=ex.difficulty,
            model=self._model,
            config=config,
            correct=last.outcome == "correct",
            outcome=last.outcome,
            extra_columns_match=last.extra_columns_match,
            final_sql=last.sql,
            first_outcome=first.outcome,
            first_block_reason=classify_block(first.detail) if first.outcome == "blocked" else None,
            llm_calls=len(attempts),
            prompt_tokens=sum(a.prompt_tokens for a in attempts),
            completion_tokens=sum(a.completion_tokens for a in attempts),
            cached_prompt_tokens=sum(a.cached_prompt_tokens for a in attempts),
            latency_ms=round(sum(a.latency_ms for a in attempts), 1),
            schema_tables=len(names),
            schema_tables_total=len(schema.table_names),
            gold_rows=len(gold),
            retrieved_tables=names,
            gold_tables=gold_tables(ex.gold_sql),
            attempts=attempts,
        )


def run_model(
    *,
    runner: BirdRunner,
    examples: list[BirdExample],
    schemas: dict[str, DatabaseSchema],
    db_paths: dict[str, Path],
    out_path: Path,
    configs: tuple[str, ...] = CONFIGS,
    log: Callable[[str], None] | None = None,
) -> list[CaseRecord]:
    """Run every example under every config, writing one JSON line per record.

    Questions run one at a time with all configs together, so a partial run
    still has paired results. The output file is rewritten from scratch on each
    call; cached responses make the replay free.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[CaseRecord] = []
    backends: dict[str, SQLiteBackend] = {}
    gold_rows: dict[int, list[tuple[Any, ...]]] = {}
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            for i, ex in enumerate(examples, 1):
                if ex.db_id not in backends:
                    backends[ex.db_id] = SQLiteBackend(db_paths[ex.db_id], timeout_s=30.0)
                    backends[ex.db_id].connect()
                db = backends[ex.db_id]
                if ex.question_id not in gold_rows:
                    with SQLiteBackend(db_paths[ex.db_id], timeout_s=300.0) as gold_db:
                        gold_rows[ex.question_id] = gold_db.query(ex.gold_sql).rows
                gold = gold_rows[ex.question_id]
                for config in configs:
                    rec = runner.run(ex, config, schemas[ex.db_id], db, gold)
                    records.append(rec)
                    fh.write(rec.to_json() + "\n")
                    fh.flush()
                if log is not None:
                    tally = " ".join(
                        f"{c}={sum(r.correct for r in records if r.config == c)}" for c in configs
                    )
                    log(f"{i}/{len(examples)} q{ex.question_id} ({ex.db_id}) correct: {tally}")
    finally:
        for b in backends.values():
            b.close()
    return records
