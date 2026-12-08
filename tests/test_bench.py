"""Offline tests for the BIRD benchmark harness: tiny SQLite fixture, scripted LLM replies."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from analytics_copilot.bench.analysis import (
    bootstrap_mean_ci,
    failure_sample,
    paired_bootstrap_diff,
    summarize,
    write_figure_data,
)
from analytics_copilot.bench.bird import (
    BirdExample,
    load_examples,
    parse_schema,
    stratified_sample,
)
from analytics_copilot.bench.cache import CachedLLMClient, CacheMissError
from analytics_copilot.bench.runner import (
    BirdRunner,
    classify_block,
    extract_sql,
    gold_tables,
    matches_with_extra_columns,
    results_equal,
    run_model,
)
from analytics_copilot.db.sqlite import QueryTimeoutError, SQLiteBackend
from analytics_copilot.llm.client import CompletionResult
from analytics_copilot.sql.validator import SQLValidationError, SQLValidator

SCHEMA_TEXT = """CREATE TABLE `team` (
    `team_id` INTEGER, -- unique team id; example: [1, 2]
    `name` TEXT, -- team name; example: ['Lions', 'Tigers']
    PRIMARY KEY (`team_id`)
);

CREATE TABLE `player` (
    `player_id` INTEGER, -- unique player id; example: [10, 11]
    `team_id` INTEGER, -- team of the player; example: [1]
    `goals` INTEGER, -- goals scored this season; example: [3, 0]
    PRIMARY KEY (`player_id`),
    FOREIGN KEY (`team_id`) REFERENCES `team` (`team_id`)
);

CREATE TABLE `stadium` (
    `stadium_id` INTEGER, -- stadium id; example: [7]
    `city` TEXT, -- city of the stadium; example: ['Accra']
    PRIMARY KEY (`stadium_id`)
);

CREATE TABLE `referee` (
    `referee_id` INTEGER, -- referee id; example: [5]
    `country` TEXT, -- referee country; example: ['Ghana']
    PRIMARY KEY (`referee_id`)
);
"""

GOLD = "SELECT t.name FROM team t JOIN player p ON p.team_id = t.team_id WHERE p.goals > 2"


@pytest.fixture()
def sports_db(tmp_path: Path) -> Path:
    path = tmp_path / "sports.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE team (team_id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE player (player_id INTEGER PRIMARY KEY, team_id INTEGER, goals INTEGER);
        CREATE TABLE stadium (stadium_id INTEGER PRIMARY KEY, city TEXT);
        CREATE TABLE referee (referee_id INTEGER PRIMARY KEY, country TEXT);
        INSERT INTO team VALUES (1, 'Lions'), (2, 'Tigers');
        INSERT INTO player VALUES (10, 1, 3), (11, 2, 0), (12, 2, 5);
        """
    )
    con.commit()
    con.close()
    return path


def example(qid: int = 1, db_id: str = "sports", difficulty: str = "simple") -> BirdExample:
    return BirdExample(
        question_id=qid,
        db_id=db_id,
        question="Which team names have a player with more than two goals?",
        evidence="goals refers to player.goals",
        gold_sql=GOLD,
        difficulty=difficulty,
    )


class ScriptedLLM:
    """Returns the queued replies in order and records every prompt."""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []

    def complete(
        self, *, system: str, user: str, temperature: float = 0.0, max_tokens: int = 512
    ) -> CompletionResult:
        self.prompts.append(user)
        text = self._replies.pop(0)
        return CompletionResult(
            text=text,
            prompt_tokens=len(user) // 4,
            completion_tokens=20,
            total_tokens=len(user) // 4 + 20,
            latency_ms=5.0,
            model="scripted",
        )


def sql_reply(sql: str) -> str:
    return json.dumps({"sql": sql})


# ---------------------------------------------------------------- data loading


class TestBirdData:
    def test_parse_schema_tables_columns_and_keys(self) -> None:
        schema = parse_schema("sports", SCHEMA_TEXT)
        assert schema.table_names == ("team", "player", "stadium", "referee")
        player = schema.tables[1]
        assert player.column_names() == ("player_id", "team_id", "goals")
        assert player.foreign_keys == (("team_id", "team.team_id"),)
        assert player.primary_key == "player_id"
        assert schema.tables[0].get_column("name").examples == ("Lions", "Tigers")
        assert "CREATE TABLE `stadium`" not in schema.render(["team", "player"])

    def test_load_examples(self, tmp_path: Path) -> None:
        path = tmp_path / "q.jsonl"
        row = {"question_id": 3, "db_id": "sports", "question": " Q? ", "evidence": None,
               "SQL": "SELECT 1", "difficulty": "moderate"}
        path.write_text(json.dumps(row) + "\n\n", encoding="utf-8")
        (ex,) = load_examples(path)
        assert ex.question == "Q?" and ex.evidence == "" and ex.difficulty == "moderate"

    def test_stratified_sample_is_proportional_and_deterministic(self) -> None:
        pool = [example(i, "a") for i in range(60)] + [example(100 + i, "b") for i in range(40)]
        s1 = stratified_sample(pool, 10, seed=3)
        assert s1 == stratified_sample(pool, 10, seed=3)
        assert sum(e.db_id == "a" for e in s1) == 6
        assert s1 != sorted(s1, key=lambda e: (e.db_id, e.question_id))  # shuffled
        assert len(stratified_sample(pool, 500)) == 100


# ---------------------------------------------------------------- runner pieces


class TestRunnerHelpers:
    def test_extract_sql_variants(self) -> None:
        assert extract_sql('{"sql": "SELECT 1;"}') == "SELECT 1"
        assert extract_sql('```json\n{"sql": "SELECT 2"}\n```') == "SELECT 2"
        assert extract_sql("```sql\nSELECT 3\n```") == "SELECT 3"
        assert extract_sql("WITH a AS (SELECT 1) SELECT * FROM a") is not None
        assert extract_sql("I cannot answer that.") is None

    def test_classify_block_from_real_validator_errors(self) -> None:
        v = SQLValidator(allowed_tables=frozenset({"team"}), default_row_limit=None,
                         dialect="sqlite")
        cases = {
            "SELECT name FROM team UNION SELECT name FROM team": "non_select:union",
            "SELECT * FROM secrets": "disallowed_table",
            "DELETE FROM team": "non_select:delete",
            "SELECT 1": "no_table",
        }
        for sql, code in cases.items():
            with pytest.raises(SQLValidationError) as err:
                v.validate(sql)
            assert classify_block(str(err.value)) == code

    def test_result_comparison(self) -> None:
        assert results_equal([("a",), ("b",)], [("b",), ("a",), ("a",)])
        assert not results_equal([("a", 1)], [("a",)])
        assert matches_with_extra_columns([("Lions", 3)], [(3,)])
        assert not matches_with_extra_columns([(3,)], [(3,)])

    def test_gold_tables_excludes_ctes(self) -> None:
        sql = "WITH x AS (SELECT * FROM player) SELECT * FROM x JOIN team USING (team_id)"
        assert gold_tables(sql) == ["player", "team"]


class TestSQLiteBackend:
    def test_read_only_and_query(self, sports_db: Path) -> None:
        with SQLiteBackend(sports_db) as db:
            assert db.dialect == "sqlite"
            assert db.query("SELECT COUNT(*) FROM player").rows == [(3,)]
            assert set(db.list_columns()) == {"team", "player", "stadium", "referee"}
            with pytest.raises(sqlite3.OperationalError):
                db.query("DELETE FROM player")

    def test_timeout(self, sports_db: Path) -> None:
        slow = (
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
            "SELECT COUNT(*) FROM c"
        )
        with SQLiteBackend(sports_db, timeout_s=0.2) as db, pytest.raises(QueryTimeoutError):
            db.query(slow)


class TestBirdRunner:
    def _run(self, sports_db: Path, config: str, replies: list[str], max_retries: int = 2):
        schema = parse_schema("sports", SCHEMA_TEXT)
        llm = ScriptedLLM(replies)
        runner = BirdRunner(client=llm, model="scripted", top_k=2, max_retries=max_retries)
        with SQLiteBackend(sports_db) as db:
            gold = db.query(GOLD).rows
            rec = runner.run(example(), config, schema, db, gold)
        return rec, llm

    def test_full_schema_correct(self, sports_db: Path) -> None:
        rec, llm = self._run(sports_db, "full_schema", [sql_reply(GOLD)])
        assert rec.correct and rec.llm_calls == 1 and rec.schema_tables == 4
        assert "CREATE TABLE `referee`" in llm.prompts[0]

    def test_retrieved_schema_is_narrower(self, sports_db: Path) -> None:
        rec, llm = self._run(sports_db, "retrieved", [sql_reply(GOLD)])
        assert rec.schema_tables == 2 and set(rec.retrieved_tables) == {"team", "player"}
        assert "CREATE TABLE `referee`" not in llm.prompts[0]
        assert rec.gold_tables == ["player", "team"]

    def test_retrieved_does_not_retry(self, sports_db: Path) -> None:
        rec, _ = self._run(sports_db, "retrieved", [sql_reply("SELECT nope FROM team")])
        assert rec.outcome == "exec_error" and rec.llm_calls == 1

    def test_self_correct_repairs_after_block_and_error(self, sports_db: Path) -> None:
        replies = [
            sql_reply("SELECT * FROM secrets"),
            sql_reply("SELECT nope FROM team"),
            sql_reply(GOLD),
        ]
        rec, llm = self._run(sports_db, "self_correct", replies)
        assert rec.correct and rec.llm_calls == 3
        assert rec.first_outcome == "blocked" and rec.first_block_reason == "disallowed_table"
        assert "disallowed table" in llm.prompts[1] and "no such column" in llm.prompts[2]
        assert rec.prompt_tokens == sum(a.prompt_tokens for a in rec.attempts)

    def test_self_correct_caps_retries(self, sports_db: Path) -> None:
        rec, _ = self._run(sports_db, "self_correct", ["no sql here"] * 5, max_retries=2)
        assert rec.llm_calls == 3 and rec.outcome == "no_sql" and not rec.correct

    def test_self_correct_keeps_wrong_answers(self, sports_db: Path) -> None:
        rec, _ = self._run(sports_db, "self_correct", [sql_reply("SELECT name, 1 FROM team")])
        assert rec.llm_calls == 1 and rec.outcome == "wrong_result"

    def test_run_model_writes_paired_records(self, sports_db: Path, tmp_path: Path) -> None:
        schema = parse_schema("sports", SCHEMA_TEXT)
        llm = ScriptedLLM([sql_reply(GOLD)] * 3)
        out = tmp_path / "res.jsonl"
        recs = run_model(
            runner=BirdRunner(client=llm, model="scripted"),
            examples=[example()],
            schemas={"sports": schema},
            db_paths={"sports": sports_db},
            out_path=out,
        )
        assert [r.config for r in recs] == ["full_schema", "retrieved", "self_correct"]
        assert len(out.read_text(encoding="utf-8").splitlines()) == 3


# ---------------------------------------------------------------- cache


class _RateLimitError(Exception):
    def __init__(self) -> None:
        super().__init__("429")
        self.response = type("R", (), {"headers": {"retry-after": "0"}})()


_RateLimitError.__name__ = "RateLimitError"


class FlakyLLM(ScriptedLLM):
    def __init__(self, replies: list[str], failures: int) -> None:
        super().__init__(replies)
        self.failures = failures

    def complete(self, **kw):  # type: ignore[override]
        if self.failures:
            self.failures -= 1
            raise _RateLimitError()
        return super().complete(**kw)


class TestCache:
    def test_second_call_is_served_from_disk(self, tmp_path: Path) -> None:
        inner = ScriptedLLM(["first"])
        client = CachedLLMClient(model="m/x", cache_dir=tmp_path, inner=inner, log=False)
        a = client.complete(system="s", user="u", max_tokens=10)
        assert not client.last_from_cache and client.api_calls == 1
        b = client.complete(system="s", user="u", max_tokens=10)
        assert client.last_from_cache and b.text == a.text == "first"
        offline = CachedLLMClient(model="m/x", cache_dir=tmp_path, inner=None)
        assert offline.complete(system="s", user="u", max_tokens=10).text == "first"
        with pytest.raises(CacheMissError):
            offline.complete(system="s", user="other", max_tokens=10)

    def test_key_depends_on_reasoning_effort(self, tmp_path: Path) -> None:
        CachedLLMClient(model="m", cache_dir=tmp_path, inner=ScriptedLLM(["x"]),
                        reasoning_effort="low", log=False).complete(system="s", user="u")
        with pytest.raises(CacheMissError):
            CachedLLMClient(model="m", cache_dir=tmp_path, reasoning_effort="high").complete(
                system="s", user="u"
            )

    def test_rate_limit_is_retried(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("analytics_copilot.bench.cache.time.sleep", lambda s: None)
        client = CachedLLMClient(model="m", cache_dir=tmp_path,
                                 inner=FlakyLLM(["ok"], failures=2), log=False)
        assert client.complete(system="s", user="u").text == "ok"


# ---------------------------------------------------------------- analysis


def _records(model: str, pattern: dict[str, list[int]], calls: int = 1) -> list[dict]:
    rows = []
    for config, outcomes in pattern.items():
        for q, ok in enumerate(outcomes):
            rows.append({
                "question_id": q, "db_id": "db" + str(q % 2), "model": model,
                "difficulty": "challenging" if q % 3 else "simple", "config": config,
                "correct": bool(ok), "outcome": "correct" if ok else "wrong_result",
                "extra_columns_match": False, "final_sql": "SELECT 1",
                "first_outcome": "correct" if ok else "blocked",
                "first_block_reason": None if ok else "non_select:union",
                "llm_calls": calls if config == "self_correct" else 1,
                "prompt_tokens": 100, "completion_tokens": 10, "cached_prompt_tokens": 0,
                "latency_ms": 50.0, "schema_tables": 2, "schema_tables_total": 4,
                "gold_rows": 1, "retrieved_tables": ["a", "b"], "gold_tables": ["a"],
            })
    return rows


class TestAnalysis:
    def test_bootstrap_interval_contains_mean(self) -> None:
        mean, lo, hi = bootstrap_mean_ci([1, 0, 1, 1, 0, 1, 0, 1], n_boot=2000)
        assert lo <= mean <= hi and 0 <= lo and hi <= 1

    def test_paired_diff(self) -> None:
        res = paired_bootstrap_diff([0, 0, 0, 1], [1, 1, 0, 1], n_boot=2000)
        assert res["diff"] == pytest.approx(0.5)
        assert res["b_wins"] == 2 and res["a_wins"] == 0 and res["lo"] >= 0
        with pytest.raises(ValueError):
            paired_bootstrap_diff([1], [1, 0])

    def test_summarize_and_figure_data(self, tmp_path: Path) -> None:
        recs = _records("big", {"full_schema": [1, 0, 0, 1, 0, 1],
                                "retrieved": [1, 0, 1, 1, 0, 1],
                                "self_correct": [1, 1, 1, 1, 0, 1]}, calls=2)
        recs += _records("small", {"full_schema": [0] * 6, "retrieved": [0] * 6,
                                   "self_correct": [1, 0, 0, 0, 0, 0]})
        # An unfinished question (only one config) must be ignored.
        recs.append({**recs[0], "question_id": 99})
        labels = [{"model": "big", "question_id": "1", "category": "wrong_join"}]
        out = summarize(recs, labels=labels)
        big = out["models"]["big"]
        assert big["n_questions"] == 6
        assert big["configs"]["self_correct"]["ex"] == pytest.approx(5 / 6)
        assert big["configs"]["self_correct"]["extra_calls_mean"] == pytest.approx(1.0)
        assert big["configs"]["retrieved"]["retrieval_recall_all_gold_tables"] == 1.0
        assert big["paired"]["self_correct_vs_full"]["diff"] == pytest.approx(2 / 6)
        assert big["by_difficulty"]["simple"]["n"] == 2
        assert out["cross_model"]["full_schema"]["n"] == 6
        assert out["error_taxonomy"]["counts"]["wrong_join"] == 1
        split = big["by_retrieval_recall"]
        assert split["all_gold_tables_retrieved"]["n"] == 6
        assert split["gold_table_missed"]["n"] == 0
        # big's self_correct records all used 2 calls: 5 correct, 1 wrong after a block.
        assert {(t["first"], t["final"]): t["count"] for t in big["retry_transitions"]} == {
            ("blocked", "wrong_result"): 1, ("correct", "correct"): 5}
        write_figure_data(out, tmp_path)
        assert (tmp_path / "bird_accuracy.csv").read_text().count("\n") == 7
        assert (tmp_path / "bird_retrieval_split.csv").exists()
        assert (tmp_path / "bird_retries.csv").exists()
        assert len(failure_sample(recs, per_model=2)) == 3  # small has 5 misses, big has 1
