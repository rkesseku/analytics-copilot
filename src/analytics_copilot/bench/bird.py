"""
bench/bird.py

Loading BIRD Mini-Dev: questions, per-database schema text, and the SQLite
files. Also turns BIRD's CREATE TABLE schema text into the copilot's own
`TableInfo` metadata, so the existing keyword retriever can rank tables.

Raw data lives in data/raw/bird (see scripts/download_bird.sh) and is never
committed.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from analytics_copilot.schema.metadata import ColumnInfo, TableInfo

DEFAULT_DATA_DIR = Path("data") / "raw" / "bird"


@dataclass(frozen=True, slots=True)
class BirdExample:
    """One benchmark question."""

    question_id: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str


@dataclass(frozen=True, slots=True)
class DatabaseSchema:
    """Schema of one BIRD database: the raw CREATE TABLE blocks plus parsed metadata."""

    db_id: str
    blocks: dict[str, str]  # table name -> CREATE TABLE text
    tables: tuple[TableInfo, ...]

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(self.blocks)

    def render(self, names: list[str] | tuple[str, ...] | None = None) -> str:
        """CREATE TABLE text for `names` (all tables when None), in schema order."""
        keep = set(self.blocks) if names is None else set(names)
        return "\n\n".join(text for name, text in self.blocks.items() if name in keep)


def load_examples(path: str | Path) -> list[BirdExample]:
    """Read the Mini-Dev SQLite annotations (one JSON object per line)."""
    out: list[BirdExample] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            out.append(
                BirdExample(
                    question_id=int(row["question_id"]),
                    db_id=str(row["db_id"]),
                    question=str(row["question"]).strip(),
                    evidence=str(row.get("evidence") or "").strip(),
                    gold_sql=str(row["SQL"]).strip(),
                    difficulty=str(row.get("difficulty") or "unknown"),
                )
            )
    return out


_TABLE_RE = re.compile(r"CREATE TABLE\s+[`\"]?([^`\"(\s]+)[`\"]?\s*\((.*?)\n\);", re.DOTALL)
_COLUMN_RE = re.compile(r"^\s*`([^`]+)`\s+(\w+)?,?\s*(?:--\s*(.*))?$")
_FK_RE = re.compile(r"FOREIGN KEY \(`([^`]+)`\) REFERENCES `([^`]+)` \(`([^`]+)`\)")
_PK_RE = re.compile(r"PRIMARY KEY \((.*?)\)")


def parse_schema(db_id: str, text: str) -> DatabaseSchema:
    """Split BIRD schema text into table blocks and parse columns into `TableInfo`."""
    blocks: dict[str, str] = {}
    tables: list[TableInfo] = []
    for match in _TABLE_RE.finditer(text):
        name, body = match.group(1), match.group(2)
        blocks[name] = match.group(0)
        columns: list[ColumnInfo] = []
        fks: list[tuple[str, str]] = []
        pk = ""
        for line in body.splitlines():
            fk = _FK_RE.search(line)
            if fk:
                fks.append((fk.group(1), f"{fk.group(2)}.{fk.group(3)}"))
                continue
            pk_match = _PK_RE.search(line)
            if pk_match and line.strip().startswith("PRIMARY KEY"):
                pk = pk_match.group(1).replace("`", "")
                continue
            col = _COLUMN_RE.match(line)
            if col:
                comment = col.group(3) or ""
                desc, _, examples = comment.partition("example:")
                ex_values = tuple(re.findall(r"'([^']*)'|(-?\d+(?:\.\d+)?)", examples))
                columns.append(
                    ColumnInfo(
                        name=col.group(1),
                        sql_type=col.group(2) or "",
                        description=desc.strip(" ;"),
                        examples=tuple(a or b for a, b in ex_values),
                    )
                )
        tables.append(
            TableInfo(
                name=name,
                description=" ".join(c.description for c in columns),
                columns=tuple(columns),
                primary_key=pk,
                foreign_keys=tuple(fks),
            )
        )
    return DatabaseSchema(db_id=db_id, blocks=blocks, tables=tuple(tables))


def load_schemas(path: str | Path) -> dict[str, DatabaseSchema]:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    return {db_id: parse_schema(db_id, text) for db_id, text in raw.items()}


def database_path(data_dir: str | Path, db_id: str) -> Path:
    return Path(data_dir) / "databases" / db_id / f"{db_id}.sqlite"


def stratified_sample(examples: list[BirdExample], n: int, seed: int = 0) -> list[BirdExample]:
    """Draw `n` questions, proportional to each database's share (largest remainder).

    The result is returned in a seeded random order, so if a rate-limited run
    has to stop early, the questions it finished are still a random subset.
    """
    rng = random.Random(seed)
    if n >= len(examples):
        chosen = sorted(examples, key=lambda e: e.question_id)
        rng.shuffle(chosen)
        return chosen
    by_db: dict[str, list[BirdExample]] = defaultdict(list)
    for ex in examples:
        by_db[ex.db_id].append(ex)
    total = len(examples)
    quotas = {db: n * len(rows) / total for db, rows in by_db.items()}
    alloc = {db: int(q) for db, q in quotas.items()}
    leftover = n - sum(alloc.values())
    for db in sorted(quotas, key=lambda d: (-(quotas[d] - alloc[d]), d))[:leftover]:
        alloc[db] += 1
    chosen: list[BirdExample] = []
    for db in sorted(by_db):
        rows = sorted(by_db[db], key=lambda e: e.question_id)
        chosen.extend(rng.sample(rows, alloc[db]))
    rng.shuffle(chosen)
    return chosen
