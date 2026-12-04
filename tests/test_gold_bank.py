"""Every gold query in the bank must pass the validator and run on the seeded demo DB."""

from __future__ import annotations

from datetime import date

import pytest

from analytics_copilot.db.database import Database
from analytics_copilot.db.schema import create_and_seed
from analytics_copilot.evals.bank import load_bank
from analytics_copilot.sql.validator import SQLValidator

BANK = load_bank()


@pytest.fixture(scope="module")
def seeded_db():
    db = Database()
    db.connect()
    create_and_seed(db.connection, seed=42, today=date.fromisoformat(str(BANK.anchor_date)))
    yield db
    db.close()


def test_all_gold_queries_validate_and_execute(seeded_db) -> None:
    validator = SQLValidator()
    for q in BANK.questions:
        safe = validator.validate(q.gold_sql)
        result = seeded_db.query(safe.sql)
        assert result.columns, q.id
