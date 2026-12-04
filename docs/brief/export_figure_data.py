"""Write the data behind the brief figures to docs/brief/data/*.csv.

The figures themselves are drawn in R (docs/brief/make_figures.R). This script only runs the
package code that R cannot run: the query bank loader, the seeded DuckDB demo database,
viz.choose_chart and SQLValidator. Run from the repo root:

    python docs/brief/export_figure_data.py
    Rscript docs/brief/make_figures.R
"""

import csv
from collections import Counter
from datetime import date
from pathlib import Path

from analytics_copilot.db.database import Database
from analytics_copilot.db.schema import create_and_seed
from analytics_copilot.evals.bank import load_bank
from analytics_copilot.sql.validator import SQLValidationError, SQLValidator
from analytics_copilot.viz import choose_chart

OUT = Path("docs/brief/data")
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# Query bank composition
bank = load_bank()
cats = Counter(q.category for q in bank.questions)
write("bank_composition.csv", ["category", "questions", "bank_version", "bank_size"],
      [(k, n, bank.version, len(bank.questions)) for k, n in cats.most_common()])

# Gold-query results on the seeded demo database, with the chart viz.py picks for them
db = Database()
db.connect()
create_and_seed(db.connection, seed=42, today=date.fromisoformat(str(bank.anchor_date)))
by_id = {q.id: q for q in bank.questions}
for qid, name in [("monthly-revenue-2025", "viz_line.csv"), ("top-categories-revenue", "viz_bar.csv")]:
    q = by_id[qid]
    r = db.query(q.gold_sql)
    spec = choose_chart(r.columns, r.rows)
    x, y = spec.x_index, spec.y_indexes[0]
    write(name, ["x", "y", "chart_kind", "x_name", "y_name", "question"],
          [(row[x], float(row[y]), spec.kind, r.columns[x], r.columns[y], q.question)
           for row in r.rows])

# Validator outcomes on fixed inputs
cases = ["SELECT category, COUNT(*) FROM products GROUP BY category",
         "DROP TABLE orders", "DELETE FROM orders WHERE 1=1",
         "UPDATE orders SET status='x'", "SELECT * FROM secrets",
         "SELECT * FROM pg_catalog.pg_user", "SELECT 1",
         "SELECT * FROM customers; DROP TABLE customers",
         "WITH tables AS (SELECT 1) SELECT * FROM information_schema.tables"]
v = SQLValidator()
rows = []
for s in cases:
    try:
        res = v.validate(s)
        rows.append((s, "allowed", "ALLOWED (LIMIT 1000 added)" if res.row_limit_added else "ALLOWED"))
    except SQLValidationError as e:
        m = str(e).split(".")[0]
        m = m.replace("Only SELECT statements are allowed; got", "not a SELECT, got")
        m = m.replace("Reference to disallowed table:", "disallowed table")
        rows.append((s, "blocked", "BLOCKED: " + m[:48]))
write("validator.csv", ["sql", "outcome", "message"], rows)
print("wrote", sorted(p.name for p in OUT.glob("*.csv")))
