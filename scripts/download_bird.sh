#!/usr/bin/env bash
# Download BIRD Mini-Dev (CC BY-SA 4.0) into data/raw/bird (gitignored).
#   - minidev.zip (~801 MB): the 11 SQLite dev databases
#   - mini_dev_sqlite.jsonl: current (2026) annotations, 500 questions, from Hugging Face
#   - sqlite.json: compact baseline schemas, from Hugging Face
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/raw/bird"
HF="https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main"
mkdir -p "$OUT"
cd "$OUT"
[ -f mini_dev_sqlite.jsonl ] || curl -fL -o mini_dev_sqlite.jsonl "$HF/data/mini_dev_sqlite.jsonl"
[ -f sqlite_schemas.json ] || curl -fL -o sqlite_schemas.json "$HF/baseline_inference/schemas/sqlite.json"
if [ ! -d databases ]; then
  [ -f minidev.zip ] || curl -fL -o minidev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip
  mkdir -p _unzip && unzip -q -o minidev.zip -d _unzip
  db_dir="$(dirname "$(find _unzip -name '*.sqlite' | head -1)")"
  mv "$(dirname "$db_dir")" databases
  rm -rf _unzip
fi
echo "BIRD Mini-Dev ready in $OUT"
find "$OUT/databases" -name '*.sqlite' | sort
