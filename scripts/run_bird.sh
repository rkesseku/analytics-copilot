#!/usr/bin/env bash
# Long BIRD run: reads GROQ_API_KEY from the environment (or the Windows user
# environment on Git Bash) and logs to evals/bird/run.log. Safe to restart:
# cached responses are replayed for free.
set -uo pipefail
cd "$(dirname "$0")/.."
if [ -z "${GROQ_API_KEY:-}" ] && command -v powershell.exe >/dev/null; then
  GROQ_API_KEY="$(powershell.exe -NoProfile -Command "[Environment]::GetEnvironmentVariable('GROQ_API_KEY','User')" | tr -d '\r\n')"
  export GROQ_API_KEY
fi
PY="${PYTHON:-python}"
exec $PY -u -m analytics_copilot.bench run "$@" >> evals/bird/run.log 2>&1
