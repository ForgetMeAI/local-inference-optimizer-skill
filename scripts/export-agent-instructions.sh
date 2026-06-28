#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILL="$ROOT/SKILL.md"

if [[ ! -f "$SKILL" ]]; then
  echo "ERROR: SKILL.md not found" >&2
  exit 1
fi

cat > "$ROOT/AGENTS.md" <<'HEADER'
# Agent Instructions: Local Inference Optimizer

Follow the embedded skill below whenever the user asks to choose, set up, or tune local/production LLM inference.

HEADER
cat "$SKILL" >> "$ROOT/AGENTS.md"

cat > "$ROOT/CLAUDE.md" <<'HEADER'
# Claude Code Instructions: Local Inference Optimizer

Follow the embedded skill below whenever the user asks to choose, set up, or tune local/production LLM inference.

HEADER
cat "$SKILL" >> "$ROOT/CLAUDE.md"

printf 'Generated:\n  %s\n  %s\n' "$ROOT/AGENTS.md" "$ROOT/CLAUDE.md"
