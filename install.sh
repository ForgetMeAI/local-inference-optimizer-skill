#!/usr/bin/env bash
set -euo pipefail

SKILL_NAME="local-inference-optimizer"
CATEGORY="mlops"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$SCRIPT_DIR/SKILL.md"
HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
DEST_DIR="$HERMES_HOME/skills/$CATEGORY/$SKILL_NAME"
DEST="$DEST_DIR/SKILL.md"

if [[ ! -f "$SRC" ]]; then
  echo "ERROR: SKILL.md not found at $SRC" >&2
  exit 1
fi

mkdir -p "$DEST_DIR"
cp "$SRC" "$DEST"

printf 'Installed %s skill to:\n  %s\n\n' "$SKILL_NAME" "$DEST"
printf 'Use it with:\n  hermes -s %s\n\n' "$SKILL_NAME"
printf 'Or inside Hermes chat:\n  /skill %s\n' "$SKILL_NAME"
