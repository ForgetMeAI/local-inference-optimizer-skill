#!/usr/bin/env python3
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[1]
skill = root / "SKILL.md"
text = skill.read_text(encoding="utf-8")

errors = []
if not text.startswith("---\n"):
    errors.append("SKILL.md must start with YAML frontmatter")
parts = text.split("---", 2)
if len(parts) < 3:
    errors.append("SKILL.md frontmatter must be closed with ---")
else:
    fm, body = parts[1], parts[2]
    required = {
        "name": "local-inference-optimizer",
        "description": None,
        "version": None,
        "license": None,
    }
    for key, expected in required.items():
        m = re.search(rf"^{re.escape(key)}:\s*(.+)$", fm, re.M)
        if not m:
            errors.append(f"missing frontmatter key: {key}")
        elif expected and m.group(1).strip().strip('"\'') != expected:
            errors.append(f"frontmatter {key} must be {expected!r}")
    for needle in [
        "# Local Inference Optimizer",
        "## Engine decision matrix",
        "## Project setup with uv + venv",
        "## Smoke test",
        "## Final answer format",
    ]:
        if needle not in body:
            errors.append(f"missing required section: {needle}")

if text.count("```") % 2:
    errors.append("unbalanced fenced code blocks")

if errors:
    print("Skill validation failed:", file=sys.stderr)
    for e in errors:
        print(f"- {e}", file=sys.stderr)
    sys.exit(1)

print("OK local-inference-optimizer skill is valid")
