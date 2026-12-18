#!/usr/bin/env python3
"""Validate all Agent Skills under skills/ against agentskills.io & store requirements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import yaml

NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
REL_PATH_RE = re.compile(r"`((?:scripts|references|assets)/[A-Za-z0-9_.\-/]+)`")
FORBIDDEN_NAMES = {".env", ".DS_Store", "__pycache__"}


def _parse_frontmatter(skill_md: Path) -> tuple[dict, str]:
    text = skill_md.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError("SKILL.md must start with YAML frontmatter '---'")
    parts = text.split("\n---\n", 1)
    if len(parts) != 2:
        raise ValueError("SKILL.md missing closing YAML frontmatter '---'")
    fm = yaml.safe_load(parts[0][4:])
    if not isinstance(fm, dict):
        raise ValueError("SKILL.md frontmatter did not parse to a YAML mapping")
    return fm, parts[1]


def validate_skill_dir(skill_dir: Path, run_tests: bool = True) -> list[str]:
    errors: list[str] = []
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return [f"[{skill_dir.name}] Missing SKILL.md"]

    try:
        fm, body = _parse_frontmatter(skill_md)
    except Exception as exc:
        return [f"[{skill_dir.name}] Frontmatter error: {exc}"]

    name = fm.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name) or len(name) > 64:
        errors.append(f"[{skill_dir.name}] Invalid 'name': {name!r}")
    elif name != skill_dir.name:
        errors.append(f"[{skill_dir.name}] 'name' ({name}) must match folder name ({skill_dir.name})")

    desc = fm.get("description")
    if not isinstance(desc, str) or not desc.strip() or len(desc) > 1024:
        errors.append(f"[{skill_dir.name}] Invalid 'description' (len={len(desc) if isinstance(desc, str) else 'N/A'})")

    if not fm.get("license"):
        errors.append(f"[{skill_dir.name}] Missing 'license' in frontmatter")
    if not (skill_dir / "LICENSE").is_file():
        errors.append(f"[{skill_dir.name}] Missing LICENSE file")

    meta = fm.get("metadata")
    if meta is not None:
        if not isinstance(meta, dict) or any(not isinstance(v, str) for v in meta.values()):
            errors.append(f"[{skill_dir.name}] 'metadata' values must all be strings")

    # Verify referenced relative paths exist
    for rel in sorted(set(REL_PATH_RE.findall(body))):
        if not (skill_dir / rel).exists():
            errors.append(f"[{skill_dir.name}] Referenced path missing: {rel}")

    # Check forbidden files and stray project imports
    for p in skill_dir.rglob("*"):
        if p.name in FORBIDDEN_NAMES or p.suffix in {".npz", ".pyc"}:
            errors.append(f"[{skill_dir.name}] Forbidden file present: {p.relative_to(skill_dir)}")
        if p.is_file() and p.suffix == ".py":
            src = p.read_text(encoding="utf-8")
            if "from gee_ts" in src or "import gee_ts" in src:
                errors.append(f"[{skill_dir.name}] Stray gee_ts import in {p.relative_to(skill_dir)}")

    # Run --self-test on all scripts/*.py
    if run_tests:
        scripts_dir = skill_dir / "scripts"
        if scripts_dir.is_dir():
            for script in sorted(scripts_dir.glob("*.py")):
                proc = subprocess.run(
                    [sys.executable, str(script), "--self-test"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if proc.returncode != 0:
                    errors.append(
                        f"[{skill_dir.name}] {script.name} --self-test failed (rc={proc.returncode}): "
                        f"{proc.stderr.strip() or proc.stdout.strip()}"
                    )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate all Agent Skills under skills/.")
    parser.add_argument("--skills-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--skip-self-tests", action="store_true", help="Skip executing script --self-test hooks.")
    args = parser.parse_args()

    skill_dirs = sorted(
        [
            d for d in args.skills_root.iterdir()
            if d.is_dir() and not d.name.startswith((".", "_"))
        ]
    )
    if not skill_dirs:
        print("No skill directories found.", file=sys.stderr)
        return 1

    all_errors: list[str] = []
    results: list[dict] = []
    for sdir in skill_dirs:
        errs = validate_skill_dir(sdir, run_tests=not args.skip_self_tests)
        all_errors.extend(errs)
        results.append({"skill": sdir.name, "status": "PASS" if not errs else "FAIL", "errors": errs})

    print(json.dumps({"validated_skills": len(skill_dirs), "results": results}, indent=2, ensure_ascii=False))
    return 0 if not all_errors else 1


if __name__ == "__main__":
    sys.exit(main())
