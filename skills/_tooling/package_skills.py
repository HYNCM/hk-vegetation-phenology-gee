#!/usr/bin/env python3
"""Package each validated skill into dist/<skill-name>.zip for WorkBuddy / Qoder / Codex distribution."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import yaml

EXCLUDE_PARTS = {"__pycache__", ".DS_Store", ".env"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".npz"}


def _read_meta(skill_dir: Path) -> dict:
    text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    fm = yaml.safe_load(text.split("\n---\n", 1)[0][4:])
    return {
        "name": fm.get("name", skill_dir.name),
        "description": fm.get("description", ""),
        "license": fm.get("license", "MIT"),
        "version": (fm.get("metadata") or {}).get("version", "1.0.0"),
        "category": (fm.get("metadata") or {}).get("category", "general"),
    }


def package_skill(skill_dir: Path, dist_dir: Path) -> dict:
    zip_path = dist_dir / f"{skill_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(skill_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(skill_dir)
            if any(part in EXCLUDE_PARTS for part in rel.parts) or file_path.suffix in EXCLUDE_SUFFIXES:
                continue
            arcname = f"{skill_dir.name}/{rel.as_posix()}"
            zf.write(file_path, arcname=arcname)

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    meta = _read_meta(skill_dir)
    return {
        **meta,
        "zip_file": zip_path.name,
        "bytes": zip_path.stat().st_size,
        "sha256": digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and package Agent Skills into dist/*.zip.")
    parser.add_argument("--skills-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dist-dir", type=Path, default=Path(__file__).resolve().parents[2] / "dist")
    parser.add_argument("--skip-validate", action="store_true", help="Skip running validate_skills.py before packaging.")
    args = parser.parse_args()

    if not args.skip_validate:
        val_script = Path(__file__).resolve().parent / "validate_skills.py"
        proc = subprocess.run([sys.executable, str(val_script), "--skills-root", str(args.skills_root)])
        if proc.returncode != 0:
            print("Validation failed; aborting packaging.", file=sys.stderr)
            return proc.returncode

    args.dist_dir.mkdir(parents=True, exist_ok=True)
    skill_dirs = sorted(
        [d for d in args.skills_root.iterdir() if d.is_dir() and not d.name.startswith((".", "_"))]
    )
    manifest = [package_skill(sdir, args.dist_dir) for sdir in skill_dirs]
    manifest_path = args.dist_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"skills": manifest}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Packaged {len(manifest)} skills into {args.dist_dir} (manifest: {manifest_path.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
