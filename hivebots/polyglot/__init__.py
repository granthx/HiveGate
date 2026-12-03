"""Polyglot package entry point for HiveBots (TS/JS/React/Next.js + Dockerfile + Contract Drift)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..models import Finding
from .infra import is_compose_file, is_dockerfile, patch_infra, scan_infra
from .js_ts import JS_TS_EXTENSIONS, check_balanced_delimiters, patch_js_ts, scan_js_ts


def is_polyglot_file(path: Path) -> bool:
    return path.suffix.lower() in JS_TS_EXTENSIONS or is_dockerfile(path.name) or is_compose_file(path.name)


def scan_polyglot_file(rel: str, raw_bytes: bytes) -> list[Finding]:
    name = rel.rsplit("/", 1)[-1]
    if Path(name).suffix.lower() in JS_TS_EXTENSIONS:
        return scan_js_ts(rel, raw_bytes)
    if is_dockerfile(name) or is_compose_file(name):
        return scan_infra(rel, raw_bytes)
    return []


def patch_polyglot_file(rel: str, raw_bytes: bytes, findings: list[Finding]) -> tuple[bytes, list[str], set[str]]:
    name = rel.rsplit("/", 1)[-1]
    if Path(name).suffix.lower() in JS_TS_EXTENSIONS:
        return patch_js_ts(rel, raw_bytes, findings)
    if is_dockerfile(name) or is_compose_file(name):
        return patch_infra(rel, raw_bytes, findings)
    return raw_bytes, [], set()


def verify_polyglot_patch(rel: str, orig_bytes: bytes, new_bytes: bytes, applied_ids: list[str]) -> tuple[bool, str]:
    name = rel.rsplit("/", 1)[-1]
    if Path(name).suffix.lower() in JS_TS_EXTENSIONS:
        ok, reason = check_balanced_delimiters(new_bytes.decode("utf-8", "replace"))
        if not ok:
            return False, f"JS/TS syntax check failed: {reason}"
    remaining = {f.id for f in scan_polyglot_file(rel, new_bytes)}
    still_present = [fid for fid in applied_ids if fid in remaining]
    if still_present:
        return False, f"finding(s) still present after polyglot patch: {', '.join(still_present)}"
    return True, "ok"
