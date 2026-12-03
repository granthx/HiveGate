"""Polyglot BuzzScout & WaxSmith for Dockerfile and docker-compose hygiene."""

from __future__ import annotations

import re
from typing import Any

from ..models import Finding


def is_dockerfile(filename: str) -> bool:
    low = filename.lower()
    return low == "dockerfile" or low.startswith("dockerfile.") or low.endswith(".dockerfile")


def is_compose_file(filename: str) -> bool:
    low = filename.lower()
    return low.startswith(("docker-compose", "compose")) and low.endswith((".yml", ".yaml"))


def scan_infra(rel: str, raw_bytes: bytes) -> list[Finding]:
    text = raw_bytes.decode("utf-8", "replace")
    lines = text.splitlines()
    name = rel.rsplit("/", 1)[-1]
    findings: list[Finding] = []

    if is_dockerfile(name):
        has_user = any(re.match(r"^\s*USER\s+\S+", ln, re.I) for ln in lines)
        has_health = any(re.match(r"^\s*HEALTHCHECK\s+", ln, re.I) for ln in lines)
        cmd_line = next(
            (i + 1 for i, ln in enumerate(lines) if re.match(r"^\s*(?:CMD|ENTRYPOINT)\b", ln, re.I)),
            len(lines),
        )
        for i, ln in enumerate(lines, start=1):
            if re.match(r"^\s*FROM\s+\S+:latest\b", ln, re.I):
                findings.append(
                    Finding(
                        "docker-unpinned-latest",
                        "medium",
                        rel,
                        i,
                        "Dockerfile base image uses mutable `:latest` tag",
                        ln.strip(),
                        False,
                        {},
                    )
                )
        if not has_user:
            findings.append(
                Finding(
                    "docker-running-as-root",
                    "medium",
                    rel,
                    cmd_line,
                    "Dockerfile runs container as `root` (missing `USER` directive)",
                    "no USER instruction found",
                    True,
                    {"insert_before_line": cmd_line},
                )
            )
        if not has_health:
            findings.append(
                Finding(
                    "docker-missing-healthcheck",
                    "low",
                    rel,
                    cmd_line,
                    "Dockerfile missing `HEALTHCHECK` instruction",
                    "no HEALTHCHECK instruction found",
                    True,
                    {"insert_before_line": cmd_line},
                )
            )

    elif is_compose_file(name):
        for i, ln in enumerate(lines, start=1):
            if re.search(r"\bDEBUG\s*[:=]\s*(?:true|1|['\"]true['\"])\b", ln, re.I):
                findings.append(
                    Finding(
                        "compose-debug-exposed",
                        "medium",
                        rel,
                        i,
                        "Docker Compose enables `DEBUG=true` in service environment",
                        ln.strip(),
                        True,
                        {"line": i},
                    )
                )

    return findings


def patch_infra(rel: str, raw_bytes: bytes, findings: list[Finding]) -> tuple[bytes, list[str], set[str]]:
    text = raw_bytes.decode("utf-8", "replace")
    eol = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    name = rel.rsplit("/", 1)[-1]
    applied: list[str] = []

    if is_dockerfile(name):
        to_insert: list[str] = []
        insert_idx = len(lines)
        for f in findings:
            if not f.fixable:
                continue
            insert_idx = min(insert_idx, max(0, int(f.meta.get("insert_before_line", len(lines))) - 1))
            if f.detector == "docker-missing-healthcheck":
                to_insert.append(
                    "HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -fsS http://127.0.0.1:8000/health || exit 1"
                )
                applied.append(f.id)
            elif f.detector == "docker-running-as-root":
                to_insert.append("USER 10001:10001")
                applied.append(f.id)
        if to_insert:
            new_lines = lines[:insert_idx] + to_insert + lines[insert_idx:]
            return (eol.join(new_lines) + eol).encode("utf-8"), applied, set()

    elif is_compose_file(name):
        new_lines = list(lines)
        for f in findings:
            if f.detector == "compose-debug-exposed" and f.fixable:
                idx = int(f.meta["line"]) - 1
                if 0 <= idx < len(new_lines):
                    replaced = re.sub(
                        r"(\bDEBUG\s*[:=]\s*)(?:true|1|['\"]true['\"])",
                        r"\1false",
                        new_lines[idx],
                        flags=re.I,
                    )
                    if replaced != new_lines[idx]:
                        new_lines[idx] = replaced
                        applied.append(f.id)
        if applied:
            return (eol.join(new_lines) + eol).encode("utf-8"), applied, set()

    return raw_bytes, [], set()
