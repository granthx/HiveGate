"""Deterministic fixers: turn a Finding into exact byte-level edits.

A fixer never writes to disk. Patcher bots collect edits, apply them to an
in-memory copy of the file, and the result lands in the shadow folder only.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any

from .detectors import SourceFile
from .models import Finding


@dataclass
class Edit:
    start: int
    end: int
    text: bytes
    finding_id: str = ""


def _overlaps(a: Edit, b: Edit) -> bool:
    a_zero, b_zero = a.start == a.end, b.start == b.end
    if a_zero and b_zero:
        return False
    if a_zero:
        return b.start < a.start < b.end
    if b_zero:
        return a.start < b.start < a.end
    return a.start < b.end and b.start < a.end


def apply_edits(data: bytes, groups: list[list[Edit]]) -> tuple[bytes, list[int], list[int]]:
    """Apply edit groups atomically (a group is all-or-nothing).

    Returns (new_data, accepted_group_indexes, rejected_group_indexes).
    """
    accepted: list[Edit] = []
    ok: list[int] = []
    rejected: list[int] = []
    for idx, group in enumerate(groups):
        if any(_overlaps(e, a) for e in group for a in accepted):
            rejected.append(idx)
            continue
        accepted.extend(group)
        ok.append(idx)
    ordered = sorted(enumerate(accepted), key=lambda p: (p[1].start, 0 if p[1].start == p[1].end else 1, p[0]))
    out = bytearray()
    cursor = 0
    for _, e in ordered:
        out += data[cursor : e.start]
        out += e.text
        cursor = max(cursor, e.end)
    out += data[cursor:]
    return bytes(out), ok, rejected


def os_import_edit(sf: SourceFile, eol: bytes) -> Edit | None:
    for n in sf.tree.body:  # type: ignore[attr-defined]
        if isinstance(n, ast.Import) and any(a.name == "os" and a.asname is None for a in n.names):
            return None
    body = sf.tree.body  # type: ignore[attr-defined]
    line = 0
    i = 0
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(
        body[0].value.value, str
    ):
        line = body[0].end_lineno
        i = 1
    while i < len(body) and isinstance(body[i], ast.ImportFrom) and body[i].module == "__future__":
        line = body[i].end_lineno
        i += 1
    if line == 0:
        for raw in sf.data.split(b"\n", 2)[:2]:
            if raw.startswith(b"#!") or re.match(rb"#.*coding[:=]", raw):
                line += 1
            else:
                break
    pos = sf.line_starts[line] if line < len(sf.line_starts) else len(sf.data)
    text = b"import os" + eol
    if pos == len(sf.data) and sf.data and not sf.data.endswith(b"\n"):
        text = eol + text
    return Edit(pos, pos, text)


def build_fix(f: Finding, sf: SourceFile, eol: bytes) -> tuple[list[Edit], dict[str, Any]] | None:
    """Return (edits, side-effects) for a fixable finding, or None if no fixer applies."""
    m = f.meta
    if f.detector == "hardcoded-secret":
        s, e = m["span"]
        text = f'os.environ.get("{m["env"]}", "")'.encode()
        return [Edit(s, e, text, f.id)], {"needs_os": True, "env": m["env"]}
    if f.detector == "missing-timeout":
        pos = m["insert_at"]
        return [Edit(pos, pos, m["text"].encode(), f.id)], {}
    if f.detector == "bare-except":
        return [Edit(m["start"], m["end"], b"except Exception:", f.id)], {}
    if f.detector == "debug-true":
        s, e = m["span"]
        return [Edit(s, e, b"False", f.id)], {}
    if f.detector == "unsafe-yaml-load":
        s, e = m["span"]
        return [Edit(s, e, b"yaml.safe_load", f.id)], {}
    if f.detector in ("ssl-verify-false", "jwt-verify-disabled"):
        s, e = m["span"]
        return [Edit(s, e, b"True", f.id)], {}
    if f.detector == "cors-wildcard-credentials":
        s, e = m["span"]
        return [Edit(s, e, b"False", f.id)], {}
    if f.detector == "weak-hash":
        s, e = m["span"]
        return [Edit(s, e, b"hashlib.sha256", f.id)], {}
    if f.detector == "mutable-default-arg":
        ds, de = m["default_span"]
        indent = m["indent"].encode()
        inner = indent + (b"\t" if indent.startswith(b"\t") else b"    ")
        arg = m["arg"].encode()
        guard = (
            indent + b"if " + arg + b" is None:" + eol + inner + arg + b" = " + m["default_src"].encode() + eol
        )
        return [Edit(ds, de, b"None", f.id), Edit(m["insert_at"], m["insert_at"], guard, f.id)], {}
    return None
