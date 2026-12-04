"""Frontend <-> Backend Runtime Contract Drift Healer.

When a frontend coding agent (Muse, Dots, v0, Bolt) ships a React/Next.js `fetch(...)`
call whose JSON body mismatches the backend API contract (missing required keys like
`currency`, or invalid values like `splits: 0`), HiveGate captures the live 4xx/5xx trace
and heals BOTH sides of the wire:
- Layer 1 Edge Shield: repairs requests immediately in `<50ms`
- Layer 2 Backend Patch: guards the FastAPI/Express route handler
- Layer 2 Frontend Patch: repairs the exact `JSON.stringify({ ... })` call in `.tsx`/`.ts`!
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from gateway.incident_trigger import RuntimeIncident

from .js_ts import JS_TS_EXTENSIONS, _find_matching_brace, check_balanced_delimiters

EXCLUDED_DIRS = {
    ".git",
    ".hivegate",
    ".venv",
    "venv",
    "node_modules",
    ".next",
    "__pycache__",
    "build",
    "dist",
}

_FETCH_CALL_RE = re.compile(r"""\bfetch\s*\(\s*(?P<quote>["'`])(?P<url>[^"'`\r\n]+)(?P=quote)""")
_JSON_STRINGIFY_RE = re.compile(r"""JSON\.stringify\s*\(\s*\{""")


def _url_matches_route(js_url: str, path_template: str) -> bool:
    """Check whether a JS literal or template URL (e.g. `/api/orders/${id}/refund`) matches a route."""
    # Strip protocol/host if present
    clean_url = re.sub(r"^https?://[^/]+", "", js_url).split("?", 1)[0].strip()
    if not clean_url.startswith("/"):
        return False
    # Convert JS ${expr} placeholders into a wildcard segment
    url_parts = [p for p in clean_url.strip("/").split("/") if p]
    tmpl_parts = [p for p in path_template.strip("/").split("/") if p]
    if len(url_parts) != len(tmpl_parts):
        return False
    for up, tp in zip(url_parts, tmpl_parts):
        if "${" in up or (tp.startswith("{") and tp.endswith("}")) or tp.startswith(":"):
            continue
        if up != tp:
            return False
    return True


def patch_frontend_contract_drift(
    project_root: Path,
    incident: RuntimeIncident,
    path_template: str,
    schema_properties: dict[str, dict[str, Any]],
) -> dict[str, tuple[bytes, bytes, list[str]]]:
    """Find frontend fetch() callers for `path_template` and repair missing/invalid JSON body fields.

    Returns `{rel_path: (orig_bytes, patched_bytes, notes)}`.
    """
    if not schema_properties:
        return {}

    patched: dict[str, tuple[bytes, bytes, list[str]]] = {}
    root = project_root.resolve()

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if full.suffix.lower() not in JS_TS_EXTENSIONS:
                continue
            rel = full.relative_to(root).as_posix()
            try:
                orig_bytes = full.read_bytes()
            except OSError:
                continue
            text = orig_bytes.decode("utf-8", "replace")
            new_text = text
            notes: list[str] = []

            # Search every fetch(...) call targeting this route
            matches = list(_FETCH_CALL_RE.finditer(new_text))
            for fm in reversed(matches):
                js_url = fm.group("url")
                if not _url_matches_route(js_url, path_template):
                    continue
                # Inspect up to 600 chars after fetch(url, ...) for JSON.stringify({ ... })
                window_start = fm.end()
                window = new_text[window_start : window_start + 600]
                jm = _JSON_STRINGIFY_RE.search(window)
                if not jm:
                    continue
                obj_open = window_start + jm.end() - 1
                obj_close = _find_matching_brace(new_text, obj_open)
                if obj_close == -1:
                    continue
                obj_body = new_text[obj_open + 1 : obj_close]
                updated_body = obj_body

                for prop_name, prop_spec in schema_properties.items():
                    key_rx = re.compile(rf"""(['"]?{re.escape(prop_name)}['"]?\s*:\s*)([^,}}\r\n]+)""")
                    km = key_rx.search(updated_body)
                    default_val = prop_spec.get("default")
                    min_val = prop_spec.get("minimum")

                    if km is None and default_val is not None:
                        lit = json.dumps(default_val)
                        stripped = updated_body.rstrip()
                        comma = "" if (not stripped or stripped.endswith(",")) else ","
                        updated_body = f"{stripped}{comma} {prop_name}: {lit} "
                        notes.append(f"Added missing contract field `{prop_name}: {lit}` in frontend fetch({path_template})")
                    elif km is not None and min_val is not None and prop_spec.get("x-clamp-minimum"):
                        raw_val = km.group(2).strip()
                        try:
                            num = float(raw_val)
                            if num < float(min_val):
                                rep_lit = str(int(min_val) if float(min_val).is_integer() else min_val)
                                updated_body = (
                                    updated_body[: km.start(2)] + rep_lit + updated_body[km.end(2) :]
                                )
                                notes.append(f"Repaired invalid contract value `{prop_name}: {raw_val} -> {rep_lit}` in frontend fetch")
                        except ValueError:
                            pass

                if updated_body != obj_body:
                    candidate = new_text[: obj_open + 1] + updated_body + new_text[obj_close:]
                    ok, _ = check_balanced_delimiters(candidate)
                    if ok:
                        new_text = candidate

            if new_text != text and notes:
                patched[rel] = (orig_bytes, new_text.encode("utf-8"), notes)

    return patched
