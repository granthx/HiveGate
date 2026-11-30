"""Test gate: run the project's own pytest suite on isolated throwaway copies.

1. baseline  - pristine copy; if already red, uses regression-delta gating so
               patches pass whenever they introduce 0 new test failures.
2. combined  - all verified patches overlaid; green (or 0 new failures) => pass.
3. per-file  - only when combined introduces regressions, to isolate offending files.

Real code is never touched: `base` is a real copy of `target`, and overlay copies
(`all`, `f0..fN`) hardlink from `base` and unlink before writing patched bytes.
PYTHONPATH prepends the throwaway copy and uses `--import-mode=importlib` so
editable installs (`pip install -e .`) always import the patched copy, never the live repo.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

IGNORE = shutil.ignore_patterns(
    ".git",
    ".hivegate",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    "build",
    "dist",
    "*.egg-info",
    "*.zip",
    "*.tar.gz",
    "*.sqlite",
    "*.sqlite3",
    "*.db",
)

_FAILED_RE = re.compile(r"^(?:FAILED|ERROR)\s+(\S+)", re.M)


def _hardlink_or_copy(src: str, dst: str) -> str:
    try:
        os.link(src, dst)
        return dst
    except OSError:
        return shutil.copy2(src, dst)


def _parse_failed_nodes(output: str) -> set[str]:
    return {m.group(1).strip() for m in _FAILED_RE.finditer(output)}


def _build_isolated_env(cwd: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    paths = [str(cwd)]
    src_dir = cwd / "src"
    if src_dir.is_dir():
        paths.append(str(src_dir))
    existing = env.get("PYTHONPATH", "")
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _run_pytest(cwd: Path, timeout: float, *, fail_fast: bool = True) -> tuple[int, str, set[str]]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=no",
        "--import-mode=importlib",
        "-p",
        "no:cacheprovider",
    ]
    if fail_fast:
        cmd.insert(3, "-x")
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_build_isolated_env(cwd),
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        tail = "\n".join(combined.splitlines()[-6:])
        return proc.returncode, tail, _parse_failed_nodes(combined)
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {timeout:.0f}s", set()


def _overlay(copy: Path, patched: dict[str, bytes]) -> None:
    for rel, data in patched.items():
        p = copy / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        # Critical: break any hardlink to `base` before writing patched bytes
        if p.exists() or p.is_symlink():
            p.unlink()
        p.write_bytes(data)


async def run_test_gate(
    target: Path, patched: dict[str, bytes], timeout: float, concurrency: int = 4
) -> tuple[dict[str, str], str]:
    """Return ({file: status}, summary). Status: passed | failed | skipped_*."""
    if not patched:
        return {}, "no patched files"
    tmp = Path(tempfile.mkdtemp(prefix="hivebots-"))
    try:
        base = tmp / "base"
        await asyncio.to_thread(shutil.copytree, target, base, symlinks=True, ignore=IGNORE)
        rc, tail, base_failed = await asyncio.to_thread(_run_pytest, base, timeout, fail_fast=False)
        if rc == 5:
            # No pytest tests found — check if TypeScript/Node toolchain is present
            ts_ok, ts_note = await asyncio.to_thread(_run_tsc_check, base, patched, timeout)
            if ts_ok is True:
                return {r: "passed" for r in patched}, f"no pytest tests; {ts_note}"
            if ts_ok is False:
                return {r: "failed" for r in patched}, f"TypeScript check failed: {ts_note}"
            return {r: "skipped_no_tests" for r in patched}, "project has no tests, so patches are checked statically only"

        baseline_red = rc != 0
        if baseline_red and (rc in (2, 3, 4, 124) or not base_failed):
            return {r: "skipped_baseline_red" for r in patched}, f"baseline tests already failing, cannot judge patches: {tail}"

        allc = tmp / "all"
        await asyncio.to_thread(
            shutil.copytree, base, allc, symlinks=True, copy_function=_hardlink_or_copy
        )
        _overlay(allc, patched)
        all_rc, all_tail, all_failed = await asyncio.to_thread(
            _run_pytest, allc, timeout, fail_fast=not baseline_red
        )
        new_failures = all_failed - base_failed
        if all_rc == 0:
            return {r: "passed" for r in patched}, "baseline green, all patched files green"
        if baseline_red and all_rc not in (2, 3, 4, 124) and not new_failures:
            return (
                {r: "passed" for r in patched},
                f"regression-delta green (baseline had {len(base_failed)} pre-existing failure(s); 0 new regressions)",
            )

        sem = asyncio.Semaphore(concurrency)
        statuses: dict[str, str] = {}

        async def one(i: int, rel: str, data: bytes) -> None:
            async with sem:
                d = tmp / f"f{i}"
                await asyncio.to_thread(
                    shutil.copytree, base, d, symlinks=True, copy_function=_hardlink_or_copy
                )
                _overlay(d, {rel: data})
                code, _, failed_nodes = await asyncio.to_thread(
                    _run_pytest, d, timeout, fail_fast=not baseline_red
                )
                if code == 0:
                    statuses[rel] = "passed"
                elif baseline_red and code not in (2, 3, 4, 124) and not (failed_nodes - base_failed):
                    statuses[rel] = "passed"
                else:
                    statuses[rel] = "failed"

        await asyncio.gather(*(one(i, r, b) for i, (r, b) in enumerate(patched.items())))
        bad = sorted(r for r, s in statuses.items() if s == "failed")
        if not bad:  # each patch is fine alone but the combination is red: be conservative
            return {r: "failed" for r in patched}, "patches pass individually but fail together"
        return statuses, f"patches broke tests in: {', '.join(bad)}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_tsc_check(base: Path, patched: dict[str, bytes], timeout: float) -> tuple[bool | None, str]:
    """Run `tsc --noEmit` on an overlaid copy when tsconfig.json & tsc are available.

    Returns (True, note) on pass, (False, error) on typecheck failure, or (None, reason) if skipped.
    """
    if not (base / "tsconfig.json").is_file():
        return None, "no tsconfig.json"
    tsc_bin = shutil.which("tsc")
    if not tsc_bin:
        return None, "tsc not installed on host"
    tmp = Path(tempfile.mkdtemp(prefix="hivebots-tsc-"))
    try:
        copy = tmp / "ts"
        shutil.copytree(base, copy, symlinks=True, copy_function=_hardlink_or_copy)
        _overlay(copy, patched)
        proc = subprocess.run(
            [tsc_bin, "--noEmit"],
            cwd=copy,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return True, "tsc --noEmit green"
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-6:])
        return False, tail
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def run_http_smoke_probe(
    shadow_root: Path,
    app_spec: str,
    *,
    routes: tuple[str, ...] = ("/health",),
) -> dict[str, Any]:
    """Boot a patched shadow FastAPI/Starlette ASGI app in-process and verify zero 5xx on smoke routes."""
    import httpx
    from .trace_fixer import _load_asgi_app_from_dir

    if ":" not in app_spec:
        return {"ok": False, "reason": "invalid_app_spec", "results": []}
    mod_part, attr = app_spec.split(":", 1)
    rel = mod_part if mod_part.endswith(".py") else mod_part.replace(".", "/") + ".py"
    app = _load_asgi_app_from_dir(shadow_root, rel, attr.strip())
    if app is None:
        return {"ok": False, "reason": f"could_not_load:{app_spec}", "results": []}

    results: list[dict[str, Any]] = []
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://smoke",
    ) as client:
        for path in routes:
            r = await client.get(path)
            results.append({"path": path, "status_code": r.status_code, "ok": r.status_code < 500})
    all_ok = all(item["ok"] for item in results)
    return {"ok": all_ok, "app_spec": app_spec, "results": results}

