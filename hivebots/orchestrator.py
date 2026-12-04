"""Swarm orchestrator: scout -> plan -> patch -> verify -> (test gate) -> proposal.

The only thing written to disk is a pending proposal under <target>/.hivegate/.
"""

from __future__ import annotations

import asyncio
import difflib
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from .bots import (
    LLMBudget,
    LLMComplete,
    ModelScoutBot,
    PatcherBot,
    PlannerBot,
    ScoutBot,
    VerifierBot,
)
from .detectors import SourceFile
from .models import Finding, PatchResult, SWARM_PERSONAS, SwarmBudget, Trace, Verdict, subagent_session_id
from .polyglot import is_polyglot_file, patch_polyglot_file, scan_polyglot_file, verify_polyglot_patch
from .proposals import HIVE_DIR, ProposalStore
from .testgate import run_test_gate

EXCLUDED_DIRS = {
    ".git", HIVE_DIR, ".venv", "venv", "env", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache",
    "build", "dist", ".tox", "site-packages",
}
TEST_DIRS = {"tests", "test", "__tests__"}


def discover(
    target: Path, budget: SwarmBudget, include_tests: bool = False, exclude: frozenset[str] = frozenset()
) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in EXCLUDED_DIRS and d not in exclude and not d.endswith(".egg-info")
            and (include_tests or d not in TEST_DIRS)
        )
        for name in sorted(filenames):
            p = Path(dirpath) / name
            is_py = name.endswith(".py")
            is_poly = is_polyglot_file(p)
            if not is_py and not is_poly:
                continue
            if not include_tests and (
                name.startswith("test_")
                or name.endswith(("_test.py", ".test.ts", ".test.tsx", ".spec.ts", ".spec.tsx", ".test.js", ".spec.js"))
                or name == "conftest.py"
            ):
                continue
            if p.is_symlink():
                continue
            found.append(p)
            if len(found) >= budget.max_files:
                return found
    return found


def _redact_for_review(data: bytes, findings: list[Finding]) -> bytes:
    """Secrets must not be copied into the review diff."""
    spans = sorted(
        (f.meta["span"] for f in findings if f.detector in {"hardcoded-secret", "js-hardcoded-secret"} and "span" in f.meta),
        reverse=True,
    )
    for s, e in spans:
        data = data[:s] + b'"<redacted>"' + data[e:]
    return data


def _unified(rel: str, old: bytes | None, new: bytes) -> str:
    a = [] if old is None else old.decode("utf-8", "replace").splitlines(keepends=True)
    b = new.decode("utf-8", "replace").splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(a, b, "/dev/null" if old is None else f"a/{rel}", f"b/{rel}")
    )


def _env_example(target: Path, names: set[str]) -> bytes | None:
    path = target / ".env.example"
    old = path.read_bytes().decode("utf-8", "replace") if path.is_file() else ""
    missing = sorted(n for n in names if not re.search(rf"^{re.escape(n)}=", old, re.M))
    if not missing:
        return None
    if old and not old.endswith("\n"):
        old += "\n"
    block = "# Added by HiveBots: set these in your real environment (never commit values)\n"
    return (old + block + "".join(f"{n}=\n" for n in missing)).encode()


async def run_swarm(
    target: str | Path,
    *,
    budget: SwarmBudget | None = None,
    llm: LLMComplete | None = None,
    model_detect: bool = False,
    run_tests: bool = True,
    include_tests: bool = False,
    exclude: frozenset[str] = frozenset(),
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    budget = budget or SwarmBudget()
    root = Path(target).resolve()
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    trace = Trace(on_event)
    started = time.monotonic()
    try:
        async with asyncio.timeout(budget.wall_seconds):
            return await _run(root, budget, llm, model_detect, run_tests, include_tests, exclude, trace, started)
    except TimeoutError as exc:
        raise TimeoutError(f"swarm exceeded its {budget.wall_seconds:.0f}s wall budget; nothing was written") from exc


async def _run(
    root: Path,
    budget: SwarmBudget,
    llm: LLMComplete | None,
    model_detect: bool,
    run_tests: bool,
    include_tests: bool,
    exclude: frozenset[str],
    trace: Trace,
    started: float,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(budget.max_concurrency)

    # 1. SCOUT (BuzzScout): one subagent per file (Python AST + Polyglot TS/JS/React/Dockerfile), concurrently
    paths = discover(root, budget, include_tests, exclude)
    polyglot_raw: dict[str, bytes] = {}

    async def scout(i: int, p: Path):
        async with sem:
            if p.suffix == ".py":
                sf, fs = await ScoutBot(subagent_session_id("scout", i), trace).run(root, p, budget)
                return ("py", sf, None, fs)
            rel = p.relative_to(root).as_posix()
            try:
                raw = p.read_bytes()
            except OSError:
                return ("poly", None, rel, [])
            if len(raw) > budget.max_file_bytes:
                return ("poly", None, rel, [])
            fs = scan_polyglot_file(rel, raw)
            if fs:
                trace.emit("scout", subagent_session_id("scout", i), "scanned", file=rel, findings=len(fs))
            return ("poly", raw, rel, fs)

    scanned = await asyncio.gather(*(scout(i, p) for i, p in enumerate(paths)))
    sources: dict[str, SourceFile] = {}
    by_file: dict[str, list[Finding]] = {}
    for kind, obj, rel_hint, fs in scanned:
        if kind == "py" and obj is not None:
            sources[obj.rel] = obj
            if fs:
                by_file[obj.rel] = fs
        elif kind == "poly" and obj is not None and rel_hint is not None:
            polyglot_raw[rel_hint] = obj
            if fs:
                by_file[rel_hint] = fs

    llm_budget = LLMBudget(budget.max_llm_calls)

    # 1b. MODEL-SCOUT (HiveEye): deep LLM-powered backend detection when model_detect=True and llm is provided
    if model_detect and llm is not None and sources:
        async def mscout(i: int, rel: str):
            async with sem:
                bot = ModelScoutBot(subagent_session_id("model-scout", i), trace, llm, llm_budget)
                return rel, await bot.run(sources[rel], by_file.get(rel, []))

        deep_results = await asyncio.gather(*(mscout(i, rel) for i, rel in enumerate(sorted(sources))))
        for rel, deep_fs in deep_results:
            if deep_fs:
                by_file.setdefault(rel, []).extend(deep_fs)

    all_findings = [f for fs in by_file.values() for f in fs]

    # 2. PLAN (CombMind)
    plan = PlannerBot(subagent_session_id("planner", 1), trace).run(all_findings, llm_enabled=llm is not None)

    # 3. PATCH (WaxSmith): one subagent per file that has something to do, concurrently, all in memory
    def has_work(fs: list[Finding]) -> bool:
        return any(f.fixable for f in fs) or (llm is not None and any(not f.fixable for f in fs))

    work = {rel: fs for rel, fs in by_file.items() if has_work(fs)}

    async def patch(i: int, rel: str):
        async with sem:
            if rel in sources:
                return await PatcherBot(subagent_session_id("patcher", i), trace, llm, llm_budget).run(sources[rel], work[rel])
            raw = polyglot_raw[rel]
            new_bytes, applied_ids, env_vars = patch_polyglot_file(rel, raw, work[rel])
            if applied_ids:
                trace.emit("patcher", subagent_session_id("patcher", i), "patched", file=rel, applied=len(applied_ids))
            return PatchResult(rel, new_bytes, applied=applied_ids, env_vars=env_vars)

    patch_results = {r.file: r for r in await asyncio.gather(*(patch(i, rel) for i, rel in enumerate(work)))}
    patch_results = {rel: r for rel, r in patch_results.items() if r.applied}

    # 4. VERIFY (StingGuard): independent subagents re-check every patched file
    async def verify(i: int, rel: str):
        async with sem:
            if rel in sources:
                return await VerifierBot(subagent_session_id("verifier", i), trace).run(sources[rel], patch_results[rel], by_file[rel], budget)
            raw = polyglot_raw[rel]
            ok, reason = verify_polyglot_patch(rel, raw, patch_results[rel].new_data, patch_results[rel].applied)
            trace.emit("verifier", subagent_session_id("verifier", i), "verified" if ok else "rejected", file=rel, reason=reason)
            return Verdict(rel, ok, reason=reason if not ok else "", checks={"polyglot_syntax": "passed" if ok else "failed"})

    verdicts = {v.file: v for v in await asyncio.gather(*(verify(i, rel) for i, rel in enumerate(patch_results)))}
    accepted = {rel: patch_results[rel] for rel, v in verdicts.items() if v.ok}
    rejected_files = {rel: v.reason for rel, v in verdicts.items() if not v.ok}

    # 5. TEST GATE (CombGate): the project's own tests, on throwaway copies
    test_status: dict[str, str] = {}
    test_summary = "tests not run (--no-tests)"
    if run_tests and accepted:
        gate_id = subagent_session_id("test-gate", 1)
        trace.emit("verifier", gate_id, "start", files=len(accepted))
        test_status, test_summary = await run_test_gate(
            root, {rel: r.new_data for rel, r in accepted.items()}, budget.test_timeout
        )
        trace.emit("verifier", gate_id, "done", summary=test_summary)
        for rel, status in test_status.items():
            if status == "failed":
                rejected_files[rel] = "project tests fail with this patch"
                accepted.pop(rel, None)

    # 6. Build the proposal (shadow files + diff + manifest)
    files: dict[str, tuple[bytes | None, bytes]] = {}
    file_meta: dict[str, dict[str, Any]] = {}
    diff_parts: list[str] = []
    for rel, r in sorted(accepted.items()):
        orig_bytes = sources[rel].data if rel in sources else polyglot_raw[rel]
        files[rel] = (orig_bytes, r.new_data)
        file_meta[rel] = {
            "applied": r.applied,
            "llm_applied": r.llm_applied,
            "verification": {**verdicts[rel].checks, "tests": test_status.get(rel, "not_run")},
        }
        diff_parts.append(_unified(rel, _redact_for_review(orig_bytes, by_file[rel]), r.new_data))

    env_names = {n for r in accepted.values() for n in r.env_vars}
    env_bytes = _env_example(root, env_names) if env_names else None
    if env_bytes is not None:
        path = root / ".env.example"
        old = path.read_bytes() if path.is_file() else None
        files[".env.example"] = (old, env_bytes)
        file_meta[".env.example"] = {"applied": [], "llm_applied": [], "verification": {"note": "adds env var names only"}}
        diff_parts.append(_unified(".env.example", old, env_bytes))

    fixed_ids = {fid for r in accepted.values() for fid in r.applied}
    unfixed = []
    reasons = {fid: why for r in patch_results.values() for fid, why in r.skipped}
    for f in all_findings:
        if f.id in fixed_ids:
            continue
        pr = patch_results.get(f.file)
        if f.file in rejected_files and pr is not None and f.id in pr.applied:
            why = f"patch rejected: {rejected_files[f.file]}"
        elif f.id in reasons:
            why = reasons[f.id]
        elif not f.fixable:
            why = "needs human judgement" + (" (LLM patch not produced)" if llm is not None else "")
        else:
            why = "not patched"
        unfixed.append({"finding_id": f.id, "reason": why})

    manifest: dict[str, Any] = {
        "target": str(root),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "swarm": {
            "coordinator": subagent_session_id("orchestrator", "main"),
            "bots": trace.bot_counts(),
            "roster": {
                role: {
                    "persona": SWARM_PERSONAS.get(role, {}).get("name", role),
                    "agent_id": SWARM_PERSONAS.get(role, {}).get("agent_id", role),
                    "count": count,
                }
                for role, count in trace.bot_counts().items()
            },
            "files_scanned": len(sources) + len(polyglot_raw),
            "findings": len(all_findings),
            "fixes_verified": len(fixed_ids),
            "llm_fixes": sum(len(r.llm_applied) for r in accepted.values()),
            "duration_s": round(time.monotonic() - started, 2),
            "tests": test_summary,
            "diff_redacted": True,
        },
        "findings": [f.public() for f in all_findings],
        "plan": plan,
        "files": file_meta,
        "corrected_files": [rel for rel, (old_b, _new_b) in sorted(files.items()) if old_b is not None],
        "generated_files": [rel for rel, (old_b, _new_b) in sorted(files.items()) if old_b is None],
        "rejected_files": rejected_files,
        "unfixed": unfixed,
    }
    pid = None
    if files:
        pid = ProposalStore(root).create(manifest, files, "\n".join(diff_parts), trace.events)
        manifest["id"] = pid
    trace.emit("orchestrator", subagent_session_id("orchestrator", "main"), "done", proposal=pid, findings=len(all_findings), fixes=len(fixed_ids))
    return {"proposal_id": pid, "manifest": manifest}
