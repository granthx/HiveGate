"""`hivegate doctor` — 1-command environment, LLM provider, and secret-hygiene diagnostics.

Never prints or logs raw API keys. Checks:
1. Python & pytest runtime readiness
2. Policy YAML validity
3. .gitignore coverage for .env and .hivegate/
4. Configured LLM providers (Groq, Gemini, Ollama) with optional live latency probes
5. Any unpurged secret backups inside .hivegate/backups/
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from .llm_provider import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_HOST,
    GEMINI_API_URL,
    GROQ_API_URL,
    LLMProviderConfig,
    load_dotenv_if_present,
)
from .policy import DEFAULT_POLICY_PATH, PolicyEngine


async def _probe_openai_compat(url: str, api_key: str, model: str, *, timeout_s: float = 6.0) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 4},
            )
        ms = round((time.perf_counter() - started) * 1000, 1)
        if resp.status_code == 200:
            return {"status": "ok", "http_status": 200, "latency_ms": ms, "model": model}
        detail = resp.text[:120].replace("\n", " ")
        return {"status": "degraded", "http_status": resp.status_code, "latency_ms": ms, "model": model, "detail": detail}
    except Exception as exc:
        ms = round((time.perf_counter() - started) * 1000, 1)
        return {"status": "error", "http_status": 0, "latency_ms": ms, "model": model, "detail": str(exc)[:120]}


async def _probe_ollama(host: str, *, timeout_s: float = 2.0) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.get(f"{host.rstrip('/')}/api/tags")
        ms = round((time.perf_counter() - started) * 1000, 1)
        if resp.status_code == 200:
            models = [m.get("name") for m in (resp.json().get("models") or [])][:4]
            return {"status": "ok", "http_status": 200, "latency_ms": ms, "models": models}
        return {"status": "degraded", "http_status": resp.status_code, "latency_ms": ms}
    except Exception:
        return {"status": "offline", "http_status": 0, "latency_ms": round((time.perf_counter() - started) * 1000, 1)}


def _check_gitignore(root: Path) -> dict[str, Any]:
    gi = root / ".gitignore"
    env_exists = (root / ".env").is_file()
    if not gi.is_file():
        return {"present": False, "ignores_env": False, "ignores_hivegate": False, "env_file_exists": env_exists}
    lines = {ln.strip().rstrip("/") for ln in gi.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.strip().startswith("#")}
    return {
        "present": True,
        "ignores_env": ".env" in lines or "*.env" in lines,
        "ignores_hivegate": ".hivegate" in lines or ".hivegate/*" in lines,
        "env_file_exists": env_exists,
    }


def _check_secret_backups(root: Path) -> list[str]:
    pdir = root / ".hivegate" / "proposals"
    flagged: list[str] = []
    if not pdir.is_dir():
        return flagged
    for d in sorted(pdir.iterdir()):
        mpath = d / "manifest.json"
        if not mpath.is_file():
            continue
        try:
            m = json.loads(mpath.read_text(encoding="utf-8"))
            if m.get("contains_secret_backups") and (root / ".hivegate" / "backups" / m.get("id", "")).is_dir():
                flagged.append(str(m.get("id")))
        except Exception:
            continue
    return flagged


async def run_doctor(cwd: Path | None = None, *, probe_live: bool = True) -> dict[str, Any]:
    """Run full environment, security hygiene, and provider health checks."""
    load_dotenv_if_present()
    root = (cwd or Path.cwd()).resolve()
    cfg = LLMProviderConfig()
    active_prov, _ep, _key, active_model = cfg.resolve_provider()

    checks: list[dict[str, Any]] = []

    # 1. Python & pytest
    py_ok = sys.version_info >= (3, 11)
    checks.append({
        "name": "python",
        "ok": py_ok,
        "detail": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    })
    pytest_found = shutil.which("pytest") is not None
    checks.append({
        "name": "pytest",
        "ok": pytest_found,
        "detail": "available" if pytest_found else "not found on PATH (CombGate requires pytest)",
    })

    # 2. Policy YAML
    policy_ok = True
    policy_detail = ""
    try:
        eng = PolicyEngine.from_file(os.getenv("AGENT_GATEWAY_POLICY") or DEFAULT_POLICY_PATH)
        policy_detail = f"{len(eng.rules)} rules loaded (default={eng.default})"
    except Exception as exc:
        policy_ok = False
        policy_detail = str(exc)
    checks.append({"name": "policy_yaml", "ok": policy_ok, "detail": policy_detail})

    # 3. .gitignore hygiene
    gi = _check_gitignore(root)
    gi_ok = gi["ignores_env"] and gi["ignores_hivegate"]
    gi_msg = (
        ".env & .hivegate/ ignored"
        if gi_ok
        else f"missing .gitignore rules (env_ignored={gi['ignores_env']}, hivegate_ignored={gi['ignores_hivegate']})"
    )
    checks.append({"name": "gitignore_hygiene", "ok": gi_ok, "detail": gi_msg})

    # 4. Unpurged secret backups
    unpurged = _check_secret_backups(root)
    checks.append({
        "name": "secret_backups",
        "ok": len(unpurged) == 0,
        "detail": "none" if not unpurged else f"unpurged backups with secrets: {', '.join(unpurged)} (run `hivegate purge-backups`)",
    })

    # 5. LLM Providers
    providers: dict[str, dict[str, Any]] = {}
    if cfg.groq_api_key:
        if probe_live:
            providers["groq"] = await _probe_openai_compat(GROQ_API_URL, cfg.groq_api_key, cfg.groq_model or DEFAULT_GROQ_MODEL)
        else:
            providers["groq"] = {"status": "configured", "model": cfg.groq_model or DEFAULT_GROQ_MODEL}
    else:
        providers["groq"] = {"status": "unconfigured", "model": DEFAULT_GROQ_MODEL}

    if cfg.gemini_api_key:
        if probe_live:
            providers["gemini"] = await _probe_openai_compat(GEMINI_API_URL, cfg.gemini_api_key, cfg.gemini_model or DEFAULT_GEMINI_MODEL)
        else:
            providers["gemini"] = {"status": "configured", "model": cfg.gemini_model or DEFAULT_GEMINI_MODEL}
    else:
        providers["gemini"] = {"status": "unconfigured", "model": DEFAULT_GEMINI_MODEL}

    if probe_live:
        providers["ollama"] = await _probe_ollama(cfg.ollama_host or DEFAULT_OLLAMA_HOST)
    else:
        providers["ollama"] = {"status": "configured" if cfg.ollama_host else "unconfigured"}

    warnings: list[str] = []
    if not gi_ok and gi["env_file_exists"]:
        warnings.append(".env exists in workspace without full .gitignore protection.")
    if unpurged:
        warnings.append(f"Purge raw secret backups once verified: hivegate purge-backups {unpurged[0]}")
    if providers["gemini"].get("http_status") == 429:
        warnings.append("GEMINI_API_KEY hit HTTP 429 quota limit — rotate key or rely on Groq failover.")
    if providers["groq"].get("http_status") == 401:
        warnings.append("GROQ_API_KEY returned HTTP 401 unauthorized — rotate key in .env.")

    all_ok = all(c["ok"] for c in checks)
    return {
        "ok": all_ok,
        "workspace": str(root),
        "active_provider": active_prov,
        "active_model": active_model,
        "checks": checks,
        "providers": providers,
        "warnings": warnings,
    }


def format_doctor_text(report: dict[str, Any]) -> str:
    lines = [
        f"HiveGate Doctor — workspace: {report['workspace']}",
        f"Active LLM Route : {report['active_provider']} ({report['active_model']})",
        "",
        "System & Hygiene Checks:",
    ]
    for c in report["checks"]:
        mark = "OK  " if c["ok"] else "WARN"
        lines.append(f"  [{mark}] {c['name']:<18} {c['detail']}")
    lines.append("")
    lines.append("LLM Providers:")
    for name, info in report["providers"].items():
        st = info.get("status", "unknown")
        lat = f" ({info['latency_ms']}ms)" if "latency_ms" in info and info["latency_ms"] else ""
        mdl = f" model={info['model']}" if info.get("model") else ""
        http = f" http={info['http_status']}" if info.get("http_status") else ""
        lines.append(f"  • {name:<8} {st:<12}{http}{lat}{mdl}")
    if report["warnings"]:
        lines.append("")
        lines.append("Recommendations:")
        for w in report["warnings"]:
            lines.append(f"  ! {w}")
    return "\n".join(lines)
