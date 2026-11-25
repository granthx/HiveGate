"""CLI for HiveGate: Hidden-Agent Discovery (`inspect`), Policy Diff (`replay`), and CI Tests (`test`).

Usage:
    python -m gateway.cli inspect --mock -- python examples/hidden_swarm.py
    python -m gateway.cli inspect --serve --port 8010
    python -m gateway.cli test [traces/]
    python -m gateway.cli replay <trace.jsonl> [--policy <policy.yaml>]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import Request
from fastapi.responses import JSONResponse

from gateway.config import GatewayConfig
from gateway.main import create_app as create_gateway_app
from gateway.models import UpstreamTarget
from gateway.recorder import load_jsonl
from gateway.replay import diff_traces, export_regression_test, replay_trace, run_regression_test


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_inspect_app(port: int, trace_dir: str | None = None) -> Any:
    """Create a local HiveGate gateway app with default LLM proxy targets + offline mock LLM."""
    cfg = GatewayConfig(
        admission_initial=8,
        admission_maximum=32,
        admission_queue_limit=500,
    )
    gw_app = create_gateway_app(config=cfg)
    rt = gw_app.state.runtime
    if trace_dir:
        rt.recorder.trace_dir = Path(trace_dir)

    # Built-in offline mock LLM endpoint for zero-key testing (`--mock`)
    @gw_app.post("/_mock_llm/chat/completions")
    async def mock_llm_completions(request: Request) -> JSONResponse:
        body = await request.json()
        tools = body.get("tools") or []
        tool_name = None
        if tools and isinstance(tools[0], dict):
            fn = tools[0].get("function") or tools[0]
            if isinstance(fn, dict):
                tool_name = fn.get("name")
        msg: dict[str, Any] = {"role": "assistant", "content": "ok"}
        if tool_name:
            msg["tool_calls"] = [
                {
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": "{}"},
                }
            ]
        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "model": body.get("model", "gemini-2.5-flash"),
                "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_name else "stop"}],
                "usage": {"prompt_tokens": 42, "completion_tokens": 18, "total_tokens": 60},
            }
        )

    for tgt in (
        UpstreamTarget(target_id="mock-llm", base_url=f"http://127.0.0.1:{port}/_mock_llm", allowed_methods=["GET", "POST"], timeout_seconds=10.0),
        UpstreamTarget(target_id="openai", base_url="https://api.openai.com/v1", allowed_methods=["GET", "POST"], timeout_seconds=30.0),
        UpstreamTarget(target_id="gemini", base_url="https://generativelanguage.googleapis.com/v1beta/openai", allowed_methods=["GET", "POST"], timeout_seconds=30.0),
        UpstreamTarget(target_id="gemini-native", base_url="https://generativelanguage.googleapis.com/v1beta", allowed_methods=["GET", "POST"], timeout_seconds=30.0),
        UpstreamTarget(target_id="groq", base_url="https://api.groq.com/openai/v1", allowed_methods=["GET", "POST"], timeout_seconds=30.0),
        UpstreamTarget(target_id="anthropic", base_url="https://api.anthropic.com/v1", allowed_methods=["GET", "POST"], timeout_seconds=30.0),
        UpstreamTarget(target_id="ollama", base_url=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/") + "/v1", allowed_methods=["GET", "POST"], timeout_seconds=30.0),
    ):
        rt.register_target(tgt)

    return gw_app


def _run_inspect_cli(args: argparse.Namespace) -> int:
    if args.serve:
        port = args.port or 8010
        print(f"[hivegate] Starting local HiveGate Proxy & Dashboard on http://127.0.0.1:{port}")
        print("[hivegate] Point any local agent app (OpenCode, LangGraph, CrewAI, etc.) at HiveGate to unmask hidden agents:")
        print(f"  OPENAI_BASE_URL=http://127.0.0.1:{port}/v1/proxy/openai")
        print(f"  GEMINI_API_BASE=http://127.0.0.1:{port}/v1/proxy/gemini")
        print(f"  GROQ_API_BASE=http://127.0.0.1:{port}/v1/proxy/groq")
        print(f"  ANTHROPIC_BASE_URL=http://127.0.0.1:{port}/v1/proxy/anthropic")
        print(f"  OLLAMA_BASE_URL=http://127.0.0.1:{port}/v1/proxy/ollama")
        try:
            from hivegate_ui.server import create_projects_app  # type: ignore
        except ImportError:
            repo_root = Path(__file__).resolve().parent.parent
            tp_dir = str(repo_root / "test project")
            if tp_dir not in sys.path:
                sys.path.insert(0, tp_dir)
            from server import create_projects_app  # type: ignore

        uvicorn.run(create_projects_app(), host="127.0.0.1", port=port)
        return 0

    cmd = list(args.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    use_mock = bool(args.mock)
    if args.demo:
        use_mock = True
        cmd = [sys.executable, "-m", "gateway.demo_hidden_swarm"]
    if not cmd:
        print("[hivegate] Provide a command to wrap (e.g. `hivegate inspect --demo` or `hivegate inspect --target gemini -- opencode`) or pass `--serve`.")
        return 1

    port = args.port or _pick_free_port()
    gw_app = _build_inspect_app(port, trace_dir=args.trace_dir)
    rt = gw_app.state.runtime
    trace_id = f"inspect-{uuid.uuid4().hex[:8]}"
    rt.recorder.start(trace_id=trace_id, meta={"command": cmd, "mode": "inspect"})

    uv_config = uvicorn.Config(gw_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for local proxy to be ready
    base = f"http://127.0.0.1:{port}"
    ready = False
    for _ in range(50):
        try:
            r = httpx.get(f"{base}/health", timeout=0.5)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.05)

    if not ready:
        print("[hivegate] Error: local proxy failed to start.")
        server.should_exit = True
        return 1

    target_slug = "mock-llm" if use_mock else args.target
    proxy_url = f"{base}/v1/proxy/{target_slug}"

    child_env = os.environ.copy()
    child_env["OPENAI_BASE_URL"] = proxy_url
    child_env["GEMINI_API_BASE"] = f"{base}/v1/proxy/{'mock-llm' if use_mock else 'gemini'}"
    child_env["GROQ_API_BASE"] = f"{base}/v1/proxy/{'mock-llm' if use_mock else 'groq'}"
    child_env["ANTHROPIC_BASE_URL"] = f"{base}/v1/proxy/{'mock-llm' if use_mock else 'anthropic'}"
    child_env["HIVEGATE_PROXY_URL"] = proxy_url

    print(f"[hivegate] Local proxy active at {proxy_url} (recording trace: {trace_id})")
    proc = subprocess.run(cmd, env=child_env)

    stop_info = rt.recorder.stop(outcome={"exit_code": proc.returncode})
    summary = rt.discovery.summary()
    server.should_exit = True
    thread.join(timeout=2.0)

    print(f"\n[hivegate] Hidden-Agent Discovery Report ({summary['total_hidden_agents']} agent(s), {summary['total_calls_observed']} call(s)):")
    for a in summary["agents"]:
        tools_str = ", ".join(a["declared_tools"]) or "-"
        emitted_str = ", ".join(f"{k}×{v}" for k, v in a["emitted_tool_calls"].items()) or "-"
        flags_str = ", ".join(a["risk_flags"]) or "none"
        print(
            f"  • {a['fingerprint_id']} | Role: {a['role']} | Calls: {a['call_count']} (peak {a['peak_concurrency']}×) "
            f"| Tools: [{tools_str}] | Emitted: [{emitted_str}] | Flags: [{flags_str}]"
        )
    if stop_info.get("path"):
        print(f"[hivegate] Trace saved: {stop_info['path']} ({stop_info['records']} JSONL records)")
    return int(proc.returncode)


async def _run_test_suite(target_path: Path) -> int:
    specs: list[tuple[str, dict[str, Any]]] = []

    if target_path.is_file():
        if target_path.suffix == ".json":
            specs.append((str(target_path), json.loads(target_path.read_text(encoding="utf-8"))))
        elif target_path.suffix == ".jsonl":
            recs = load_jsonl(target_path)
            specs.append((str(target_path), export_regression_test(recs)))
    elif target_path.is_dir():
        for p in sorted(target_path.rglob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if data.get("format") == "hivegate-regression-test/1" or "assertions" in data:
                    specs.append((str(p), data))
            except Exception:
                continue
        if not specs:
            for p in sorted(target_path.glob("*.jsonl")):
                recs = load_jsonl(p)
                if any(r.get("kind") == "call" for r in recs):
                    specs.append((str(p), export_regression_test(recs)))

    if not specs:
        print(f"[hivegate] No regression test files found in {target_path}")
        return 1

    passed_count = 0
    failed_count = 0
    print(f"[hivegate] Running {len(specs)} trace regression test(s) from {target_path}...\n")

    for label, spec in specs:
        res = await run_regression_test(spec)
        status_str = "PASS" if res["passed"] else "FAIL"
        out = res["outcome"]
        print(
            f"  [{status_str}] {res['test_id']} ({res['guardrail']}) — "
            f"lost_writes={out['lost_writes']}, 429s={out['upstream_errors_429']}, "
            f"assertions={len(res['checked_assertions'])}"
        )
        if res["passed"]:
            passed_count += 1
        else:
            failed_count += 1
            for err in res["failures"]:
                print(f"         -> {err}")

    print(f"\n[hivegate] Summary: {passed_count} passed, {failed_count} failed.")
    return 0 if failed_count == 0 else 1


async def _run_replay_cli(trace_file: Path, policy_file: Path | None) -> int:
    records = load_jsonl(trace_file)
    policy_yaml = policy_file.read_text(encoding="utf-8") if policy_file else None
    rep = await replay_trace(records, policy_yaml=policy_yaml)
    diff = diff_traces(records, rep)
    print(diff["summary"])
    print(json.dumps(diff["metrics_diff"], indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    # Fix-swarm commands (fix / proposals / show / approve / apply / reject / rollback)
    # live in the dependency-free `hivebots` package.
    raw_args = sys.argv[1:] if argv is None else argv
    if raw_args:
        from hivebots.cli import COMMANDS as _SWARM_COMMANDS

        if raw_args[0] in _SWARM_COMMANDS:
            from hivebots.cli import main as _swarm_main

            return _swarm_main(raw_args)

    parser = argparse.ArgumentParser(
        prog="hivegate",
        description="HiveGate Terminal Console, Hidden-Agent Discovery, Replay & Regression Test CLI",
        epilog="Fix swarm: hivegate fix <path> | proposals | show <id> | approve <id> | apply <id> | reject <id> | rollback <id>",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    sub.add_parser("console", help="Launch the interactive HiveGate Terminal Console (default when run with no args)")

    p_insp = sub.add_parser("inspect", help="Intercept any local agent app and auto-discover hidden agents")
    p_insp.add_argument("--serve", action="store_true", help="Launch standalone local proxy + dashboard UI")
    p_insp.add_argument("--demo", action="store_true", help="Run built-in 4-agent hidden swarm demo (zero API keys)")
    p_insp.add_argument("--mock", action="store_true", help="Route to built-in offline mock LLM (zero API keys)")
    p_insp.add_argument("--target", default="gemini", help="Default upstream target (gemini, openai, groq, anthropic, ollama)")
    p_insp.add_argument("--port", type=int, default=0, help="Local proxy port (auto-picked if omitted)")
    p_insp.add_argument("--trace-dir", default=None, help="Directory to save recorded .jsonl trace")
    p_insp.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to wrap, e.g. -- python examples/hidden_swarm.py")

    p_test = sub.add_parser("test", help="Run exported trace regression tests")
    p_test.add_argument("path", nargs="?", default="traces", help="Directory or file containing trace regression tests")

    p_rep = sub.add_parser("replay", help="Replay a trace file against a policy YAML and print the diff")
    p_rep.add_argument("trace", help="Path to .jsonl trace file")
    p_rep.add_argument("--policy", help="Path to override policy .yaml file", default=None)

    p_doc = sub.add_parser("doctor", help="Check Python/pytest, .gitignore secret hygiene, and live LLM providers")
    p_doc.add_argument("--offline", action="store_true", help="Skip live HTTP probes to Groq/Gemini/Ollama")
    p_doc.add_argument("--path", default=".", help="Workspace directory to inspect")

    args = parser.parse_args(argv)
    if args.command in (None, "console"):
        from cli.console import launch_console

        return launch_console()
    if args.command == "inspect":
        return _run_inspect_cli(args)
    if args.command == "test":
        return asyncio.run(_run_test_suite(Path(args.path)))
    if args.command == "replay":
        return asyncio.run(_run_replay_cli(Path(args.trace), Path(args.policy) if args.policy else None))
    if args.command == "doctor":
        from gateway.doctor import format_doctor_text, run_doctor

        report = asyncio.run(run_doctor(Path(args.path), probe_live=not args.offline))
        print(format_doctor_text(report))
        return 0 if report["ok"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
