"""Interactive HiveGate Terminal Console (OpenCode-style centered dark TUI).

Launch by running ``hivegate`` with no arguments, or ``python -m cli``.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from rich import box
from rich.align import Align
from rich.console import Console
from rich.live import Live
from rich.panel import Panel

from cli.backend_verifier import scan_backend_workspace, verify_backend_gateway
from cli.panels import (
    PALETTE_COMMANDS,
    build_footer_bar,
    build_home_renderable,
    build_palette_overlay,
    build_prompt_card,
    detect_workspace_branch,
    render_audit_result,
    render_chaos_matrix,
    render_command_help,
    render_discovered_agents,
    render_doctor_report,
    render_hivebots_summary,
    render_home_screen,
    render_proof_card,
    render_regression_results,
    render_replay_diff,
    render_welcome,
)
from gateway.llm_provider import MultiProviderLLMEngine
from gateway.policy import DEFAULT_POLICY_PATH
from gateway.recorder import load_jsonl
from gateway.replay import (
    DEFAULT_REGRESSION_DIR,
    diff_traces,
    export_regression_test,
    replay_trace,
    run_chaos_matrix,
    run_regression_test,
)


CONSOLE_VERSION = "0.2.2"
AGENT_MODES = ["Audit", "Discover", "Replay", "Chaos", "Guard"]

POLICY_PRESETS: dict[str, dict[str, Any]] = {
    "strict": {
        "label": "Strict ($20 refund gate + max_depth=2)",
        "max_depth": 2,
        "bypass_fencing": False,
        "yaml": (
            "version: 1\n"
            "default: allow\n"
            "write_tools: [write, guarded_write, delete, refund]\n"
            "rules:\n"
            "  - name: read-only-agents-cannot-mutate\n"
            "    agents: ['reader-*', 'readonly-*']\n"
            "    tools: [write, guarded_write, delete, refund]\n"
            "    decision: deny\n"
            "    reason: read_only_agent\n"
            "  - name: high-value-refund-needs-approval\n"
            "    agents: ['support-*']\n"
            "    tools: [refund]\n"
            "    decision: require_approval\n"
            "    reason: high_value_refund\n"
            "    when:\n"
            "      field: amount\n"
            "      gte: 20\n"
            "write_quotas:\n"
            "  'writer-*': 25\n"
        ),
    },
    "lax": {
        "label": "Lax (allow read-only delete + $500 refund gate + depth=4)",
        "max_depth": 4,
        "bypass_fencing": False,
        "yaml": (
            "version: 1\n"
            "default: allow\n"
            "write_tools: [write, guarded_write, delete, refund]\n"
            "rules:\n"
            "  - name: high-value-refund-needs-approval\n"
            "    agents: ['support-*']\n"
            "    tools: [refund]\n"
            "    decision: require_approval\n"
            "    reason: high_value_refund\n"
            "    when:\n"
            "      field: amount\n"
            "      gte: 500\n"
            "write_quotas:\n"
            "  'writer-*': 25\n"
        ),
    },
    "unfenced": {
        "label": "Unfenced Writes (lax policy + bypass fencing tokens -> lost writes)",
        "max_depth": 3,
        "bypass_fencing": True,
        "yaml": (
            "version: 1\n"
            "default: allow\n"
            "write_tools: [write, guarded_write, delete, refund]\n"
            "rules:\n"
            "  - name: high-value-refund-needs-approval\n"
            "    agents: ['support-*']\n"
            "    tools: [refund]\n"
            "    decision: require_approval\n"
            "    reason: high_value_refund\n"
            "    when:\n"
            "      field: amount\n"
            "      gte: 500\n"
        ),
    },
    "default": {
        "label": "Default Policy (policies/default.yaml)",
        "max_depth": 3,
        "bypass_fencing": False,
        "yaml": None,
    },
}


def _import_projects_server() -> tuple[Any, Any]:
    """Import create_projects_app and perform_url_recon from installed package or local repo."""
    try:
        from hivegate_ui.server import create_projects_app  # type: ignore
        from hivegate_ui.zifi_browser import perform_url_recon  # type: ignore
        return create_projects_app, perform_url_recon
    except ImportError:
        repo_root = Path(__file__).resolve().parent.parent
        tp_dir = str(repo_root / "test project")
        if tp_dir not in sys.path:
            sys.path.insert(0, tp_dir)
        from server import create_projects_app  # type: ignore
        from zifi_browser import perform_url_recon  # type: ignore
        return create_projects_app, perform_url_recon


def _pick_free_port(preferred: int = 8010) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return int(s.getsockname()[1])
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _read_key() -> str:
    """Read a single keystroke cross-platform (Windows msvcrt / POSIX termios)."""
    if os.name == "nt":
        import msvcrt

        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            ext = msvcrt.getwch()
            if ext == "H":
                return "UP"
            if ext == "P":
                return "DOWN"
            if ext == "K":
                return "LEFT"
            if ext == "M":
                return "RIGHT"
            if ext == "\x0f":
                return "SHIFT_TAB"
            return ""
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch == "\x10":  # Ctrl+P
            return "CTRL_P"
        if ch == "\t":
            return "TAB"
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == "\x08":
            return "BACKSPACE"
        if ch == "\x1b":
            return "ESC"
        return ch
    else:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            ch = sys.stdin.read(1)
            if ch == "\x03":
                raise KeyboardInterrupt
            if ch == "\x10":
                return "CTRL_P"
            if ch == "\t":
                return "TAB"
            if ch in ("\r", "\n"):
                return "ENTER"
            if ch in ("\x7f", "\x08"):
                return "BACKSPACE"
            if ch == "\x1b":
                seq = sys.stdin.read(2)
                if seq == "[A":
                    return "UP"
                if seq == "[B":
                    return "DOWN"
                if seq == "[Z":
                    return "SHIFT_TAB"
                return "ESC"
            return ch
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


class HiveGateConsole:
    """Interactive OpenCode-style dark centered terminal console for HiveGate."""

    def __init__(self, *, console: Console | None = None) -> None:
        self.console = console or Console()
        self.llm = MultiProviderLLMEngine()
        self.active_trace_id: str | None = None
        self.active_records: list[dict[str, Any]] = []
        self.last_audit: dict[str, Any] | None = None
        self.mode_idx: int = 0

        # Optional live background proxy running inside this terminal session
        self._proxy_server: uvicorn.Server | None = None
        self._proxy_thread: threading.Thread | None = None
        self._proxy_app: Any = None
        self._proxy_port: int | None = None

        self._load_default_trace()

    @property
    def current_mode(self) -> str:
        return AGENT_MODES[self.mode_idx % len(AGENT_MODES)]

    def cycle_mode(self, step: int = 1) -> str:
        self.mode_idx = (self.mode_idx + step) % len(AGENT_MODES)
        return self.current_mode

    def _load_default_trace(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        candidates = [
            repo_root / "traces" / "backend-verify-latest.jsonl",
            Path.cwd() / "traces" / "backend-verify-latest.jsonl",
            repo_root / "traces" / "aegis-commerce-latest.jsonl",
        ]
        for path in candidates:
            if path.exists():
                try:
                    recs = load_jsonl(path)
                    if recs:
                        self.active_records = recs
                        meta = next((r for r in recs if r.get("kind") == "meta"), {})
                        self.active_trace_id = str(meta.get("trace_id") or path.stem)
                        return
                except Exception:
                    continue

    @property
    def proxy_url(self) -> str | None:
        if self._proxy_server is not None and self._proxy_port is not None:
            return f"http://127.0.0.1:{self._proxy_port}"
        return None

    def start_background_proxy(self, port: int = 8010) -> str:
        if self._proxy_server is not None and self._proxy_port is not None:
            return f"http://127.0.0.1:{self._proxy_port}"

        from gateway.cli import _build_inspect_app

        chosen_port = _pick_free_port(port)
        gw_app = _build_inspect_app(chosen_port)
        rt = gw_app.state.runtime
        rt.recorder.start(trace_id=f"live-proxy-{uuid.uuid4().hex[:6]}", meta={"mode": "terminal_console"})

        uv_cfg = uvicorn.Config(gw_app, host="127.0.0.1", port=chosen_port, log_level="error")
        server = uvicorn.Server(uv_cfg)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        base = f"http://127.0.0.1:{chosen_port}"
        for _ in range(50):
            try:
                r = httpx.get(f"{base}/health", timeout=0.4)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

        self._proxy_server = server
        self._proxy_thread = thread
        self._proxy_app = gw_app
        self._proxy_port = chosen_port
        return base

    def stop_background_proxy(self) -> None:
        if self._proxy_server is not None:
            if self._proxy_app is not None:
                rt = self._proxy_app.state.runtime
                if rt.recorder.active:
                    info = rt.recorder.stop()
                    recs = rt.recorder.records(info["trace_id"])
                    if recs and any(r.get("kind") == "call" for r in recs):
                        self.active_trace_id = info["trace_id"]
                        self.active_records = recs
            self._proxy_server.should_exit = True
            if self._proxy_thread is not None:
                self._proxy_thread.join(timeout=2.0)
            self._proxy_server = None
            self._proxy_thread = None
            self._proxy_app = None
            self._proxy_port = None

    async def cmd_audit(self) -> dict[str, Any]:
        with self.console.status("[bold #e87040]Verifying backend gateway pipeline, workspace modules & policy rules...[/]"):
            data = await verify_backend_gateway(live_gateway_url=self.proxy_url)
        self.last_audit = data
        if data.get("trace_records"):
            self.active_records = data["trace_records"]
            self.active_trace_id = data.get("trace_id") or "backend-verify"
        render_audit_result(self.console, data)
        return data

    async def cmd_discover(self) -> dict[str, Any]:
        with self.console.status("[bold #e87040]Scanning backend codebase & live proxy for agent modules, routes & tools...[/]"):
            scan = scan_backend_workspace()
            if self._proxy_app is not None:
                live_summary = self._proxy_app.state.runtime.discovery.summary()
                scan["agents"] = live_summary.get("agents") or []
                scan["total_hidden_agents"] = live_summary.get("total_hidden_agents", 0)
                scan["total_calls_observed"] = live_summary.get("total_calls_observed", 0)
        render_discovered_agents(self.console, scan)
        return scan

    async def cmd_replay(self, preset_arg: str = "strict") -> dict[str, Any]:
        if not self.active_records:
            self.console.print("[yellow]No active trace loaded yet. Running /audit first...[/]")
            await self.cmd_audit()

        arg = (preset_arg or "strict").strip()
        if arg in POLICY_PRESETS:
            preset = POLICY_PRESETS[arg]
            policy_yaml = preset["yaml"]
            max_depth = preset["max_depth"]
            bypass_fencing = preset["bypass_fencing"]
            label = preset["label"]
        elif Path(arg).is_file():
            policy_yaml = Path(arg).read_text(encoding="utf-8")
            max_depth = None
            bypass_fencing = False
            label = f"Custom YAML ({arg})"
        else:
            self.console.print(f"[yellow]Unknown preset '{arg}'. Choose: strict | lax | unfenced | default | <path.yaml>[/]")
            return {"status": "error", "reason": "unknown_preset"}

        with self.console.status(f"[bold #e87040]Replaying trace '{self.active_trace_id}' with {label}...[/]"):
            rep = await replay_trace(
                self.active_records,
                policy_yaml=policy_yaml,
                max_depth=max_depth,
                bypass_fencing=bypass_fencing,
            )
            diff = diff_traces(self.active_records, rep)

        render_replay_diff(self.console, diff, label)
        return diff

    async def cmd_chaos(self) -> dict[str, Any]:
        if not self.active_records:
            await self.cmd_audit()
        with self.console.status("[bold #e87040]Running Chaos Monkey fault survival sweep (0% · 10% · 30%)...[/]"):
            matrix = await run_chaos_matrix(self.active_records, fault_rates=(0.0, 0.10, 0.30), seed=42)
        render_chaos_matrix(self.console, matrix)
        return matrix

    async def cmd_test(self) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        if DEFAULT_REGRESSION_DIR.exists():
            for p in sorted(DEFAULT_REGRESSION_DIR.glob("*.json")):
                try:
                    specs.append(json.loads(p.read_text(encoding="utf-8")))
                except Exception:
                    continue
        if not specs and self.active_records:
            specs.append(export_regression_test(self.active_records))

        results: list[dict[str, Any]] = []
        with self.console.status(f"[bold #e87040]Running {len(specs)} trace regression test(s)...[/]"):
            for sp in specs:
                results.append(await run_regression_test(sp))
        render_regression_results(self.console, results)
        return results

    async def cmd_url(self, target_url: str) -> dict[str, Any]:
        if not target_url.strip():
            self.console.print("[yellow]Usage: /url https://example.com[/]")
            return {}
        _, perform_url_recon = _import_projects_server()
        with self.console.status(f"[bold #e87040]Scanning external URL {target_url}...[/]"):
            recon = await perform_url_recon(target_url.strip())
        agents = recon.get("agents_detected") or []
        tools = recon.get("tools_detected") or recon.get("endpoints") or []
        ev = recon.get("evaluation_report") or {}
        stack = ", ".join(recon.get("tech_stack") or ["HTML5"])
        msg = (
            f"[bold]Target:[/] {recon.get('domain') or target_url}\n"
            f"[bold]Detected Stack:[/] {stack}\n"
            f"[bold]Public Agents Exposed:[/] {len(agents)}   |   [bold]Public Tools:[/] {len(tools)}\n"
            f"[bold]Security Score:[/] {ev.get('overall_score', 0)}/100 ({ev.get('grade', 'C')})\n"
        )
        if len(agents) == 0:
            msg += (
                "\n[yellow]Backend agents are hidden (normal for production apps like ChatGPT/Codex).[/]\n"
                "To unmask hidden agents inside your own app, run [bold #e87040]/proxy start[/] or [bold #e87040]/inspect <command>[/]."
            )
        self.console.print(Panel(msg, title="[bold #e87040]External URL Recon Result[/]", border_style="#3a3a42", box=box.ROUNDED))
        return recon

    def cmd_key(self, args: list[str], interactive: bool = True) -> dict[str, Any]:
        if args:
            provider = args[0].lower()
            api_key = args[1] if len(args) > 1 else ""
            model = args[2] if len(args) > 2 else None
            self.llm.configure(api_key=api_key, model=model, provider=provider)
        elif interactive:
            self.console.print("[bold #e87040]Configure LLM Provider[/] [dim](Leave blank to keep Zero-Key Offline mode)[/]")
            prov = self.console.input("  Provider [gemini / groq / ollama / offline / auto] (default: gemini): ").strip() or "gemini"
            key = ""
            if prov in {"gemini", "groq", "auto"}:
                key = self.console.input(f"  {prov.upper()} API Key (paste or press Enter for offline): ").strip()
            self.llm.configure(api_key=key, provider=prov)
        st = self.llm.status()
        self.console.print(f"[#43d17d]Active LLM:[/] [bold]{st['provider']}[/] · model=[#e87040]{st['model']}[/] · configured={st['configured']}\n")
        return st

    def cmd_proxy(self, args: list[str]) -> None:
        action = (args[0].lower() if args else "start")
        if action == "stop":
            self.stop_background_proxy()
            self.console.print("[yellow]Background local proxy stopped.[/]")
            return
        port = int(args[1]) if len(args) > 1 and args[1].isdigit() else 8010
        base = self.start_background_proxy(port=port)
        self.console.print(Panel(
            f"[bold #43d17d]Local Hidden-Agent Proxy LIVE at {base}[/]\n\n"
            f"Point OpenCode, LangGraph, CrewAI, or any script at HiveGate:\n"
            f"  [#e87040]OPENAI_BASE_URL={base}/v1/proxy/openai[/]\n"
            f"  [#e87040]GEMINI_API_BASE={base}/v1/proxy/gemini[/]\n"
            f"  [#e87040]ANTHROPIC_BASE_URL={base}/v1/proxy/anthropic[/]\n"
            f"  [#e87040]OLLAMA_BASE_URL={base}/v1/proxy/ollama[/]\n\n"
            f"Type [bold #e87040]/discover[/] anytime to see unmasked hidden agents, or [bold #e87040]/proxy stop[/] to stop.",
            title="[bold #e87040]Live Local Proxy Active[/]",
            border_style="#43d17d",
            box=box.ROUNDED,
        ))

    def _route_natural_language(self, text: str) -> tuple[str | None, str | None]:
        """Map natural-language interviewer/pitch questions to a live backend explanation + verification command."""
        low = text.lower().strip()

        # 1. Concurrency / race conditions / lost writes / fencing tokens
        if any(k in low for k in ("unfenced", "lost write", "same time", "race condition", "concurrent write", "fencing", "overwrite", "corrupt")):
            explanation = (
                "[bold #e87040]What is happening in the backend:[/]\n"
                "  • [bold]gateway/locks.py (LockManager)[/] issues monotonically increasing [bold #43d17d]fencing_token[/] integers per resource.\n"
                "  • [bold]gateway/state.py (StateStore)[/] enforces Optimistic Concurrency Control (`expected_version`) + rejects any write whose `fencing_token <= last_fence` with HTTP 409.\n"
                "[bold #e87040]What will happen if fencing is disabled:[/]\n"
                "  • Replaying the backend trace below with `bypass_fencing=True` shows concurrent writers overwriting each other."
            )
            return "/replay unfenced", explanation

        # 2. Policy tightening / what-if simulation / refund threshold / depth limit change
        if any(k in low for k in ("replay", "policy diff", "strict", "diff policy", "tighten", "$20", "what will happen if we change", "change policy", "refund")):
            explanation = (
                "[bold #e87040]What is happening in the backend:[/]\n"
                "  • [bold]gateway/recorder.py[/] records every request payload, depth, fencing token, and policy decision into JSONL.\n"
                "  • [bold]gateway/replay.py[/] deterministically re-executes the recorded backend trace against the candidate YAML policy.\n"
                "[bold #e87040]What will happen under Strict Policy ($20 gate + max_depth=2):[/]\n"
                "  • Calls that previously passed (like a $45 refund or depth-3 search) are newly intercepted before reaching the backend."
            )
            return "/replay strict", explanation

        # 3. Lax policy / loosening rules
        if "lax" in low or "loosen" in low:
            explanation = (
                "[bold #e87040]What will happen under Lax Policy ($500 gate + max_depth=4):[/]\n"
                "  • Replaying the backend trace against a relaxed YAML policy shows which previously blocked/gated calls would now execute."
            )
            return "/replay lax", explanation

        # 4. Upstream failures / 429 storms / 500s / resilience / chaos
        if any(k in low for k in ("chaos", "fault", "survival", "monkey", "429", "500", "outage", "rate limit", "degrade", "retry storm")):
            explanation = (
                "[bold #e87040]What is happening in the backend:[/]\n"
                "  • [bold]gateway/admission.py (AdaptiveLimiter)[/] uses AIMD (Additive-Increase Multiplicative-Decrease) to cap in-flight concurrency.\n"
                "  • [bold]gateway/dedup.py (Singleflight)[/] coalesces identical in-flight reads so N agents only hit the backend once.\n"
                "[bold #e87040]What will happen at 0%, 10%, and 30% upstream fault rates:[/]\n"
                "  • Running live Chaos fault injection (`latency_spike`, `http_500`, `storm_429`, `malformed_json`) across the backend trace below:"
            )
            return "/chaos", explanation

        # 5. Hidden agents / legacy apps / zero-SDK / OpenCode / fingerprinting
        if any(k in low for k in ("hidden", "unmask", "discover", "fingerprint", "legacy", "without sdk", "no header", "architecture", "modules")):
            explanation = (
                "[bold #e87040]What is happening in the backend:[/]\n"
                "  • [bold]cli/backend_verifier.py[/] scans the backend AST for FastAPI routes, guardrail engines, and LLM provider bindings.\n"
                "  • [bold]gateway/discovery.py (HiddenAgentFingerprinter)[/] hashes normalized system prompts + tool schemas + model names on `/v1/proxy/*` to identify unlabelled agents with zero `X-Agent-Id` headers."
            )
            return "/discover", explanation

        # 6. Infinite loops / token burn / ping-pong / halluncinations / grounding / overall verification
        if any(k in low for k in ("loop", "ping-pong", "infinite", "token", "hallucinat", "grounding", "audit", "backend", "verify", "how does", "what is happening", "litellm", "kong", "portkey")):
            explanation = (
                "[bold #e87040]What is happening in the backend pipeline (gateway/main.py):[/]\n"
                "  1. [bold]GroundingVerifier (<1ms)[/]: Blocks hallucinated numbers/entities via inline N-gram + numeric entailment before tool execution.\n"
                "  2. [bold]SchemaEnforcer[/]: Auto-repairs malformed JSON tool arguments against registered schemas.\n"
                "  3. [bold]BudgetManager + SemanticLoopDetector[/]: Prunes recursion `depth > max_depth` and stops semantic ping-pong loops (>0.92 cosine similarity).\n"
                "  4. [bold]PolicyEngine + Singleflight + AIMD Scheduler + LockManager[/]: Enforces YAML rules, coalesces duplicate reads, caps concurrency, and fences state writes."
            )
            return "/audit", explanation

        # 7. Regression tests / CI
        if any(k in low for k in ("broken test", "run test", "regression", "fix test", "test suite", "ci")):
            explanation = (
                "[bold #e87040]What is happening in the backend:[/]\n"
                "  • [bold]gateway/replay.py[/] exports production trace failures into deterministic JSON regression assertions in `traces/regressions/`."
            )
            return "/test", explanation

        # 8. HiveBots Autonomous Fix Swarm (Scout -> Planner -> Patcher -> Verifier)
        if any(k in low for k in ("hivebots", "fix code", "fix backend", "patch", "auto fix", "autonomous bot", "correct")):
            explanation = (
                "[bold #e87040]What is happening in the HiveBots Autonomous Fix Swarm:[/]\n"
                "  • [bold]ScoutBots[/] scan Python ASTs across 15 security, reliability, async & agent-loop detectors.\n"
                "  • [bold]PlannerBot & PatcherBots[/] synthesize byte-exact fixes (+ AST-guided model patches) in `.hivegate/proposals/<id>/shadow/`.\n"
                "  • [bold]VerifierBots & TestGate[/] verify syntax, confirm the bug is gone, and run pytest on a throwaway copy before human approval."
            )
            return "/fix . --llm --no-tests --exclude examples", explanation

        if low.startswith("http://") or low.startswith("https://"):
            return f"/url {text.strip()}", None
        return None, None

    def execute_line(self, raw_line: str, *, interactive: bool = False) -> bool:
        """Execute one console line. Returns False when the user asks to exit."""
        line = (raw_line or "").strip()
        if not line:
            return True

        shortcuts = {
            "1": "/audit",
            "2": "/discover",
            "3": "/replay strict",
            "4": "/replay unfenced",
            "5": "/chaos",
            "6": "/test",
            "7": "/proxy start",
            "8": "/key",
        }
        if line in shortcuts:
            line = shortcuts[line]

        # If the user typed a natural-language request without a leading slash, route it intelligently
        if not line.startswith("/"):
            words = line.split()
            first_word = words[0].lower()
            known_cmds = {
                "exit", "quit", "q", "help", "h", "?", "clear", "audit",
                "discover", "inspect", "replay", "chaos", "test", "doctor",
                "url", "proxy", "key", "serve", "mode", "palette",
                "fix", "heal", "watch", "proposals", "show", "approve", "apply", "reject", "rollback", "chat", "purge-backups", "prune",
            }
            is_natural_sentence = len(words) >= 3 and first_word in {"fix", "test", "audit", "discover", "replay", "chaos"} and not Path(words[1]).exists()
            if first_word not in known_cmds or is_natural_sentence:
                mapped, explanation = self._route_natural_language(line)
                if mapped:
                    if explanation:
                        self.console.print(
                            Panel(
                                f"[bold #f0f0f4]Question:[/] {line}\n\n{explanation}",
                                title=f"[bold #e87040]HiveGateRouter · {self.current_mode} Verification[/]",
                                border_style="#e87040",
                                box=box.ROUNDED,
                            )
                        )
                    else:
                        self.console.print(f"[dim]HiveGateRouter ({self.current_mode}) → executing[/] [bold #e87040]{mapped}[/]")
                    line = mapped
                else:
                    self.console.print(
                        Panel(
                            f"[bold #f0f0f4]Query:[/] {line}\n"
                            f"[bold #e87040]Active Mode:[/] {self.current_mode}  ·  "
                            f"[bold #e87040]Trace:[/] {self.active_trace_id or 'none'} ({len(self.active_records)} records)\n\n"
                            "Try asking:\n"
                            "  • [bold #e87040]\"Verify backend swarm\"[/] → verifies backend gateway pipeline & policy rules\n"
                            "  • [bold #e87040]\"Fix broken tests\"[/] → runs the exported trace regression suite\n"
                            "  • [bold #e87040]\"Discover backend agents\"[/] → scans backend modules, routes & live proxy\n"
                            "  • [bold #e87040]\"Replay strict policy\"[/] → diffs policy decisions on recorded backend trace\n"
                            "  • [bold #e87040]\"Run chaos fault sweep\"[/] → tests survival at 0%, 10%, 30% fault rates",
                            title="[bold #e87040]HiveGateRouter Assistant[/]",
                            border_style="#3a3a42",
                            box=box.ROUNDED,
                        )
                    )
                    return True

        try:
            tokens = [t.strip('"').strip("'") for t in shlex.split(line, posix=(os.name != "nt"))]
        except ValueError:
            tokens = line.split()
        cmd = tokens[0].lower().lstrip("/")
        args = tokens[1:]

        if cmd in {"exit", "quit", "q"}:
            self.stop_background_proxy()
            self.console.print("[dim]Goodbye from HiveGate Terminal Console.[/]")
            return False

        if cmd in {"help", "h", "?"}:
            render_command_help(self.console)
            return True

        if cmd == "clear":
            self.console.clear()
            render_home_screen(
                self.console,
                version=CONSOLE_VERSION,
                llm_status=self.llm.status(),
                active_trace_id=self.active_trace_id,
                record_count=len(self.active_records),
                proxy_url=self.proxy_url,
                mode_name=self.current_mode,
            )
            return True

        if cmd == "mode":
            new_mode = self.cycle_mode(1)
            self.console.print(f"[dim]Switched agent mode to[/] [bold #e87040]{new_mode}[/]")
            return True

        if cmd == "palette":
            width = min(76, max(56, (self.console.size.width or 80) - 8))
            self.console.print(Align.center(build_palette_overlay(0, box_width=width)))
            return True

        if cmd == "audit":
            asyncio.run(self.cmd_audit())
            return True

        if cmd == "discover":
            asyncio.run(self.cmd_discover())
            return True

        if cmd == "inspect":
            if not args:
                asyncio.run(self.cmd_discover())
                return True
            from gateway.cli import main as gateway_cli_main
            gateway_cli_main(["inspect", "--", *args])
            return True

        if cmd == "replay":
            preset = args[0] if args else "strict"
            asyncio.run(self.cmd_replay(preset))
            return True

        if cmd == "chaos":
            asyncio.run(self.cmd_chaos())
            return True

        if cmd == "test":
            asyncio.run(self.cmd_test())
            return True

        if cmd == "url":
            url_str = args[0] if args else ""
            asyncio.run(self.cmd_url(url_str))
            return True

        if cmd == "proxy":
            self.cmd_proxy(args)
            return True

        if cmd == "key":
            self.cmd_key(args, interactive=interactive)
            return True

        if cmd == "serve":
            port = int(args[0]) if args and args[0].isdigit() else 8010
            self.stop_background_proxy()
            from gateway.cli import main as gateway_cli_main
            gateway_cli_main(["inspect", "--serve", "--port", str(port)])
            return True

        if cmd == "doctor":
            from gateway.doctor import run_doctor

            offline = "--offline" in args
            target_dir = next((Path(a) for a in args if not a.startswith("-")), Path.cwd())
            report = asyncio.run(run_doctor(target_dir, probe_live=not offline))
            render_doctor_report(self.console, report)
            return True

        if cmd == "fix":
            from hivebots.gateway_bridge import HiveBotsGatewaySession
            from hivebots.models import SwarmBudget
            from hivebots.orchestrator import run_swarm

            target_dir = next((a for a in args if not a.startswith("-")), ".")
            no_llm = "--no-llm" in args
            deep = "--deep" in args
            no_tests = "--no-tests" in args
            gw_session = None if no_llm else HiveBotsGatewaySession()
            llm = gw_session.complete_prompt if gw_session is not None else None
            self.console.print(f"[dim]QueenGate dispatching HiveBots swarm -> {Path(target_dir).resolve()}...[/]")
            res = asyncio.run(
                run_swarm(
                    target_dir,
                    budget=SwarmBudget(),
                    llm=llm,
                    model_detect=deep,
                    run_tests=not no_tests,
                )
            )
            render_hivebots_summary(
                self.console,
                res["manifest"],
                res["proposal_id"],
                gw_session.summary() if gw_session is not None else None,
            )
            return True

        if cmd == "heal":
            from hivebots.gateway_bridge import HiveBotsGatewaySession
            from hivebots.trace_fixer import heal_from_trace

            if not args:
                self.console.print("[yellow]Usage: /heal <trace.jsonl> [project_dir] [--no-llm][/]")
                return True
            trace_arg = args[0]
            pos = [a for a in args[1:] if not a.startswith("-")]
            proj_arg = pos[0] if pos else "."
            no_llm = "--no-llm" in args
            gw_session = None if no_llm else HiveBotsGatewaySession()
            llm = gw_session.complete_prompt if gw_session is not None else None
            self.console.print(f"[dim]QueenGate healing from {trace_arg} (project: {Path(proj_arg).resolve()})...[/]")
            res = asyncio.run(heal_from_trace(trace_arg, proj_arg, llm=llm))
            render_proof_card(self.console, res)
            return True

        if cmd in {"watch", "proposals", "show", "approve", "apply", "reject", "rollback", "chat", "purge-backups", "prune"}:
            from hivebots.cli import main as hivebots_cli_main
            hivebots_cli_main([cmd, *args])
            return True

        self.console.print(f"[yellow]Unknown command '{line}'. Type [bold #e87040]/help[/] or press [bold]ctrl+p[/] for commands.[/]")
        return True

    def _read_card_prompt_live(self, *, full_hero: bool) -> str:
        """Interactive OpenCode-style dark prompt box with live keystroke rendering, Tab mode switch, and Ctrl+P palette."""
        buf = ""
        show_palette = False
        palette_idx = 0
        width = min(76, max(56, (self.console.size.width or 80) - 8))

        def _build_view() -> Any:
            st = self.llm.status()
            if full_hero:
                return build_home_renderable(
                    self.console,
                    version=CONSOLE_VERSION,
                    llm_status=st,
                    active_trace_id=self.active_trace_id,
                    record_count=len(self.active_records),
                    proxy_url=self.proxy_url,
                    input_buffer=buf,
                    mode_name=self.current_mode,
                    show_palette=show_palette,
                    palette_idx=palette_idx,
                )
            from rich.console import Group as RichGroup

            model_name = st.get("model") or "gemini-2.5-flash"
            prov = st.get("provider", "offline")
            router_label = "HiveGateRouter" if prov != "offline" else "ZeroKeyEngine"
            tier_label = "live" if st.get("configured") else "max"
            card = build_prompt_card(
                input_buffer=buf,
                mode_name=self.current_mode,
                model_name=model_name,
                router_name=router_label,
                tier_name=tier_label,
                box_width=width,
            )
            footer = build_footer_bar(detect_workspace_branch(), box_width=width)
            parts: list[Any] = [Align.center(card), Align.center(footer)]
            if show_palette:
                parts.append(Align.center(build_palette_overlay(palette_idx, box_width=width)))
            return RichGroup(*parts)

        with Live(_build_view(), console=self.console, refresh_per_second=24, transient=False) as live:
            while True:
                key = _read_key()
                if not key:
                    continue
                if key in ("TAB", "SHIFT_TAB"):
                    step = -1 if key == "SHIFT_TAB" else 1
                    self.cycle_mode(step)
                elif key == "CTRL_P":
                    show_palette = not show_palette
                elif key == "ESC":
                    if show_palette:
                        show_palette = False
                    else:
                        buf = ""
                elif key == "UP" and show_palette:
                    palette_idx = (palette_idx - 1) % len(PALETTE_COMMANDS)
                elif key == "DOWN" and show_palette:
                    palette_idx = (palette_idx + 1) % len(PALETTE_COMMANDS)
                elif key == "ENTER":
                    if show_palette:
                        chosen_cmd = PALETTE_COMMANDS[palette_idx % len(PALETTE_COMMANDS)][0]
                        show_palette = False
                        buf = chosen_cmd
                        live.update(_build_view(), refresh=True)
                        return chosen_cmd
                    return buf
                elif key == "BACKSPACE":
                    buf = buf[:-1]
                elif len(key) == 1 and key.isprintable():
                    buf += key
                live.update(_build_view(), refresh=True)

    def run(self) -> int:
        is_tty = sys.stdin.isatty() and sys.stdout.isatty()
        if not is_tty:
            render_welcome(
                self.console,
                version=CONSOLE_VERSION,
                llm_status=self.llm.status(),
                active_trace_id=self.active_trace_id,
                record_count=len(self.active_records),
                proxy_url=self.proxy_url,
            )
            try:
                while True:
                    try:
                        raw = self.console.input("[bold #e87040]▌[/] ")
                    except (EOFError, KeyboardInterrupt):
                        self.console.print()
                        self.stop_background_proxy()
                        break
                    if not self.execute_line(raw, interactive=True):
                        break
            finally:
                self.stop_background_proxy()
            return 0

        # Interactive TUI mode matching OpenCode screenshot
        self.console.clear()
        first_screen = True
        try:
            while True:
                try:
                    raw = self._read_card_prompt_live(full_hero=first_screen)
                except (EOFError, KeyboardInterrupt):
                    self.console.print()
                    self.stop_background_proxy()
                    break
                first_screen = False
                if not raw.strip():
                    continue
                keep_going = self.execute_line(raw, interactive=True)
                if not keep_going:
                    break
        finally:
            self.stop_background_proxy()
        return 0


def launch_console() -> int:
    """Entry point that opens the interactive HiveGate Terminal Console."""
    return HiveGateConsole().run()
