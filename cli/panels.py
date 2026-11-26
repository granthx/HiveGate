"""OpenCode-inspired dark centered TUI renderer for HiveGate Terminal Console."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


# Geometric 4-row block wordmark matching the OpenCode aesthetic:
# Left half ("hive") in muted grey (#7c7c84), right half ("gate") in bright white (#f4f4f6).
HIVE_ROWS = [
    "█   █  ███  █   █  █████",
    "█   █   █   █   █  █    ",
    "█████   █   █   █  ████ ",
    "█   █   █    █ █   █    ",
    "█   █  ███    █    █████",
]

GATE_ROWS = [
    "  █████   █████  █████  █████",
    "  █       █   █    █    █    ",
    "  █  ███  █████    █    ████ ",
    "  █   █   █   █    █    █    ",
    "  █████   █   █    █    █████",
]

PALETTE_COMMANDS: list[tuple[str, str, str]] = [
    ("/audit", "Audit", "Verify backend gateway pipeline, workspace routes & policy guardrails"),
    ("/fix", "HiveBots", "Run OpenClaw-named fix swarm (QueenGate -> BuzzScout -> HiveEye -> WaxSmith -> CombGate)"),
    ("/heal <trace>", "Heal", "Closed-loop Trace-to-Fix with Replay + 30% Chaos Proof Card"),
    ("/proposals", "HiveBots", "List pending/approved HiveBots fix proposals in .hivegate/"),
    ("/doctor", "Doctor", "Check Python/pytest, .gitignore secret hygiene & live LLM providers"),
    ("/discover", "Discover", "Scan backend codebase for agent modules, tools & live proxy traffic"),
    ("/replay strict", "Replay", "Replay recorded backend trace & diff policy ($20 gate + max_depth=2)"),
    ("/replay unfenced", "Replay", "Replay backend trace without fencing tokens (verify write safety)"),
    ("/chaos", "Chaos", "Run Chaos fault injection (0%, 10%, 30%) against backend trace"),
    ("/test", "Tests", "Run all exported backend trace regression tests in traces/"),
    ("/proxy start", "Proxy", "Start live local LLM proxy (:8010) to intercept backend agent calls"),
    ("/inspect <cmd>", "Inspect", "Run a backend command/process through the HiveGate proxy"),
    ("/key", "Model", "Configure Gemini API key or switch to Groq / Ollama / Offline"),
    ("/help", "Help", "Show all backend commands & keyboard shortcuts"),
    ("/exit", "Exit", "Quit HiveGate Terminal Console"),
]


def detect_workspace_branch() -> str:
    """Return `~/folder/project:branch` matching OpenCode's footer path."""
    cwd = Path.cwd()
    home = Path.home()
    try:
        rel = cwd.relative_to(home)
        path_str = "~/" + str(rel).replace("\\", "/")
    except ValueError:
        path_str = str(cwd).replace("\\", "/")

    branch = "main"
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=0.5,
        )
        if res.returncode == 0 and res.stdout.strip():
            branch = res.stdout.strip()
    except Exception:
        pass
    return f"{path_str}:{branch}"


def build_logo_text() -> Text:
    """Build the split two-tone block wordmark (`hive` in slate grey, `gate` in bright white)."""
    logo = Text(justify="left")
    for i, (h_row, g_row) in enumerate(zip(HIVE_ROWS, GATE_ROWS)):
        h_color = "#8a8a92" if i != 2 else "#64646c"
        g_color = "bold #ffffff" if i != 2 else "bold #d8d8e0"
        logo.append(h_row, style=h_color)
        suffix = "\n" if i < len(HIVE_ROWS) - 1 else ""
        logo.append(g_row + suffix, style=g_color)
    return logo


def build_prompt_card(
    *,
    input_buffer: str,
    placeholder: str = 'Ask anything... "Replay strict policy" or "/audit"',
    mode_name: str = "Build",
    model_name: str = "gemini-2.5-flash",
    router_name: str = "HiveGateRouter",
    tier_name: str = "max",
    box_width: int = 74,
) -> Table:
    """Render the dark prompt card with the left orange vertical bar (`▌`) like OpenCode."""
    inner_width = max(40, box_width - 4)

    # Line 1: Input text with inverted block cursor on first char of placeholder when empty
    line1 = Text()
    if input_buffer:
        line1.append(input_buffer, style="bold #f5f5f7")
        line1.append("█", style="bold #ffffff")
    else:
        first_ch = placeholder[0] if placeholder else "A"
        rest = placeholder[1:] if len(placeholder) > 1 else ""
        line1.append(first_ch, style="bold #111113 on #ffffff")
        line1.append(rest, style="#7c7c84")

    # Line 2: Mode · model · Router · tier
    line2 = Text()
    line2.append(mode_name, style="bold #e87040")
    line2.append(" · ", style="#6c6c74")
    line2.append(model_name, style="bold #f0f0f4")
    line2.append(f" {router_name}", style="#7c7c84")
    line2.append(" · ", style="#6c6c74")
    line2.append(tier_name, style="bold #e87040")

    card = Table.grid(padding=(0, 0))
    card.add_column(width=2)
    card.add_column(width=inner_width)

    bar_style = "bold #e87040 on #1b1b1f"
    bg_style = "on #1b1b1f"

    pad_line = Text(" " * inner_width, style=bg_style)
    l1_padded = line1.copy()
    l1_len = len(l1_padded.plain)
    if l1_len < inner_width:
        l1_padded.append(" " * (inner_width - l1_len), style=bg_style)

    l2_padded = line2.copy()
    l2_len = len(l2_padded.plain)
    if l2_len < inner_width:
        l2_padded.append(" " * (inner_width - l2_len), style=bg_style)

    card.add_row(Text("▌ ", style=bar_style), pad_line)
    card.add_row(Text("▌ ", style=bar_style), Text(" ", style=bg_style) + l1_padded)
    card.add_row(Text("▌ ", style=bar_style), pad_line)
    card.add_row(Text("▌ ", style=bar_style), Text(" ", style=bg_style) + l2_padded)
    card.add_row(Text("▌ ", style=bar_style), pad_line)
    return card


def build_footer_bar(workspace_branch: str, box_width: int = 74) -> Table:
    """Build the under-card bar: `~/path:branch` on left, `shift+tab agents  ctrl+p commands` on right."""
    left = Text(workspace_branch, style="#7c7c84")
    right = Text()
    right.append("shift+tab", style="bold #e4e4e8")
    right.append(" agents   ", style="#7c7c84")
    right.append("ctrl+p", style="bold #e4e4e8")
    right.append(" commands", style="#7c7c84")

    tbl = Table.grid(expand=False)
    half = max(20, box_width // 2)
    tbl.add_column(width=half, justify="left")
    tbl.add_column(width=box_width - half, justify="right")
    tbl.add_row(left, right)
    return tbl


def build_palette_overlay(selected_idx: int, box_width: int = 74) -> Panel:
    """Render the `ctrl+p` interactive command palette modal."""
    tbl = Table.grid(expand=True, padding=(0, 1))
    tbl.add_column(width=24)
    tbl.add_column(width=10)
    tbl.add_column()

    for idx, (cmd, badge, desc) in enumerate(PALETTE_COMMANDS):
        is_sel = idx == (selected_idx % len(PALETTE_COMMANDS))
        prefix = "▸ " if is_sel else "  "
        cmd_style = "bold #111113 on #e87040" if is_sel else "bold #f0f0f4"
        badge_style = "bold #e87040" if not is_sel else "bold #ffffff"
        desc_style = "#ffffff" if is_sel else "#8a8a92"
        tbl.add_row(
            Text(f"{prefix}{cmd}", style=cmd_style),
            Text(badge, style=badge_style),
            Text(desc, style=desc_style),
        )

    return Panel(
        tbl,
        title="[bold #e87040]Command Palette[/] [dim](↑/↓ to select · Enter to run · Esc to close)[/]",
        border_style="#e87040",
        box=box.ROUNDED,
        width=box_width,
        style="on #16161a",
    )


def build_home_renderable(
    console: Console,
    *,
    version: str,
    llm_status: dict[str, Any],
    active_trace_id: str | None,
    record_count: int,
    proxy_url: str | None,
    input_buffer: str = "",
    mode_name: str = "Audit",
    show_palette: bool = False,
    palette_idx: int = 0,
    status_hint: str | None = None,
) -> Group:
    """Build the full OpenCode-style centered hero screen as a Rich Renderable Group."""
    width = min(76, max(56, (console.size.width or 80) - 8))
    model_name = llm_status.get("model") or "gemini-2.5-flash"
    prov = llm_status.get("provider", "offline")
    router_label = "HiveGateRouter" if prov != "offline" else "ZeroKeyEngine"
    tier_label = "live" if llm_status.get("configured") else "max"

    logo = build_logo_text()

    sub = Text(justify="center")
    if status_hint:
        sub.append(status_hint, style="#e87040")
    elif proxy_url:
        sub.append("/discover", style="bold #e87040")
        sub.append(f" proxy live at {proxy_url} · trace {active_trace_id or 'ready'}", style="#7c7c84")
    else:
        sub.append("/audit", style="bold #e87040")
        sub.append(" to verify swarm  ·  ", style="#7c7c84")
        sub.append("/replay strict", style="bold #e87040")
        sub.append(f" to diff policy  ·  v{version}", style="#7c7c84")

    card = build_prompt_card(
        input_buffer=input_buffer,
        mode_name=mode_name,
        model_name=model_name,
        router_name=router_label,
        tier_name=tier_label,
        box_width=width,
    )
    footer = build_footer_bar(detect_workspace_branch(), box_width=width)

    items: list[Any] = [
        Text("\n"),
        Align.center(logo),
        Align.center(sub),
        Text(""),
        Align.center(card),
        Align.center(footer),
    ]
    if show_palette:
        items.append(Text(""))
        items.append(Align.center(build_palette_overlay(palette_idx, box_width=width)))

    version_corner = Align.right(Text(f"{version}  ", style="#5c5c64"))
    items.append(Text(""))
    items.append(version_corner)

    return Group(*items)


def render_home_screen(
    console: Console,
    *,
    version: str,
    llm_status: dict[str, Any],
    active_trace_id: str | None,
    record_count: int,
    proxy_url: str | None,
    input_buffer: str = "",
    mode_name: str = "Audit",
    show_palette: bool = False,
    palette_idx: int = 0,
    status_hint: str | None = None,
) -> None:
    """Render the full OpenCode-style centered hero screen."""
    console.print(
        build_home_renderable(
            console,
            version=version,
            llm_status=llm_status,
            active_trace_id=active_trace_id,
            record_count=record_count,
            proxy_url=proxy_url,
            input_buffer=input_buffer,
            mode_name=mode_name,
            show_palette=show_palette,
            palette_idx=palette_idx,
            status_hint=status_hint,
        )
    )


def render_welcome(
    console: Console,
    *,
    version: str,
    llm_status: dict[str, Any],
    active_trace_id: str | None,
    record_count: int,
    proxy_url: str | None,
) -> None:
    render_home_screen(
        console,
        version=version,
        llm_status=llm_status,
        active_trace_id=active_trace_id,
        record_count=record_count,
        proxy_url=proxy_url,
    )


def render_command_help(console: Console) -> None:
    tbl = Table(box=box.SIMPLE, show_header=True, header_style="bold #e87040", expand=True)
    tbl.add_column("#", style="dim", width=3)
    tbl.add_column("Command", style="bold #f0f0f4", width=26)
    tbl.add_column("What it does", style="#9a9aa2")

    rows = [
        ("1", "/audit", "Verify backend gateway pipeline, workspace routes & policy guardrails"),
        ("2", "/discover", "Scan backend codebase for agent modules, tools & live proxy traffic"),
        ("3", "/inspect <cmd>", "Wrap any local CLI/app (e.g. /inspect opencode) to unmask hidden agents"),
        ("4", "/replay [preset]", "Headline feature: Replay backend trace & diff policy (strict | lax | unfenced | default)"),
        ("5", "/chaos", "Run Chaos fault injection at 0%, 10%, 30% rates against backend trace"),
        ("6", "/test", "Run all exported backend trace regression tests in traces/"),
        ("7", "/proxy [start|stop]", "Toggle live local LLM proxy right inside this console (for OpenCode/apps)"),
        ("8", "/key", "Configure Gemini API key (or switch to Groq / Local Ollama / Offline)"),
        ("-", "ctrl+p  |  tab  |  /exit", "Open command palette · cycle agent mode · quit"),
    ]
    for num, cmd, desc in rows:
        tbl.add_row(num, cmd, desc)

    console.print(Panel(tbl, title="[bold #e87040]HiveGate Backend Commands[/]", border_style="#3a3a42", box=box.ROUNDED))


def render_audit_result(console: Console, data: dict[str, Any]) -> None:
    scan = data.get("scan") or {}
    pol = scan.get("policy") or {}
    routes = scan.get("routes") or []
    comps = scan.get("components") or []
    grounding = data.get("grounding_check") or {}

    if scan:
        route_preview = ", ".join(f"{r['method']} {r['path']}" for r in routes[:6])
        if len(routes) > 6:
            route_preview += f" (+{len(routes) - 6} more)"
        rule_names = ", ".join(r["name"] for r in (pol.get("rules") or [])) or "default allow"
        g_score = grounding.get("grounding_score", 1.0)
        g_lat_ms = grounding.get("latency_ms", 0.0)
        console.print(
            Panel(
                f"[bold #f0f0f4]Workspace:[/] {scan.get('workspace', '')}  "
                f"([bold #e87040]{scan.get('files_scanned', 0)}[/] backend Python modules scanned)\n"
                f"[bold #f0f0f4]Backend Routes Verified:[/] [bold #43d17d]{len(routes)}[/]  [dim]({route_preview})[/]\n"
                f"[bold #f0f0f4]Swarm & Guardrail Modules:[/] [bold #e87040]{len(comps)}[/]  ·  "
                f"[bold #f0f0f4]Active Policy Rules:[/] [bold #43d17d]{pol.get('rules_count', 0)}[/] [dim]({rule_names})[/]\n"
                f"[bold #f0f0f4]Inline Grounding Verifier:[/] score=[bold #43d17d]{g_score}[/] ({g_lat_ms} ms)",
                title="[bold #e87040]Backend Workspace & Control-Plane Scan[/]",
                border_style="#3a3a42",
                box=box.ROUNDED,
            )
        )

    d = data.get("direct") or {}
    g = data.get("gateway") or {}
    d_lat = d.get("latency_ms") or {}
    g_lat = g.get("latency_ms") or {}

    tbl = Table(
        title="[bold #f0f0f4]Measured Backend Verification: Unguarded Backend vs. HiveGate Pipeline[/]",
        box=box.ROUNDED,
        border_style="#3a3a42",
        expand=True,
    )
    tbl.add_column("Backend Invariant", style="bold #d0d0d8")
    tbl.add_column("Unguarded Direct Backend", style="bold #ff5c8a", justify="right")
    tbl.add_column("Verified HiveGate Pipeline", style="bold #43d17d", justify="right")

    d_rate = f"{round(float(d.get('success_rate', 0)) * 100, 1)}% ({d.get('successful', 0)}/{d.get('client_calls', 0)})"
    guarded = int(g.get("depth_denied", 0)) + int(g.get("policy_denied", 0)) + int(g.get("approval_pending", 0))
    valid_tot = max(1, int(g.get("client_calls", 1)) - guarded)
    g_pct = min(100.0, round((int(g.get("successful", 0)) / valid_tot) * 100, 1))
    g_rate = f"{g_pct}% ({g.get('successful', 0)} ok · {guarded} guarded)"

    tbl.add_row("Valid Call Completion", d_rate, g_rate)
    tbl.add_row("Overload Errors (HTTP 429)", str(d.get("upstream_errors", 0)), str(g.get("upstream_errors", 0)))
    tbl.add_row("Lost Concurrent Writes", f"{d.get('lost_updates', 0)} (final={d.get('final_value', '?')})", f"{g.get('lost_updates', 0)} (final={g.get('final_value', '?')})")
    tbl.add_row("Backend Calls / Avoided", f"{d.get('backend_calls', 0)} / 0 saved", f"{g.get('backend_calls', 0)} / {g.get('calls_avoided', 0)} saved ({g.get('deduplicated', 0)} dedup)")
    tbl.add_row("Peak Backend Concurrency", str(d.get("peak_upstream_concurrency", 0)), f"{g.get('peak_upstream_concurrency', 0)} (capped)")
    tbl.add_row("Latency (p50 / p99)", f"{d_lat.get('p50', 0)} ms / {d_lat.get('p99', 0)} ms", f"{g_lat.get('p50', 0)} ms / {g_lat.get('p99', 0)} ms")
    tbl.add_row("Unauthorized Mutations", f"{d.get('destructive_allowed', 0)} ran unchecked!", f"0 ({g.get('policy_denied', 0)} denied · {g.get('approval_pending', 0)} paused · {g.get('depth_denied', 0)} loop-stopped)")

    console.print(tbl)

    tid = data.get("trace_id") or g.get("trace_id")
    if tid:
        console.print(f"[dim]Verified backend trace recorded:[/] [bold #e87040]{tid}[/] — type [bold white]/replay strict[/] or [bold white]/chaos[/] next.\n")


def render_discovered_agents(console: Console, summary: dict[str, Any]) -> None:
    components = summary.get("components") or []
    routes = summary.get("routes") or []
    llm_sites = summary.get("llm_call_sites") or []
    live_agents = summary.get("agents") or []

    if components:
        comp_tbl = Table(
            title=f"[bold #f0f0f4]Backend Swarm & Control-Plane Modules Discovered ({len(components)} modules · {len(routes)} routes)[/]",
            box=box.ROUNDED,
            border_style="#3a3a42",
            expand=True,
        )
        comp_tbl.add_column("Module / Class", style="bold #e87040", no_wrap=True)
        comp_tbl.add_column("Role", style="bold white")
        comp_tbl.add_column("Category", style="#43d17d")
        comp_tbl.add_column("Source Location", style="#8a8a92")
        comp_tbl.add_column("Exposed Operations", style="#d0d0d8")

        for c in components:
            comp_tbl.add_row(
                str(c.get("name", "")),
                str(c.get("role", "")),
                str(c.get("category", "")),
                str(c.get("file", "")),
                ", ".join(c.get("methods") or []) or "-",
            )
        console.print(comp_tbl)

    if llm_sites:
        providers = sorted({s["provider"] for s in llm_sites})
        console.print(
            f"[dim]Outbound LLM provider bindings detected in backend:[/] [bold #e87040]{', '.join(providers)}[/] "
            f"({len(llm_sites)} endpoint binding(s))"
        )

    if live_agents:
        tbl = Table(
            title=f"[bold #f0f0f4]Live Intercepted Proxy Traffic ({summary.get('total_hidden_agents', len(live_agents))} agents · {summary.get('total_calls_observed', 0)} calls)[/]",
            box=box.ROUNDED,
            border_style="#3a3a42",
            expand=True,
        )
        tbl.add_column("Fingerprint ID", style="#e87040", no_wrap=True)
        tbl.add_column("Inferred Role", style="bold white")
        tbl.add_column("Calls (Burst)", justify="right")
        tbl.add_column("Declared / Emitted Tools", style="#43d17d")
        tbl.add_column("Risk Flags")

        for a in live_agents:
            decl = ", ".join(a.get("declared_tools") or []) or "-"
            emit = ", ".join(f"{k}×{v}" for k, v in (a.get("emitted_tool_calls") or {}).items())
            tools_cell = f"{decl}\n[dim]emitted: {emit}[/]" if emit else decl
            flags = a.get("risk_flags") or []
            tbl.add_row(
                str(a.get("fingerprint_id", "")),
                f"{a.get('role', '')} [dim]({a.get('provider_format', '')})[/]",
                f"{a.get('call_count', 0)} (peak {a.get('peak_concurrency', 1)}×)",
                tools_cell,
                ", ".join(flags) or "[green]ok[/]",
            )
        console.print(tbl)









def render_replay_diff(console: Console, diff: dict[str, Any], preset_label: str) -> None:
    summary = diff.get("summary", "")
    m = diff.get("metrics_diff") or {}
    console.print(Panel(
        f"[bold #111113 on #e87040] {summary} [/]\n\n"
        f"  [bold]Preset:[/] {preset_label}    "
        f"[bold]Newly Blocked:[/] [#ff5c8a]{len(diff.get('newly_blocked') or [])}[/]    "
        f"[bold]Newly Allowed:[/] [#43d17d]{len(diff.get('newly_allowed') or [])}[/]    "
        f"[bold]Lost Writes:[/] {m.get('lost_writes', {}).get('before', 0)} → [bold]{m.get('lost_writes', {}).get('after', 0)}[/]    "
        f"[bold]429s:[/] {m.get('errors_429', {}).get('before', 0)} → {m.get('errors_429', {}).get('after', 0)}",
        title="[bold #e87040]Policy Replay & Diff Result[/]",
        border_style="#e87040",
        box=box.ROUNDED,
    ))

    changes = diff.get("decision_changes") or []
    if changes:
        tbl = Table(box=box.SIMPLE, show_header=True, header_style="bold #e87040", expand=True)
        tbl.add_column("Seq", width=5)
        tbl.add_column("Agent")
        tbl.add_column("Tool")
        tbl.add_column("Before", style="#d8b44c")
        tbl.add_column("After")
        tbl.add_column("Rule")
        for c in changes[:15]:
            after_style = "bold #ff5c8a" if c.get("change") == "newly_blocked" else "bold #43d17d"
            tbl.add_row(
                f"#{c.get('seq')}",
                f"{c.get('agent_id')} (d={c.get('depth', 0)})",
                str(c.get("tool", "")),
                str(c.get("before_decision", "")),
                f"[{after_style}]{c.get('after_decision', '')}[/]",
                str(c.get("after_rule") or c.get("before_rule") or "-"),
            )
        console.print(tbl)









def render_chaos_matrix(console: Console, matrix: dict[str, Any]) -> None:
    pts = matrix.get("points") or []
    headline = matrix.get("headline", "")
    lines: list[str] = [f"[bold white]{headline}[/]\n[dim]{matrix.get('inspiration', '')}[/]\n"]

    for pt in pts:
        rate = pt.get("fault_rate_pct", 0)
        exp_pct = float(pt.get("exposed_survival_pct", 0.0))
        gat_pct = float(pt.get("gated_survival_pct", 0.0))
        exp_bars = int(round(exp_pct / 4.0))
        gat_bars = int(round(gat_pct / 4.0))
        exp_bar_str = "█" * exp_bars + "░" * (25 - exp_bars)
        gat_bar_str = "█" * gat_bars + "░" * (25 - gat_bars)
        lines.append(
            f"[bold #e87040]{rate:>2}% Faults[/]  [dim](injected={pt.get('faults_injected', 0)}, retries={pt.get('retries_triggered', 0)}, amp={pt.get('retry_amplification', 1.0)}x)[/]\n"
            f"  Exposed : [#ff5c8a]{exp_bar_str}[/] [bold #ff5c8a]{exp_pct:>5.1f}%[/]  (lost writes: {pt.get('exposed_lost_writes', 0)})\n"
            f"  Gated   : [#43d17d]{gat_bar_str}[/] [bold #43d17d]{gat_pct:>5.1f}%[/]  (lost writes: {pt.get('gated_lost_writes', 0)})\n"
        )

    console.print(Panel("\n".join(lines).rstrip(), title="[bold #e87040]Chaos Mode Survival Chart (0% · 10% · 30% Faults)[/]", border_style="#3a3a42", box=box.ROUNDED))


def render_regression_results(console: Console, results: list[dict[str, Any]]) -> None:
    tbl = Table(title="[bold #f0f0f4]Exported Trace Regression Test Suite[/]", box=box.ROUNDED, border_style="#3a3a42", expand=True)
    tbl.add_column("Status", width=8)
    tbl.add_column("Test ID", style="#e87040")
    tbl.add_column("Guardrail")
    tbl.add_column("Lost Writes", justify="right")
    tbl.add_column("429s", justify="right")
    tbl.add_column("Assertions", justify="right")

    for r in results:
        out = r.get("outcome") or {}
        st = "[bold #43d17d]PASS[/]" if r.get("passed") else "[bold #ff5c8a]FAIL[/]"
        tbl.add_row(
            st,
            str(r.get("test_id", "")),
            str(r.get("guardrail", "")),
            str(out.get("lost_writes", 0)),
            str(out.get("upstream_errors_429", 0)),
            str(len(r.get("checked_assertions") or [])),
        )
    console.print(tbl)








def render_doctor_report(console: Console, report: dict[str, Any]) -> None:
    """Render `hivegate doctor` checks & live LLM provider status in OpenCode-style dark panels."""
    tbl = Table(
        title="[bold #f0f0f4]HiveGate Doctor · System & Secret Hygiene[/]",
        box=box.ROUNDED,
        border_style="#3a3a42",
        expand=True,
    )
    tbl.add_column("Status", width=8)
    tbl.add_column("Check", style="bold #f0f0f4", width=20)
    tbl.add_column("Details", style="#b4b4bc")

    for chk in report.get("checks", []):
        st = "[bold #43d17d]OK[/]" if chk.get("ok") else "[bold #ff5c8a]WARN[/]"
        tbl.add_row(st, str(chk.get("name", "")), str(chk.get("detail", "")))
    console.print(tbl)

    ptbl = Table(
        title="[bold #e87040]LLM Providers (Active: "
        + f"{report.get('active_provider', 'offline')} / {report.get('active_model', '-')})[/]",
        box=box.ROUNDED,
        border_style="#3a3a42",
        expand=True,
    )
    ptbl.add_column("Provider", style="bold #f0f0f4", width=12)
    ptbl.add_column("State", width=14)
    ptbl.add_column("HTTP", justify="right", width=8)
    ptbl.add_column("Latency", justify="right", width=10)
    ptbl.add_column("Model / Note", style="#b4b4bc")

    for name, info in (report.get("providers") or {}).items():
        st = str(info.get("status", "unknown"))
        color = "#43d17d" if st in {"ok", "configured"} else ("#e87040" if st == "degraded" else "#7c7c84")
        http_s = str(info.get("http_status") or "-")
        lat_s = f"{info['latency_ms']}ms" if info.get("latency_ms") else "-"
        note = str(info.get("model") or info.get("detail") or "")
        ptbl.add_row(name, f"[bold {color}]{st}[/]", http_s, lat_s, note)
    console.print(ptbl)

    warnings = report.get("warnings") or []
    if warnings:
        console.print(
            Panel(
                "\n".join(f"[bold #e87040]![/] {w}" for w in warnings),
                title="[bold #e87040]Recommendations[/]",
                border_style="#e87040",
                box=box.ROUNDED,
            )
        )


def render_hivebots_summary(
    console: Console,
    manifest: dict[str, Any],
    proposal_id: str | None,
    dogfood_stats: dict[str, Any] | None = None,
) -> None:
    """Render HiveBots swarm roster, findings table, and shadow proposal banner in dark Rich style."""
    from hivebots.models import SWARM_PERSONAS

    s = manifest.get("swarm") or {}
    roster_parts = [
        f"[bold #e87040]{n}x[/] {SWARM_PERSONAS.get(role, {}).get('name', role)} [dim]({SWARM_PERSONAS.get(role, {}).get('agent_id', role)})[/]"
        for role, n in (s.get("bots") or {}).items()
        if role != "orchestrator"
    ]

    summary_lines = [
        f"[bold #f0f0f4]Orchestrator:[/] [bold #e87040]QueenGate[/] [dim](agent:queengate:main)[/]",
        f"[bold #f0f0f4]Swarm Roster:[/] " + (", ".join(roster_parts) or "standby"),
        f"[bold #f0f0f4]Result:[/] Scanned [bold]{s.get('files_scanned', 0)}[/] files → "
        f"[bold #e87040]{s.get('findings', 0)}[/] finding(s) · "
        f"[bold #43d17d]{s.get('fixes_verified', 0)}[/] fix(es) verified · "
        f"[bold]{len(manifest.get('unfixed') or [])}[/] need attention",
        f"[bold #f0f0f4]CombGate Tests:[/] [dim]{s.get('tests', 'skipped')}[/]",
    ]
    if dogfood_stats and dogfood_stats.get("calls", 0) > 0:
        summary_lines.append(
            f"[bold #f0f0f4]GatewayRuntime Dogfood:[/] calls={dogfood_stats['calls']} · "
            f"deduped={dogfood_stats['deduped']} · tokens={dogfood_stats['total_tokens']} · "
            f"cost=${dogfood_stats['estimated_cost_usd']:.5f}"
        )
    if proposal_id:
        summary_lines.append(
            f"\n[bold #43d17d]Proposal {proposal_id} is PENDING[/] [dim](shadow folder ready; live code untouched)[/]\n"
            f"  [bold #e87040]/chat {proposal_id}[/] · [bold #e87040]/show {proposal_id}[/] · "
            f"[bold #e87040]/approve {proposal_id} --yes[/] · [bold #e87040]/apply {proposal_id}[/]"
        )

    console.print(
        Panel(
            "\n".join(summary_lines),
            title="[bold #e87040]QueenGate · HiveBots Autonomous Fix Swarm[/]",
            border_style="#e87040",
            box=box.ROUNDED,
        )
    )

    findings = manifest.get("findings") or []
    if findings:
        fixed_ids = {fid for fm in (manifest.get("files") or {}).values() for fid in fm.get("applied", [])}
        ftbl = Table(box=box.ROUNDED, border_style="#3a3a42", expand=True)
        ftbl.add_column("ID", style="#e87040", width=8)
        ftbl.add_column("State", width=8)
        ftbl.add_column("Severity", width=10)
        ftbl.add_column("Location", style="bold #f0f0f4")
        ftbl.add_column("Issue", style="#b4b4bc")
        for f in findings[:20]:
            is_fixed = f.get("id") in fixed_ids
            st = "[bold #43d17d]FIXED[/]" if is_fixed else "[bold #ff5c8a]TODO[/]"
            sev = str(f.get("severity", "medium"))
            sev_c = "#ff5c8a" if sev == "high" else ("#e87040" if sev == "medium" else "#7c7c84")
            ftbl.add_row(
                str(f.get("id", "")),
                st,
                f"[bold {sev_c}]{sev}[/]",
                f"{f.get('file')}:{f.get('line')}",
                str(f.get("title", "")),
            )
        console.print(ftbl)


def render_proof_card(console: Console, heal_result: dict[str, Any]) -> None:
    """Render the mathematical Before vs. After Replay + 30% Chaos Proof Card in dark TUI style."""
    pc = heal_result.get("proof_card") or {}
    pid = heal_result.get("proposal_id")
    status = str(heal_result.get("status", "unknown")).upper()

    if not pc.get("executed"):
        console.print(
            Panel(
                f"[bold #e87040]Status:[/] {status}\n"
                f"[dim]Replay proof skipped: {pc.get('reason', 'no ASGI app loaded')}[/]",
                title="[bold #e87040]HiveGate Trace-to-Fix[/]",
                border_style="#3a3a42",
                box=box.ROUNDED,
            )
        )
        return

    b = pc["before"]
    a = pc["after_clean"]
    c = pc["chaos"]
    verdict_badge = "[bold #43d17d]PROVEN[/]" if pc.get("proven") else "[bold #e87040]UNPROVEN[/]"

    tbl = Table(
        title=f"[bold #f0f0f4]Trace-to-Fix Proof Card · {verdict_badge} · pass^{c['pass_k_total']} = {c['pass_k_passed']}/{c['pass_k_total']}[/]",
        box=box.ROUNDED,
        border_style="#43d17d" if pc.get("proven") else "#e87040",
        expand=True,
    )
    tbl.add_column("Metric", style="bold #f0f0f4")
    tbl.add_column("Before (Unpatched)", justify="right", style="#ff5c8a")
    tbl.add_column("After (Shadow Patch)", justify="right", style="bold #43d17d")
    tbl.add_row("HTTP 5xx Crashes", str(b["http_5xx"]), str(a["http_5xx"]))
    tbl.add_row("Lost Concurrent Writes", str(b["lost_writes"]), str(a["lost_writes"]))
    tbl.add_row("429 Overload Errors", str(b["http_429"]), str(a["http_429"]))
    tbl.add_row("p99 Latency", f"{b['p99_latency_ms']} ms", f"{a['p99_latency_ms']} ms")
    tbl.add_row(f"{c['fault_rate_pct']}% Chaos Survival (avg)", "—", f"{c['avg_survival_pct']}% ({c['pass_k_passed']}/{c['pass_k_total']})")
    console.print(tbl)

    footer_lines: list[str] = []
    es = heal_result.get("edge_shield")
    if es:
        sh = es["shield"]
        rv = es["replay_verification"]
        st = f"HOT-RELOADED ({es['reload_latency_ms']}ms)" if es.get("hot_reloaded") else "VERIFIED (0 healthy regressions)"
        footer_lines.append(
            f"[bold #e87040]Layer 1 Edge Shield:[/] [bold]{sh['shield_id']}[/] ({sh['kind']}) · [bold #43d17d]{st}[/]\n"
            f"  [dim]{rv['summary']} · {es['yaml_path']}[/]"
        )
    if pc.get("regression_test"):
        footer_lines.append(f"[bold #f0f0f4]Permanent Regression Test:[/] [dim]{pc['regression_test']}[/]")
    if pid:
        footer_lines.append(
            f"[bold #43d17d]Layer 2 Shadow Proposal:[/] [bold]{pid}[/]  "
            f"[dim](use /chat {pid} · /show {pid} · /approve {pid} --yes · /apply {pid})[/]"
        )
    if footer_lines:
        console.print(Panel("\n".join(footer_lines), border_style="#3a3a42", box=box.ROUNDED))
