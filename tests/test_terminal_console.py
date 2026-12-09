"""test_terminal_console.py — Tests for the interactive HiveGate Terminal Console (`cli/`)."""

from __future__ import annotations

import io
from unittest.mock import patch

import pytest
from rich.console import Console

from cli.console import HiveGateConsole
from gateway.cli import main as gateway_cli_main


def _make_console() -> tuple[HiveGateConsole, io.StringIO]:
    buf = io.StringIO()
    rich_con = Console(file=buf, force_terminal=False, width=120)
    return HiveGateConsole(console=rich_con), buf


class TestHiveGateTerminalConsole:
    """Verify every interactive slash command inside the HiveGate Terminal Console."""

    def test_help_and_key_and_exit(self) -> None:
        con, buf = _make_console()
        assert con.execute_line("/help") is True
        assert "/audit" in buf.getvalue()
        assert "/replay" in buf.getvalue()

        assert con.execute_line("/key offline") is True
        assert con.llm.status()["provider"] == "offline"

        assert con.execute_line("/key gemini AIza_console_test gemini-2.5-flash") is True
        st = con.llm.status()
        assert st["provider"] == "gemini"
        assert st["model"] == "gemini-2.5-flash"

        assert con.execute_line("/exit") is False

    def test_audit_replay_chaos_and_test_commands(self) -> None:
        con, buf = _make_console()

        # 1. /audit verifies the real backend workspace & gateway pipeline (no demo storefronts)
        assert con.execute_line("/audit") is True
        out = buf.getvalue()
        assert "Backend Workspace & Control-Plane Scan" in out
        assert "Measured Backend Verification" in out
        assert "Aegis Storefront" not in out
        assert con.active_trace_id is not None
        assert con.active_trace_id.startswith("backend-verify-")
        assert len(con.active_records) >= 20

        # 2. /replay strict blocks more calls and prints the 1-line summary
        buf.truncate(0)
        buf.seek(0)
        assert con.execute_line("/replay strict") is True
        out_rep = buf.getvalue()
        assert "Policy Replay & Diff Result" in out_rep
        assert "This policy change blocks" in out_rep

        # 3. /chaos renders 0%, 10%, 30% survival chart
        buf.truncate(0)
        buf.seek(0)
        assert con.execute_line("/chaos") is True
        out_chaos = buf.getvalue()
        assert "Chaos Mode Survival Chart" in out_chaos
        assert "30% Faults" in out_chaos

        # 4. /test runs regression tests cleanly
        buf.truncate(0)
        buf.seek(0)
        assert con.execute_line("/test") is True
        assert "PASS" in buf.getvalue()

    def test_discover_and_background_proxy(self) -> None:
        con, buf = _make_console()
        assert con.execute_line("/discover") is True
        out = buf.getvalue()
        assert "Backend Swarm & Control-Plane Modules Discovered" in out
        assert "GatewayRuntime" in out
        assert "PolicyEngine" in out
        assert "HiddenAgentFingerprinter" in out
        assert "Aegis Storefront" not in out

        # Start & stop live background proxy inside the console
        assert con.execute_line("/proxy start 0") is True
        assert con.proxy_url is not None
        assert con.execute_line("/proxy stop") is True
        assert con.proxy_url is None

    def test_bare_hivegate_command_launches_console(self) -> None:
        with patch("cli.console.launch_console", return_value=0) as mock_launch:
            code = gateway_cli_main([])
            assert code == 0
            mock_launch.assert_called_once()

    def test_opencode_style_hero_screen_and_natural_language(self) -> None:
        from cli.panels import render_home_screen

        con, buf = _make_console()
        render_home_screen(
            con.console,
            version="0.2.1",
            llm_status=con.llm.status(),
            active_trace_id=con.active_trace_id,
            record_count=len(con.active_records),
            proxy_url=None,
            mode_name=con.current_mode,
            show_palette=True,
        )
        hero = buf.getvalue()
        assert "Ask anything..." in hero
        assert "shift+tab agents" in hero
        assert "ctrl+p commands" in hero
        assert "Command Palette" in hero

        # Mode cycling & natural language routing ("Fix broken tests" -> /test)
        buf.truncate(0)
        buf.seek(0)
        assert con.execute_line("/mode") is True
        assert con.current_mode == "Discover"
        assert con.execute_line("Fix broken tests") is True
        assert "PASS" in buf.getvalue()
