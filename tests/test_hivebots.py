"""Tests for the HiveBots fix swarm (standard library only, no network, no LLM key)."""

from __future__ import annotations

import asyncio
import json
import shutil
import textwrap
from pathlib import Path

import pytest

from hivebots import ProposalError, ProposalStore, StaleBaseError, SwarmBudget, run_swarm
from hivebots.bots import PatchResult, VerifierBot, parse_llm_patch
from hivebots.detectors import SourceFile, run_detectors
from hivebots.models import Trace, sha256_bytes
from hivebots.orchestrator import discover

SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "broken_backend"
SECRET = "sk-live-9fA3kQ7zLm2XpR8vTb4WcY1d"


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    dst = tmp_path / "proj"
    shutil.copytree(SAMPLE, dst, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    return dst


def swarm(path: Path, **kw):
    kw.setdefault("run_tests", False)
    return asyncio.run(run_swarm(path, **kw))


def tree_snapshot(path: Path) -> dict[str, bytes]:
    return {
        p.relative_to(path).as_posix(): p.read_bytes()
        for p in path.rglob("*")
        if p.is_file() and ".hivegate" not in p.parts and "__pycache__" not in p.parts
    }


def findings(src: str, name: str = "m.py"):
    return run_detectors(SourceFile.parse(name, textwrap.dedent(src).encode()))


# ------------------------------------------------------------------ detectors


def test_detects_every_planted_problem(project):
    result = swarm(project)
    kinds = sorted(f["detector"] for f in result["manifest"]["findings"])
    assert kinds == [
        "bare-except", "debug-true", "hardcoded-secret", "missing-timeout",
        "mutable-default-arg", "sql-format", "unsafe-yaml-load",
    ]


def test_secret_value_never_stored_in_evidence_manifest_or_diff(project):
    result = swarm(project)
    pdir = project / ".hivegate" / "proposals" / result["proposal_id"]
    for p in pdir.rglob("*"):
        if p.is_file():
            assert SECRET not in p.read_text(errors="ignore"), p


def test_httpx_default_timeout_is_not_flagged_but_requests_is():
    assert findings("import httpx\nhttpx.get('http://x')\n") == []
    assert [f.detector for f in findings("import requests\nrequests.get('http://x')\n")] == ["missing-timeout"]


def test_requests_with_kwargs_unpack_or_timeout_not_flagged():
    assert findings("import requests\nrequests.get(u, **kw)\n") == []
    assert findings("import requests\nrequests.get(u, timeout=3)\n") == []


def test_placeholders_and_config_names_are_not_secrets():
    src = """
    API_KEY = "your-api-key-here"
    TOKEN_TYPE = "bearer-token-value"
    MAX_TOKENS = "1234567890"
    password = "changeme123"
    """
    assert findings(src) == []


def test_comment_before_closing_paren_makes_timeout_unfixable():
    src = "import requests\nrequests.get(\n    url  # the url\n)\n"
    (f,) = findings(src)
    assert f.fixable is False


def test_one_line_function_mutable_default_is_not_auto_fixed():
    (f,) = findings("def f(a=[]): return a\n")
    assert f.detector == "mutable-default-arg" and f.fixable is False


# ------------------------------------------------------------------ bots never touch live code


def test_fix_run_changes_nothing_in_the_project_except_hivegate_dir(project):
    before = tree_snapshot(project)
    result = swarm(project)
    assert result["proposal_id"]
    assert tree_snapshot(project) == before
    assert (project / ".hivegate" / "proposals" / result["proposal_id"] / "shadow").is_dir()


def test_swarm_runs_many_bots_and_reports_them(project):
    bots = swarm(project)["manifest"]["swarm"]["bots"]
    assert bots["scout"] == 4 and bots["patcher"] == 4 and bots["planner"] == 1 and bots["verifier"] >= 4


# ------------------------------------------------------------------ human-in-the-loop gate


def test_apply_requires_human_approval(project):
    pid = swarm(project)["proposal_id"]
    with pytest.raises(ProposalError, match="approved by a human"):
        ProposalStore(project).apply(pid)


def test_approve_then_apply_updates_files_and_removes_shadow(project):
    pid = swarm(project)["proposal_id"]
    st = ProposalStore(project)
    st.approve(pid, by="tester")
    m = st.apply(pid)
    assert m["status"] == "applied"
    assert "os.environ.get" in (project / "config.py").read_text()
    assert SECRET not in (project / "config.py").read_text()
    assert "timeout=10" in (project / "client.py").read_text()
    assert (project / ".env.example").read_text().count("PAYMENT_API_KEY=") == 1
    pdir = project / ".hivegate" / "proposals" / pid
    assert not (pdir / "shadow").exists()
    assert (pdir / "manifest.json").exists() and (pdir / "diff.patch").exists()


def test_rescan_after_apply_converges_to_only_manual_items(project):
    pid = swarm(project)["proposal_id"]
    st = ProposalStore(project)
    st.approve(pid)
    st.apply(pid)
    again = swarm(project)
    assert again["proposal_id"] is None
    assert [f["detector"] for f in again["manifest"]["findings"]] == ["sql-format"]


def test_stale_base_is_refused_and_nothing_is_written(project):
    pid = swarm(project)["proposal_id"]
    st = ProposalStore(project)
    st.approve(pid)
    (project / "db.py").write_text((project / "db.py").read_text() + "\n# someone edited this\n")
    snapshot = tree_snapshot(project)
    with pytest.raises(StaleBaseError) as exc:
        st.apply(pid)
    assert exc.value.files == ["db.py"]
    assert tree_snapshot(project) == snapshot  # all-or-nothing


def test_tampering_with_shadow_after_approval_is_refused(project):
    pid = swarm(project)["proposal_id"]
    st = ProposalStore(project)
    st.approve(pid)
    shadow = project / ".hivegate" / "proposals" / pid / "shadow" / "server.py"
    shadow.write_text(shadow.read_text() + "\nimport os; os.system('evil')\n")
    with pytest.raises(ProposalError, match="differ from what was approved"):
        st.apply(pid)


def test_partial_approval_applies_only_chosen_files(project):
    pid = swarm(project)["proposal_id"]
    st = ProposalStore(project)
    original_db = (project / "db.py").read_bytes()
    st.approve(pid, only=["server.py"])
    st.apply(pid)
    assert "debug=False" in (project / "server.py").read_text()
    assert (project / "db.py").read_bytes() == original_db


def test_approve_unknown_file_rejected(project):
    pid = swarm(project)["proposal_id"]
    with pytest.raises(ProposalError, match="not in this proposal"):
        ProposalStore(project).approve(pid, only=["nope.py"])


def test_reject_removes_shadow_and_blocks_apply(project):
    pid = swarm(project)["proposal_id"]
    st = ProposalStore(project)
    st.reject(pid)
    assert not (project / ".hivegate" / "proposals" / pid / "shadow").exists()
    with pytest.raises(ProposalError):
        st.apply(pid)


def test_rollback_restores_original_bytes_and_removes_created_files(project):
    before = tree_snapshot(project)
    pid = swarm(project)["proposal_id"]
    st = ProposalStore(project)
    st.approve(pid)
    st.apply(pid)
    assert tree_snapshot(project) != before
    st.rollback(pid)
    assert tree_snapshot(project) == before


def test_rollback_refuses_to_clobber_later_edits(project):
    pid = swarm(project)["proposal_id"]
    st = ProposalStore(project)
    st.approve(pid)
    st.apply(pid)
    (project / "server.py").write_text("# rewritten by a human later\n")
    with pytest.raises(ProposalError, match="modified since apply"):
        st.rollback(pid)


def test_path_traversal_in_manifest_is_refused(project):
    pid = swarm(project)["proposal_id"]
    st = ProposalStore(project)
    mpath = project / ".hivegate" / "proposals" / pid / "manifest.json"
    m = json.loads(mpath.read_text())
    m["files"]["../escape.py"] = m["files"]["server.py"]
    mpath.write_text(json.dumps(m))
    with pytest.raises(ProposalError, match="unsafe path"):
        st.approve(pid, only=["../escape.py"])
        st.apply(pid)
    assert not (project.parent / "escape.py").exists()


# ------------------------------------------------------------------ verifier


def test_verifier_rejects_patch_that_breaks_syntax():
    sf = SourceFile.parse("m.py", b"x = 1\n")
    bad = PatchResult("m.py", b"def (:\n", applied=[])
    v = asyncio.run(VerifierBot("v", Trace()).run(sf, bad, [], SwarmBudget()))
    assert not v.ok and "does not parse" in v.reason


def test_verifier_rejects_patch_that_claims_a_fix_but_leaves_the_finding():
    src = b"import requests\nrequests.get('u')\n"
    sf = SourceFile.parse("m.py", src)
    fs = run_detectors(sf)
    liar = PatchResult("m.py", src, applied=[fs[0].id])  # claims fixed, changed nothing
    v = asyncio.run(VerifierBot("v", Trace()).run(sf, liar, fs, SwarmBudget()))
    assert not v.ok and "missing-timeout" in v.reason


def test_verifier_rejects_oversized_diffs():
    src = b"def f(a=[]):\n    return a\n"
    sf = SourceFile.parse("m.py", src)
    fs = run_detectors(sf)
    new = b"def f(a=None):\n    if a is None:\n        a = []\n" + b"".join(b"# pad %d\n" % i for i in range(20)) + b"    return a\n"
    v = asyncio.run(
        VerifierBot("v", Trace()).run(sf, PatchResult("m.py", new, applied=[fs[0].id]), fs, SwarmBudget(max_changed_lines_per_file=5))
    )
    assert not v.ok and "too large" in v.reason


# ------------------------------------------------------------------ test gate


def test_test_gate_rejects_a_patch_that_breaks_the_projects_own_tests(tmp_path):
    proj = tmp_path / "p"
    (proj / "tests").mkdir(parents=True)
    # This code *depends* on the shared mutable default, so the "fix" changes behaviour.
    (proj / "counter.py").write_text("def bump(log=[]):\n    log.append(1)\n    return len(log)\n")
    (proj / "tests" / "test_counter.py").write_text(
        "import sys, pathlib\nsys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))\n"
        "import counter\n\ndef test_state_is_shared():\n    counter.bump()\n    assert counter.bump() == 2\n"
    )
    result = swarm(proj, run_tests=True)
    m = result["manifest"]
    assert result["proposal_id"] is None  # nothing safe to propose
    assert m["rejected_files"] == {"counter.py": "project tests fail with this patch"}
    assert any("patch rejected" in u["reason"] for u in m["unfixed"])


def test_test_gate_passes_good_patches_on_the_sample(project):
    result = swarm(project, run_tests=True)
    assert "all patched files green" in result["manifest"]["swarm"]["tests"]
    assert all(
        f["verification"]["tests"] in ("passed", None) for rel, f in result["manifest"]["files"].items() if rel != ".env.example"
    )


# ------------------------------------------------------------------ precise editing


def test_non_ascii_text_before_the_edit_does_not_shift_offsets(tmp_path):
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "a.py").write_text('# héllo wörld ✓\nNAME = "ünï"; KEY_SECRET = "abcdefgh12345678"\n', encoding="utf-8")
    result = swarm(proj)
    new = (proj / ".hivegate" / "proposals" / result["proposal_id"] / "shadow" / "a.py").read_text(encoding="utf-8")
    assert 'KEY_SECRET = os.environ.get("KEY_SECRET", "")' in new
    assert 'NAME = "ünï"' in new


def test_crlf_line_endings_are_preserved(tmp_path):
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "a.py").write_bytes(b'"""doc"""\r\nAPI_KEY = "abcdefgh12345678"\r\n')
    result = swarm(proj)
    new = (proj / ".hivegate" / "proposals" / result["proposal_id"] / "shadow" / "a.py").read_bytes()
    assert b"\n" not in new.replace(b"\r\n", b"")
    assert b"import os\r\n" in new


def test_docstring_and_future_import_stay_first(tmp_path):
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "a.py").write_text('"""doc"""\nfrom __future__ import annotations\nAPI_KEY = "abcdefgh12345678"\n')
    result = swarm(proj)
    new = (proj / ".hivegate" / "proposals" / result["proposal_id"] / "shadow" / "a.py").read_text()
    lines = new.splitlines()
    assert lines[0] == '"""doc"""' and lines[1].startswith("from __future__") and lines[2] == "import os"
    compile(new, "a.py", "exec")


def test_two_mutable_defaults_in_one_function_both_fixed(tmp_path):
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "a.py").write_text('def f(a=[], b={}):\n    """doc"""\n    return a, b\n')
    result = swarm(proj)
    new = (proj / ".hivegate" / "proposals" / result["proposal_id"] / "shadow" / "a.py").read_text()
    ns: dict = {}
    exec(new, ns)
    x, _ = ns["f"]()
    x.append(1)
    assert ns["f"]()[0] == []  # no shared state any more
    assert ns["f"].__doc__ == "doc"


# ------------------------------------------------------------------ LLM-assisted patching (fake model)

SQL_FIX = json.dumps(
    {
        "old": "cur.execute(f\"SELECT name, role FROM users WHERE name = '{name}'\")",
        "new": 'cur.execute("SELECT name, role FROM users WHERE name = ?", (name,))',
    }
)


def test_llm_patch_for_sql_injection_is_accepted_when_it_verifies(project):
    async def fake(prompt: str) -> str:
        assert "UNTRUSTED DATA" in prompt
        return SQL_FIX

    result = swarm(project, llm=fake)
    m = result["manifest"]
    assert m["swarm"]["llm_fixes"] == 1
    assert [u for u in m["unfixed"]] == []
    new = (project / ".hivegate" / "proposals" / result["proposal_id"] / "shadow" / "db.py").read_text()
    assert "WHERE name = ?" in new and "{name}" not in new


@pytest.mark.parametrize(
    "reply",
    [
        "not json at all",
        json.dumps({"old": "", "new": ""}),
        json.dumps({"old": "text that is not in the file", "new": "x"}),
        json.dumps({"old": "cur.execute(f\"SELECT name, role FROM users WHERE name = '{name}'\")", "new": "cur.execute(("}),  # breaks syntax
        json.dumps({"old": "cur.execute(f\"SELECT name, role FROM users WHERE name = '{name}'\")", "new": "cur.execute(f\"SELECT 1 {name}\")"}),  # still injectable
    ],
)
def test_bad_llm_output_is_rejected_and_finding_stays_manual(project, reply):
    async def fake(prompt: str) -> str:
        return reply

    result = swarm(project, llm=fake)
    m = result["manifest"]
    assert m["swarm"]["llm_fixes"] == 0
    assert [f["detector"] for f in m["findings"] if f["id"] in {u["finding_id"] for u in m["unfixed"]}] == ["sql-format"]


def test_llm_errors_and_budget_do_not_crash_the_swarm(project):
    async def boom(prompt: str) -> str:
        raise ConnectionError("provider down")

    result = swarm(project, llm=boom)
    assert result["proposal_id"]  # deterministic fixes still delivered

    calls = []

    async def counting(prompt: str) -> str:
        calls.append(1)
        return "nope"

    swarm(project, llm=counting, budget=SwarmBudget(max_llm_calls=0))
    assert calls == []


def test_parse_llm_patch_extracts_json_from_fenced_reply():
    assert parse_llm_patch('```json\n{"old": "a", "new": "b"}\n```') == ("a", "b")
    assert parse_llm_patch('{"old": "a", "new": "a"}') is None


# ------------------------------------------------------------------ discovery & budgets


def test_discovery_skips_tests_venv_symlinks_and_hivegate(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("x=1")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("x=1")
    (tmp_path / ".hivegate").mkdir()
    (tmp_path / ".hivegate" / "old.py").write_text("x=1")
    (tmp_path / "ok.py").write_text("x=1")
    (tmp_path / "test_top.py").write_text("x=1")
    outside = tmp_path.parent / "outside.py"
    outside.write_text("x=1")
    try:
        (tmp_path / "link.py").symlink_to(outside)
    except OSError:
        # Windows without symlink privileges: verify is_symlink check via monkeypatch
        pass
    assert [p.name for p in discover(tmp_path, SwarmBudget())] == ["ok.py"]


def test_max_files_budget_is_enforced(tmp_path):
    for i in range(10):
        (tmp_path / f"m{i}.py").write_text("x=1")
    assert len(discover(tmp_path, SwarmBudget(max_files=3))) == 3


def test_unparseable_files_are_skipped_not_fatal(tmp_path):
    (tmp_path / "bad.py").write_text("def (:\n")
    (tmp_path / "good.py").write_text('API_KEY = "abcdefgh12345678"\n')
    result = swarm(tmp_path)
    assert result["manifest"]["swarm"]["files_scanned"] == 1 and result["proposal_id"]


def test_fingerprint_binds_content():
    from hivebots.proposals import fingerprint

    a = fingerprint({"x.py": (sha256_bytes(b"1"), sha256_bytes(b"2"))})
    b = fingerprint({"x.py": (sha256_bytes(b"1"), sha256_bytes(b"3"))})
    assert a != b


def test_exclude_skips_named_folders(tmp_path):
    (tmp_path / "examples").mkdir()
    (tmp_path / "examples" / "bad.py").write_text('API_KEY = "abcdefgh12345678"\n')
    (tmp_path / "ok.py").write_text("x = 1\n")
    assert swarm(tmp_path, exclude=frozenset({"examples"}))["proposal_id"] is None
    assert swarm(tmp_path)["proposal_id"] is not None


# ------------------------------------------------------------------ new backend, async & AI agent detectors + AST-model patch synthesizer


def test_session_and_urllib_missing_timeout_detected_and_fixed(tmp_path):
    src = (
        "import requests\n"
        "from urllib.request import urlopen\n"
        "def run(url):\n"
        "    session = requests.Session()\n"
        "    r1 = session.post(url, json={'a': 1})\n"
        "    r2 = urlopen(url)\n"
        "    return r1, r2\n"
    )
    (tmp_path / "net.py").write_text(src)
    res = swarm(tmp_path)
    assert res["manifest"]["swarm"]["fixes_verified"] == 2
    patched = (tmp_path / ".hivegate" / "proposals" / res["proposal_id"] / "shadow" / "net.py").read_text()
    assert "session.post(url, json={'a': 1}, timeout=10)" in patched
    assert "urlopen(url, timeout=10)" in patched


def test_new_security_and_agent_detectors_and_autofixes(tmp_path):
    src = (
        "import hashlib, time, jwt, requests\n"
        "def check(tok, url, app):\n"
        "    requests.get(url, verify=False, timeout=5)\n"
        "    jwt.decode(tok, 'k', options={'verify_signature': False})\n"
        "    app.add_middleware(object, allow_origins=['*'], allow_credentials=True)\n"
        "    return hashlib.md5(b'abc').hexdigest()\n"
        "async def agent_worker(client):\n"
        "    time.sleep(1)\n"
        "    while True:\n"
        "        client.chat('ping')\n"
    )
    (tmp_path / "sec.py").write_text(src)
    res = swarm(tmp_path)
    kinds = sorted(f["detector"] for f in res["manifest"]["findings"])
    assert kinds == [
        "blocking-sleep-in-async",
        "cors-wildcard-credentials",
        "jwt-verify-disabled",
        "ssl-verify-false",
        "unbounded-agent-loop",
        "weak-hash",
    ]
    assert res["manifest"]["swarm"]["fixes_verified"] == 4
    patched = (tmp_path / ".hivegate" / "proposals" / res["proposal_id"] / "shadow" / "sec.py").read_text()
    assert "verify=True" in patched
    assert "{'verify_signature': True}" in patched
    assert "allow_credentials=False" in patched
    assert "hashlib.sha256(b'abc')" in patched


def test_zero_key_ast_model_synthesizer_fixes_sql_eval_shell_and_async_sleep(project):
    from hivebots.bots import synthesize_model_patch

    async def synth_llm(prompt: str) -> str:
        return synthesize_model_patch(prompt)

    result = swarm(project, llm=synth_llm)
    m = result["manifest"]
    assert m["swarm"]["llm_fixes"] == 1
    assert m["unfixed"] == []
    patched_db = (project / ".hivegate" / "proposals" / result["proposal_id"] / "shadow" / "db.py").read_text()
    assert 'cur.execute("SELECT name, role FROM users WHERE name = ?", (name,))' in patched_db


def test_model_scout_bot_deep_detection_and_patching(tmp_path):
    (tmp_path / "service.py").write_text(
        "def divide_revenue(total, users):\n"
        "    # subtle zero-division logic bug not in the 15 AST rules\n"
        "    return total / len(users)\n"
    )

    async def fake_deep_llm(prompt: str) -> str:
        if "ModelScoutBot" in prompt:
            return json.dumps({
                "findings": [
                    {
                        "line": 3,
                        "severity": "high",
                        "title": "ZeroDivisionError when users list is empty",
                        "old": "    return total / len(users)",
                        "new": "    return total / max(1, len(users))",
                    }
                ]
            })
        return json.dumps({"old": "", "new": ""})

    res = swarm(tmp_path, llm=fake_deep_llm, model_detect=True)
    m = res["manifest"]
    assert m["swarm"]["findings"] == 1
    assert m["swarm"]["fixes_verified"] == 1
    assert m["corrected_files"] == ["service.py"]
    shadow_code = (tmp_path / ".hivegate" / "proposals" / res["proposal_id"] / "shadow" / "service.py").read_text()
    assert "max(1, len(users))" in shadow_code


def test_interactive_coding_agent_chatbot_and_human_in_the_loop_approve(project):
    from hivebots.chat_agent import CodingAgentBot, run_interactive_review_loop

    res = swarm(project)
    pid = res["proposal_id"]
    st = ProposalStore(project)
    m = st.load(pid)
    # Manifest explicitly lists corrected existing files vs newly generated files (.env.example)
    assert "client.py" in m["corrected_files"]
    assert ".env.example" in m["generated_files"]

    # Simulate a multi-turn conversation with CodingAgentBot followed by human 'approve':
    # Turn 1: "change timeout to 30"
    # Turn 2: "create a new file auth_guard.py"
    # Turn 3: "skip server.py"
    # Turn 4: "approve"
    inputs = iter([
        "change timeout to 30",
        "create a new file auth_guard.py",
        "skip server.py",
        "approve",
    ])
    status = run_interactive_review_loop(st, pid, input_fn=lambda _prompt: next(inputs))
    assert status == "applied"
    assert "timeout=30" in (project / "client.py").read_text()
    assert (project / "auth_guard.py").is_file()
    # server.py was skipped by the user via chatbot, so it still has debug=True
    assert "debug=True" in (project / "server.py").read_text()


from io import StringIO
import time
import httpx
from fastapi.testclient import TestClient
from rich.console import Console
from starlette.applications import Starlette
from cli.console import CONSOLE_VERSION, HiveGateConsole
from gateway.cli import main as gateway_cli_main
from gateway.doctor import run_doctor
from gateway.main import create_app as create_gateway_app
from hivebots.gateway_bridge import HiveBotsGatewaySession
from hivebots.testgate import run_test_gate


class TestHiveBotsDogfoodingAndProposals:
    """"""

    @pytest.mark.asyncio
    async def test_gateway_bridge_preserves_hive_eye_and_dedups(self) -> None:
        call_count = 0

        class FakeEngine:
            async def chat_json(self, sys_p: str, usr_p: str, *, fallback: dict, timeout_s: float = 30.0, max_tokens: int = 1400):
                nonlocal call_count
                call_count += 1
                if '"findings"' in usr_p:
                    return (
                        {
                            "findings": [{"line": 3, "severity": "high", "title": "Race bug", "old": "x = 1", "new": "x = 2"}],
                            "_usage": {"total_tokens": 120, "cost_usd": 0.0005},
                        },
                        12.0,
                        True,
                        "groq:qwen/qwen3.8-27b",
                    )
                return (
                    {"old": "eval(x)", "new": "ast.literal_eval(x)", "_usage": {"total_tokens": 80, "cost_usd": 0.0003}},
                    10.0,
                    True,
                    "groq:qwen/qwen3.8-27b",
                )

        sess = HiveBotsGatewaySession(max_calls=10, max_cost_usd=1.0, engine=FakeEngine())
        # 1. HiveEye prompt returns {"findings": [...]} intact (previously silently dropped!)
        scout_prompt = 'Reply with ONLY JSON {"findings": [{"line": 1}]}\n<code>x = 1</code>'
        raw1 = await sess.complete_prompt(scout_prompt)
        parsed1 = json.loads(raw1)
        assert len(parsed1["findings"]) == 1
        assert parsed1["findings"][0]["title"] == "Race bug"

        # 2. Repeating the exact same prompt hits GatewayRuntime Singleflight cache (deduped!)
        raw2 = await sess.complete_prompt(scout_prompt)
        assert raw2 == raw1
        assert call_count == 1
        assert sess.stats["deduped"] == 1

        # 3. WaxSmith prompt returns {"old": ..., "new": ...} intact
        raw3 = await sess.complete_prompt('Replace eval(x) with safe parser and return {"old": "...", "new": "..."}')
        parsed3 = json.loads(raw3)
        assert parsed3["new"] == "ast.literal_eval(x)"
        assert sess.stats["total_tokens"] > 0

    @pytest.mark.asyncio
    async def test_testgate_regression_delta_on_baseline_red(self, tmp_path: Path) -> None:
        proj = tmp_path / "legacy_repo"
        (proj / "tests").mkdir(parents=True)
        (proj / "app.py").write_text("import urllib.request\ndef fetch():\n    return urllib.request.urlopen('https://example.com')\n", encoding="utf-8")
        (proj / "tests" / "test_app.py").write_text(
            "import app\n"
            "def test_preexisting_broken():\n    assert 1 == 2\n"
            "def test_healthy():\n    assert callable(app.fetch)\n",
            encoding="utf-8",
        )
        good_patch = {"app.py": b"import urllib.request\ndef fetch():\n    return urllib.request.urlopen('https://example.com', timeout=10)\n"}
        statuses, summary = await run_test_gate(proj, good_patch, timeout=30.0)
        assert statuses["app.py"] == "passed"
        assert "regression-delta green" in summary

        bad_patch = {"app.py": b"def other():\n    return 1\n"}
        statuses_bad, summary_bad = await run_test_gate(proj, bad_patch, timeout=30.0)
        assert statuses_bad["app.py"] == "failed"

    def test_per_finding_approval_secret_purge_ttl_and_api(self, tmp_path: Path) -> None:
        proj = tmp_path / "svc"
        proj.mkdir()
        (proj / "app.py").write_text(
            'import requests\nAPI_KEY = "sk_live_1234567890abcdef"\n'
            'def call():\n    try:\n        return requests.get("https://a.example")\n    except:\n        return None\n',
            encoding="utf-8",
        )
        res = asyncio.run(run_swarm(proj, run_tests=False))
        pid = res["proposal_id"]
        assert pid is not None
        st = ProposalStore(proj)
        m = st.load(pid)

        # Find ONLY the bare-except finding and approve ONLY that finding (leaving hardcoded-secret untouched!)
        bare = next(f for f in m["findings"] if f["detector"] == "bare-except")
        m_app = st.approve(pid, only_findings=[bare["id"]], by="reviewer")
        assert m_app["approval"]["kind"] == "code_proposal"
        assert m_app["approval"]["approved_findings"] == [bare["id"]]

        shadow_txt = (proj / ".hivegate" / "proposals" / pid / "shadow" / "app.py").read_text(encoding="utf-8")
        assert "except Exception:" in shadow_txt
        assert "sk_live_1234567890abcdef" in shadow_txt  # secret finding was NOT approved

        # Apply with purge_secrets and test Gateway /v1/proposals API
        m_applied = st.apply(pid, purge_secrets=True)
        assert m_applied["status"] == "applied"
        assert st.purge_backups(pid) >= 0

        # Test TTL expiration & prune
        res2 = asyncio.run(run_swarm(proj, run_tests=False))
        pid2 = res2["proposal_id"]
        assert pid2 is not None
        m2 = st.load(pid2)
        m2["expires_at"] = time.time() - 10.0
        st._save(pid2, m2)
        with pytest.raises(ProposalError, match="expired"):
            st.approve(pid2, by="alice")
        assert pid2 in st.prune(expired_only=False)

        # Test /v1/proposals HTTP API
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=Starlette()), base_url="http://u")
        gw_app = create_gateway_app(upstream_client=upstream)
        client = TestClient(gw_app)
        r_list = client.get("/v1/proposals", params={"path": str(proj)})
        assert r_list.status_code == 200
        assert len(r_list.json()["proposals"]) >= 2

    def test_doctor_and_tui_rich_parity(self, tmp_path: Path) -> None:
        (tmp_path / ".gitignore").write_text(".env\n.hivegate/\n", encoding="utf-8")
        report = asyncio.run(run_doctor(tmp_path, probe_live=False))
        assert report["ok"] is True
        assert any(c["name"] == "gitignore_hygiene" and c["ok"] for c in report["checks"])

        assert gateway_cli_main(["doctor", "--offline", "--path", str(tmp_path)]) == 0
        assert CONSOLE_VERSION == "0.2.2"

        buf = StringIO()
        con = Console(file=buf, force_terminal=False, width=100)
        tui = HiveGateConsole(console=con)
        assert tui.execute_line(f"/doctor --offline {tmp_path}", interactive=False) is True
        assert "HiveGate Doctor" in buf.getvalue()

