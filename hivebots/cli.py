"""CLI for the fix swarm: fix / proposals / show / approve / apply / reject / rollback.

    hivegate fix ./my-backend          bots scan, plan, patch, verify -> pending proposal
    hivegate show <id>                 review findings + diff
    hivegate approve <id>              human sign-off (optionally --only file.py ...)
    hivegate apply <id>                write approved files into the real folder
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import sys
from pathlib import Path

from .chat_agent import print_proposal_files_banner, run_interactive_review_loop
from .gateway_bridge import HiveBotsGatewaySession
from .models import SWARM_PERSONAS, SwarmBudget, persona_label
from .orchestrator import run_swarm
from .proposals import ProposalError, ProposalStore, find_root

COMMANDS = {
    "fix",
    "heal",
    "watch",
    "proposals",
    "show",
    "approve",
    "apply",
    "reject",
    "rollback",
    "chat",
    "purge-backups",
    "prune",
}


def _store(path: str) -> ProposalStore:
    return ProposalStore(find_root(Path(path)))


def _llm_complete(session: HiveBotsGatewaySession | None = None):
    """Route HiveEye & WaxSmith LLM calls through HiveGate's own GatewayRuntime (dogfooding)."""
    gw_session = session or HiveBotsGatewaySession()
    return gw_session.complete_prompt


def _print_event(e: dict) -> None:
    a = e["action"]
    role = e["role"]
    bot = e["bot"]
    label = persona_label("test-gate" if "comb-gate" in bot else role, bot)
    if role == "scout" and a == "scanned" and e.get("findings"):
        print(f"  [{label}] {e['file']}: {e['findings']} finding(s)")
    elif role == "model-scout" and a == "deep_detected" and e.get("findings"):
        print(f"  [{label}] {e['file']}: {e['findings']} deep model finding(s)")
    elif role == "planner" and a == "planned" and e.get("items"):
        print(f"  [{label}] ranked {e['items']} finding(s) into repair plan")
    elif role == "patcher" and a == "patched":
        print(f"  [{label}] {e['file']}: {e['applied']} fix(es) drafted")
    elif role == "verifier" and a in ("verified", "rejected"):
        print(f"  [{label}] {e['file']}: {a}{(' - ' + e['reason']) if e.get('reason') else ''}")
    elif role == "verifier" and a == "done":
        print(f"  [{label}] {e['summary']}")


def _cmd_fix(args: argparse.Namespace) -> int:
    budget = SwarmBudget(max_concurrency=args.max_concurrency)
    use_llm = not getattr(args, "no_llm", False)
    gw_session = HiveBotsGatewaySession(max_calls=max(20, budget.max_llm_calls * 2)) if (args.llm or use_llm) else None
    llm = _llm_complete(gw_session) if gw_session is not None else None
    print(f"QueenGate (agent:queengate:main) dispatching HiveBots swarm -> {Path(args.path).resolve()}")
    result = asyncio.run(
        run_swarm(
            args.path,
            budget=budget,
            llm=llm,
            model_detect=bool(getattr(args, "deep", False)),
            run_tests=not args.no_tests,
            exclude=frozenset(args.exclude),
            on_event=_print_event,
        )
    )
    m, pid = result["manifest"], result["proposal_id"]
    if gw_session is not None and gw_session.stats["calls"] > 0:
        gs = gw_session.summary()
        print(
            f"  [GatewayRuntime dogfood] calls={gs['calls']} deduped={gs['deduped']} "
            f"tokens={gs['total_tokens']} cost=${gs['estimated_cost_usd']:.5f} providers={','.join(gs['providers']) or 'offline'}"
        )
    s = m["swarm"]
    print()
    roster_parts = [
        f"{n}x {SWARM_PERSONAS.get(role, {}).get('name', role)} ({SWARM_PERSONAS.get(role, {}).get('agent_id', role)})"
        for role, n in s["bots"].items()
        if role != "orchestrator"
    ]
    print("Swarm Roster: " + ", ".join(roster_parts))
    print(
        f"Scanned {s['files_scanned']} files -> {s['findings']} finding(s); "
        f"{s['fixes_verified']} fix(es) verified; {len(m['unfixed'])} need human attention"
    )
    for u in m["unfixed"]:
        f = next(x for x in m["findings"] if x["id"] == u["finding_id"])
        print(f"  - {f['file']}:{f['line']} {f['title']}  [{u['reason']}]")
    if pid:
        st = ProposalStore(Path(args.path).resolve())
        if getattr(args, "chat", False) or (sys.stdin.isatty() and not getattr(args, "no_chat", False)):
            run_interactive_review_loop(st, pid)
        else:
            print_proposal_files_banner(st, pid)
            print(f"\nProposal {pid} is PENDING. Nothing in your project was changed.")
            print(f"  Review & Chat : hivegate chat {pid}")
            print(f"  Show Diff     : hivegate show {pid}")
            print(f"  Approve       : hivegate approve {pid}")
            print(f"  Apply         : hivegate apply {pid}")
    else:
        print("\nNo verified fixes to propose.")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    st = _store(args.path)
    pid = getattr(args, "id", None)
    if not pid:
        rows = [m for m in st.list() if m.get("status") == "pending"]
        if not rows:
            rows = st.list()
        if not rows:
            print("No proposals found. Run `hivegate fix <path>` first.")
            return 1
        pid = rows[-1]["id"]
    run_interactive_review_loop(st, pid)
    return 0


def _cmd_proposals(args: argparse.Namespace) -> int:
    rows = _store(args.path).list()
    if not rows:
        print("no proposals")
    for m in rows:
        print(f"{m['id']}  {m['status']:<11} {len(m['files'])} file(s)  {m['swarm']['fixes_verified']} fix(es)")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    st = _store(args.path)
    m = st.load(args.id)
    print(f"Proposal {m['id']}  [{m['status']}]  target {m['target']}")
    print(f"Tests: {m['swarm']['tests']}\n")
    plan = {p["finding_id"]: p for p in m["plan"]}
    fixed = {fid for fm in m["files"].values() for fid in fm["applied"]}
    for f in m["findings"]:
        mark = "FIX " if f["id"] in fixed else "TODO"
        p = plan[f["id"]]
        print(f"[{mark}] {f['severity']:<6} {f['file']}:{f['line']}  {f['title']}  (risk {p['risk']})")
        print(f"        {f['evidence']}")
        for n in p["notes"]:
            print(f"        note: {n}")
    for rel, why in m.get("rejected_files", {}).items():
        print(f"[REJECTED] {rel}: {why}")
    print("\n" + st.diff(args.id))
    return 0


def _cmd_approve(args: argparse.Namespace) -> int:
    st = _store(args.path)
    m = st.load(args.id)
    only_findings = getattr(args, "only_finding", None) or None
    names = args.only or sorted(m["files"])
    if only_findings:
        print(f"You are approving {len(only_findings)} finding(s) for proposal {args.id}: {', '.join(only_findings)}")
    else:
        print(f"You are approving {len(names)} file(s) for proposal {args.id}:")
        for n in names:
            print(f"  - {n}")
    if not args.yes:
        if not sys.stdin.isatty():
            print("refusing to approve without a terminal; pass --yes to confirm explicitly", file=sys.stderr)
            return 2
        if input("Type 'yes' to approve: ").strip().lower() != "yes":
            print("not approved")
            return 1
    st.approve(args.id, only=args.only or None, only_findings=only_findings, by=getpass.getuser())
    print(f"approved. Now run: hivegate apply {args.id}")
    return 0


def _cmd_apply(args: argparse.Namespace) -> int:
    purge_secrets = bool(getattr(args, "purge_secrets", False))
    if bool(getattr(args, "git_branch", False)):
        from .git_ops import apply_to_git_branch

        st = _store(args.path)
        res = apply_to_git_branch(st.target, args.id, purge_secrets=purge_secrets)
        print(
            f"applied {len(res['files'])} file(s) on local branch {res['branch']} "
            f"(commit {res['commit_sha'][:8]}; {res['base_branch']} untouched, nothing pushed)."
        )
        return 0
    m = _store(args.path).apply(args.id, purge_secrets=purge_secrets)
    print(f"applied {len(m['approval']['files'])} file(s). Review folder removed; manifest + diff kept as audit record.")
    if m.get("contains_secret_backups"):
        print(
            f"WARNING: .hivegate/backups/{args.id}/ still holds original files containing hardcoded secrets for rollback.\n"
            f"         Once verified, purge them immediately: hivegate purge-backups {args.id}"
        )
    else:
        print(f"Undo with: hivegate rollback {args.id}")
    es = m.get("edge_shield")
    if es and isinstance(es.get("shield"), dict):
        sid = es["shield"].get("shield_id")
        if sid:
            print(f"  reminder: permanent Layer 2 code patch applied — you can now retire Layer 1 shield via POST /v1/shields/{sid}/retire")
    for p in m["plan"]:
        for n in p["notes"]:
            print(f"  reminder: {n}")
    return 0


def _cmd_purge_backups(args: argparse.Namespace) -> int:
    pid = getattr(args, "id", None)
    count = _store(args.path).purge_backups(pid)
    print(f"purged {count} backup archive(s)")
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    pruned = _store(args.path).prune(expired_only=not bool(getattr(args, "all", False)))
    if not pruned:
        print("nothing to prune")
    else:
        print(f"pruned {len(pruned)} proposal(s): {', '.join(pruned)}")
    return 0


def _cmd_heal(args: argparse.Namespace) -> int:
    from .trace_fixer import format_proof_card_text, heal_from_trace

    trace_path = Path(args.trace).resolve()
    if not trace_path.is_file():
        print(f"error: trace file not found: {trace_path}", file=sys.stderr)
        return 1
    project = Path(args.project).resolve()
    use_llm = not bool(getattr(args, "no_llm", False))
    gw_session = HiveBotsGatewaySession() if use_llm else None
    llm = _llm_complete(gw_session) if gw_session is not None else None

    print(f"QueenGate (agent:queengate:main) healing from trace -> {trace_path.name} (project: {project})")
    res = asyncio.run(
        heal_from_trace(
            trace_path,
            project,
            app_target=getattr(args, "app", None),
            llm=llm,
            chaos_rate=float(getattr(args, "chaos_rate", 0.30)),
            pass_k=int(getattr(args, "pass_k", 3)),
            auto_shield_url=getattr(args, "auto_shield", None),
        )
    )
    if res["status"] == "no_incidents":
        print("No runtime incidents found in trace.")
        return 0
    for inc in res.get("incidents", []):
        print(f"  [Incident] {inc['summary']}")
    for br in res.get("mapped_routes", []):
        print(f"  [RouteMap] {br['path_template']} -> {br['file']}:{br['line']} ({br['handler_name']})")
    es = res.get("edge_shield")
    if es:
        sh = es["shield"]
        rv = es["replay_verification"]
        state = f"HOT-RELOADED ({es['reload_latency_ms']}ms)" if es.get("hot_reloaded") else "READY (0 regressions)"
        print(f"  [Layer 1 Edge Shield] {sh['shield_id']} [{sh['kind']}] {state} -> {es['yaml_path']}")
        print(f"                        {rv['summary']}")
    if res.get("proof_card"):
        print("\n" + format_proof_card_text(res["proof_card"]))
    pid = res.get("proposal_id")
    if pid:
        print(f"\nProposal {pid} [{res['status'].upper()}] saved in shadow/. Live code untouched.")
        print(f"  Review & Chat : hivegate chat {pid} --path {project}")
        print(f"  Show Diff     : hivegate show {pid} --path {project}")
        print(f"  Approve       : hivegate approve {pid} --path {project} --yes")
        print(f"  Apply         : hivegate apply {pid} --path {project}")
        return 0
    print("\nCould not synthesize a verified patch for the mapped incident(s).")
    return 1


def _cmd_watch(args: argparse.Namespace) -> int:
    import time as _time
    from .trace_fixer import format_proof_card_text, heal_from_trace

    project = Path(args.project).resolve()
    trace_dir = Path(args.trace_dir).resolve()
    seen: set[str] = set()
    once = bool(getattr(args, "once", False))
    interval = float(getattr(args, "interval", 2.0))
    use_llm = not bool(getattr(args, "no_llm", False))

    print(f"QueenGate Watch active -> monitoring {trace_dir} for failing traces (project: {project})")
    while True:
        if trace_dir.is_dir():
            for tf in sorted(trace_dir.glob("*.jsonl")):
                key = f"{tf.name}:{tf.stat().st_mtime_ns}"
                if key in seen:
                    continue
                seen.add(key)
                gw_session = HiveBotsGatewaySession() if use_llm else None
                llm = _llm_complete(gw_session) if gw_session is not None else None
                res = asyncio.run(
                    heal_from_trace(
                        tf,
                        project,
                        app_target=getattr(args, "app", None),
                        llm=llm,
                        auto_shield_url=getattr(args, "auto_shield", None),
                    )
                )
                if res.get("proposal_id"):
                    print(f"\n[Watch] Healed {tf.name} -> Proposal {res['proposal_id']} [{res['status'].upper()}]")
                    print(format_proof_card_text(res.get("proof_card")))
        if once:
            return 0
        try:
            _time.sleep(interval)
        except KeyboardInterrupt:
            print("\nWatch stopped.")
            return 0


def _cmd_reject(args: argparse.Namespace) -> int:
    _store(args.path).reject(args.id)
    print("rejected; shadow folder removed")
    return 0


def _cmd_rollback(args: argparse.Namespace) -> int:
    _store(args.path).rollback(args.id)
    print("rolled back to the original files")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hivegate", description="HiveBots fix swarm")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fix", help="run the autonomous bot swarm on a folder and launch human-in-the-loop review + coding chatbot")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--llm", action="store_true", help="enable LLM-assisted patching (enabled automatically when .env has GROQ/GEMINI keys)")
    p.add_argument("--no-llm", action="store_true", help="disable LLM-assisted patching and use deterministic AST fixers only")
    p.add_argument("--deep", action="store_true", help="also run ModelScoutBot deep LLM detection on every file")
    p.add_argument("--chat", action="store_true", help="force interactive human-in-the-loop review + AI coding chatbot after fix")
    p.add_argument("--no-chat", action="store_true", help="do not enter interactive review/chatbot prompt after creating proposal")
    p.add_argument("--no-tests", action="store_true", help="skip running the project's own tests")
    p.add_argument("--max-concurrency", type=int, default=8)
    p.add_argument("--exclude", nargs="+", default=[], metavar="DIR", help="folder names to skip, e.g. examples migrations")
    p.set_defaults(fn=_cmd_fix)

    p_chat = sub.add_parser("chat", help="open interactive human-in-the-loop review & AI coding agent chatbot for a proposal")
    p_chat.add_argument("id", nargs="?", default=None, help="proposal id (defaults to latest pending proposal)")
    p_chat.add_argument("--path", default=".", help="project folder (default: current directory)")
    p_chat.set_defaults(fn=_cmd_chat)

    for name, fn, helptext in (
        ("proposals", _cmd_proposals, "list proposals"),
        ("show", _cmd_show, "show findings and the review diff"),
        ("approve", _cmd_approve, "human approval"),
        ("apply", _cmd_apply, "apply an approved proposal to the real folder"),
        ("reject", _cmd_reject, "discard a proposal"),
        ("rollback", _cmd_rollback, "undo an applied proposal"),
    ):
        q = sub.add_parser(name, help=helptext)
        if name != "proposals":
            q.add_argument("id")
        q.add_argument("--path", default=".", help="project folder (default: current directory)")
        if name == "approve":
            q.add_argument("--only", nargs="+", help="approve only these files")
            q.add_argument("--only-finding", nargs="+", metavar="FINDING_ID", help="approve only specific finding IDs (rebuilds shadow)")
            q.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
        if name == "apply":
            q.add_argument("--purge-secrets", action="store_true", help="do not save raw secret-containing originals to .hivegate/backups/")
            q.add_argument("--git-branch", action="store_true", help="create local branch hivebots/<id> and commit with Proof Card (leaves main untouched)")
        q.set_defaults(fn=fn)

    p_purge = sub.add_parser("purge-backups", help="delete raw rollback backup files (recommended after hardcoded-secret fixes)")
    p_purge.add_argument("id", nargs="?", default=None, help="proposal id (omit to purge all backups)")
    p_purge.add_argument("--path", default=".", help="project folder (default: current directory)")
    p_purge.set_defaults(fn=_cmd_purge_backups)

    p_prune = sub.add_parser("prune", help="expire old pending proposals and clean stale shadow folders")
    p_prune.add_argument("--all", action="store_true", help="also clean rejected/expired proposals")
    p_prune.add_argument("--path", default=".", help="project folder (default: current directory)")
    p_prune.set_defaults(fn=_cmd_prune)

    p_heal = sub.add_parser("heal", help="closed-loop trace-to-fix with Replay + 30% Chaos Proof Gate")
    p_heal.add_argument("trace", help="path to failing .jsonl trace file")
    p_heal.add_argument("--project", default=".", help="target backend project folder (default: current dir)")
    p_heal.add_argument("--app", default=None, help="optional ASGI app spec e.g. app:app")
    p_heal.add_argument("--no-llm", action="store_true", help="use deterministic AST trace fixer only")
    p_heal.add_argument("--chaos-rate", type=float, default=0.30, help="chaos fault injection rate (default 0.30)")
    p_heal.add_argument("--pass-k", type=int, default=3, help="number of chaos seeds to pass (default 3)")
    p_heal.add_argument("--auto-shield", default=None, metavar="GATEWAY_URL", help="hot-reload verified Layer 1 Edge Shield onto live gateway e.g. http://127.0.0.1:8010")
    p_heal.set_defaults(fn=_cmd_heal)

    p_watch = sub.add_parser("watch", help="watch trace directory and auto-propose Replay-proven shadow patches")
    p_watch.add_argument("--project", default=".", help="target backend project folder")
    p_watch.add_argument("--trace-dir", default="traces", help="directory to monitor for failing .jsonl traces")
    p_watch.add_argument("--app", default=None, help="optional ASGI app spec e.g. app:app")
    p_watch.add_argument("--no-llm", action="store_true", help="use deterministic AST trace fixer only")
    p_watch.add_argument("--auto-shield", default=None, metavar="GATEWAY_URL", help="auto hot-reload verified Layer 1 Edge Shield onto live gateway")
    p_watch.add_argument("--once", action="store_true", help="scan trace-dir once and exit")
    p_watch.add_argument("--interval", type=float, default=2.0, help="poll interval seconds")
    p_watch.set_defaults(fn=_cmd_watch)

    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except ProposalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
