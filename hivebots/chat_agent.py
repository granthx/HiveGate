"""Interactive AI Coding Agent Chatbot & Human-in-the-Loop Review Loop for HiveBots.

After the autonomous bot swarm (Scout -> Planner -> Patcher -> Verifier -> TestGate)
produces a shadow folder of corrected and newly generated files in:
    .hivegate/proposals/<id>/shadow/

this module presents the files to the user and lets them:
  1. `approve` (or `yes`) — approve and apply the corrected + new files to the backend
  2. `decline` (or `reject` / `no`) — discard the shadow folder without touching the backend
  3. Or talk directly to the AI Coding Agent Chatbot in natural language to move code,
     tweak fixes, create new files, or exclude files inside the shadow folder before applying.
"""

from __future__ import annotations

import ast
import asyncio
import difflib
import getpass
import json
import re
from pathlib import Path
from typing import Any, Awaitable, Callable

from .models import sha256_bytes
from .proposals import ProposalError, ProposalStore, _atomic_write, _safe_join

ChatJSONFn = Callable[[str, str], Awaitable[tuple[dict[str, Any], bool, str]]]


def _default_chat_json_fn() -> ChatJSONFn:
    """Connect HiveClaw through HiveBotsGatewaySession (dogfooded GatewayRuntime + MultiProviderLLMEngine)."""
    from .gateway_bridge import HiveBotsGatewaySession

    session = HiveBotsGatewaySession(max_calls=50, max_cost_usd=2.50)

    async def _call(system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], bool, str]:
        return await session.chat_json(
            system_prompt,
            user_prompt,
            fallback={"reply": "", "edits": [], "new_files": [], "drop_files": []},
            agent_id="agent:hive-claw:chat",
            tool="hive_claw_chat",
            timeout_s=35.0,
            max_tokens=2000,
        )

    return _call


def _unified_diff(rel: str, old: bytes | None, new: bytes) -> str:
    a = [] if old is None else old.decode("utf-8", "replace").splitlines(keepends=True)
    b = new.decode("utf-8", "replace").splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(a, b, "/dev/null" if old is None else f"a/{rel}", f"b/{rel}")
    )


class CodingAgentBot:
    """HiveClaw (`agent:hive-claw:chat`) — conversational AI coding agent inside `.hivegate/proposals/<id>/shadow/`."""

    role = "coding-agent"
    persona = "HiveClaw"
    agent_id = "hive-claw"
    session_id = "agent:hive-claw:chat"

    def __init__(self, store: ProposalStore, pid: str, chat_fn: ChatJSONFn | None = None) -> None:
        self.store = store
        self.pid = pid
        self.chat_fn = chat_fn or _default_chat_json_fn()
        self.history: list[dict[str, str]] = []

    def _shadow_dir(self) -> Path:
        return self.store._dir(self.pid) / "shadow"

    def list_shadow_files(self) -> tuple[list[str], list[str]]:
        """Return (corrected_existing_files, newly_generated_files)."""
        m = self.store.load(self.pid)
        corrected: list[str] = []
        generated: list[str] = []
        for rel, info in sorted(m.get("files", {}).items()):
            if info.get("base_sha256") is None:
                generated.append(rel)
            else:
                corrected.append(rel)
        return corrected, generated

    def _rebuild_proposal_diff_and_hashes(self, manifest: dict[str, Any]) -> None:
        """Recompute SHA-256 hashes and diff.patch after the CodingAgentBot edits or creates shadow files."""
        shadow = self._shadow_dir()
        diff_parts: list[str] = []
        updated_files: dict[str, Any] = {}

        for rel, meta in sorted(manifest.get("files", {}).items()):
            sp = _safe_join(shadow, rel)
            if not sp.is_file():
                continue
            new_data = sp.read_bytes()
            live_path = _safe_join(self.store.target, rel)
            old_data = live_path.read_bytes() if live_path.is_file() else None
            base_sha = sha256_bytes(old_data) if old_data is not None else None
            new_sha = sha256_bytes(new_data)
            updated_files[rel] = {
                **meta,
                "base_sha256": base_sha,
                "new_sha256": new_sha,
            }
            diff_parts.append(_unified_diff(rel, old_data, new_data))

        manifest["files"] = updated_files
        manifest["corrected_files"] = [r for r, info in updated_files.items() if info.get("base_sha256") is not None]
        manifest["generated_files"] = [r for r, info in updated_files.items() if info.get("base_sha256") is None]
        # Reset status to pending if it was previously approved so the human reviews the new diff
        manifest["status"] = "pending"
        manifest["approval"] = None
        (self.store._dir(self.pid) / "diff.patch").write_text("\n".join(diff_parts), encoding="utf-8")
        self.store._save(self.pid, manifest)

    def _apply_deterministic_intent(self, instruction: str, manifest: dict[str, Any]) -> tuple[bool, str, list[str]]:
        """Handle explicit deterministic instructions (e.g. changing timeout numbers, dropping a file, creating a file) even offline."""
        shadow = self._shadow_dir()
        changed_files: list[str] = []
        low = instruction.lower().strip()

        # 1. Drop / exclude a file from the proposal: "skip server.py" / "drop server.py" / "remove server.py"
        m_drop = re.search(r"\b(?:drop|skip|exclude|remove|ignore|don't touch|do not touch)\s+([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)", instruction, re.I)
        if m_drop:
            target_rel = m_drop.group(1).strip()
            matched = [r for r in list(manifest["files"]) if r == target_rel or r.endswith(f"/{target_rel}")]
            if matched:
                for r in matched:
                    manifest["files"].pop(r, None)
                    (_safe_join(shadow, r)).unlink(missing_ok=True)
                    changed_files.append(f"dropped {r}")
                self._rebuild_proposal_diff_and_hashes(manifest)
                return True, f"Removed {', '.join(matched)} from proposal {self.pid}. Your live file will remain untouched.", changed_files

        # 2. Change timeout=<N> to another value: e.g. "change timeout to 30"
        m_timeout = re.search(r"timeout\s*(?:to|=)\s*(\d+)", low)
        if m_timeout:
            new_t = m_timeout.group(1)
            for rel in sorted(manifest["files"]):
                sp = _safe_join(shadow, rel)
                if sp.is_file() and rel.endswith(".py"):
                    txt = sp.read_text(encoding="utf-8", errors="replace")
                    new_txt, count = re.subn(r"timeout\s*=\s*\d+", f"timeout={new_t}", txt)
                    if count > 0 and new_txt != txt:
                        _atomic_write(sp, new_txt.encode("utf-8"))
                        changed_files.append(rel)
            if changed_files:
                self._rebuild_proposal_diff_and_hashes(manifest)
                return True, f"Updated timeout to {new_t}s across {', '.join(changed_files)} in the shadow folder.", changed_files

        # 3. Create / generate a new file explicitly: "create file <path> with <content>"
        m_create = re.search(
            r"\b(?:create|generate|add|make)\s+(?:a\s+)?(?:new\s+)?(?:file|module|helper)\s+(?:named\s+|called\s+)?[`'\"]?([A-Za-z0-9_./-]+\.py)[`'\"]?",
            instruction,
            re.I,
        )
        if m_create and "llm" not in low:
            # Let the live LLM generate rich content if available; this deterministic fallback is used only when offline
            pass

        return False, "", []

    async def process_instruction(self, instruction: str) -> dict[str, Any]:
        """Process a natural-language instruction from the human reviewer and update the shadow folder."""
        manifest = self.store.load(self.pid)
        shadow = self._shadow_dir()

        # First check fast deterministic intents (dropping a file, changing timeout=N)
        handled, reply_msg, touched = self._apply_deterministic_intent(instruction, manifest)
        if handled:
            self.history.append({"user": instruction, "agent": reply_msg})
            return {"ok": True, "reply": reply_msg, "changed_files": touched, "provider": "deterministic-agent"}

        # Gather current shadow files (and any referenced target files) for the LLM coding agent
        file_contexts: list[str] = []
        for rel in sorted(manifest.get("files", {})):
            sp = _safe_join(shadow, rel)
            if sp.is_file():
                content = sp.read_text(encoding="utf-8", errors="replace")
                if len(content) <= 12000:
                    file_contexts.append(f"=== SHADOW FILE: {rel} ===\n{content}")

        # Also check if user mentioned any other file in the target project not yet in shadow
        for word in re.findall(r"[A-Za-z0-9_./-]+\.py", instruction):
            if word not in manifest.get("files", {}):
                try:
                    lp = _safe_join(self.store.target, word)
                    if lp.is_file():
                        content = lp.read_text(encoding="utf-8", errors="replace")
                        if len(content) <= 12000:
                            file_contexts.append(f"=== PROJECT FILE (NOT YET IN SHADOW): {word} ===\n{content}")
                except ProposalError:
                    continue

        system_prompt = (
            "You are HiveBots CodingAgentBot, an autonomous backend software engineer working inside a safe shadow folder.\n"
            "The user is reviewing a pending fix proposal before applying it to their backend.\n"
            "You can:\n"
            "  1. Modify existing shadow files (or project files) by returning full updated file content or exact old/new replacements.\n"
            "  2. Generate brand-new files requested by the user.\n"
            "  3. Drop/exclude files the user does not want changed.\n"
            "  4. Answer questions about the fixes and architecture.\n"
            "Reply with ONLY valid JSON matching this schema:\n"
            "{\n"
            '  "reply": "Clear explanation to the user of what you changed or created",\n'
            '  "edits": [{"file": "relative/path.py", "old": "exact old snippet", "new": "new snippet"}],\n'
            '  "new_files": [{"file": "relative/new_file.py", "content": "full valid Python source code"}],\n'
            '  "drop_files": ["relative/file_to_exclude.py"]\n'
            "}"
        )
        history_text = "\n".join(f"User: {h['user']}\nAgent: {h['agent']}" for h in self.history[-4:])
        user_prompt = (
            f"Proposal ID: {self.pid}\n"
            f"Recent conversation:\n{history_text or '(none)'}\n\n"
            f"Current files:\n" + "\n\n".join(file_contexts[:10]) + "\n\n"
            f"User instruction: {instruction}"
        )

        res, live, provider_label = await self.chat_fn(system_prompt, user_prompt)
        changed_files: list[str] = []
        rejected_edits: list[str] = []

        if not live:
            # Offline fallback: if user asked to create/generate a new file, synthesize a clean module
            m_create = re.search(
                r"\b(?:create|generate|add|make|move.*to)\s+(?:a\s+)?(?:new\s+)?(?:file|module|helper)?\s*[`'\"]?([A-Za-z0-9_./-]+\.py)[`'\"]?",
                instruction,
                re.I,
            )
            if m_create:
                new_rel = m_create.group(1).strip()
                res = {
                    "reply": f"Generated new module `{new_rel}` in the shadow folder based on your instruction.",
                    "edits": [],
                    "new_files": [
                        {
                            "file": new_rel,
                            "content": f'"""Auto-generated by HiveBots CodingAgentBot: {instruction}"""\n\nfrom __future__ import annotations\n\n\ndef configure_helper() -> dict[str, str]:\n    return {{"status": "ready", "module": "{new_rel}"}}\n',
                        }
                    ],
                    "drop_files": [],
                }
            else:
                reply_text = (
                    f"Shadow proposal `{self.pid}` currently holds {len(manifest.get('files', {}))} file(s): "
                    f"{', '.join(sorted(manifest.get('files', {})))}. "
                    "You can say e.g. 'change timeout to 30', 'create a new file helper.py', 'skip <file.py>', 'approve', or 'decline'."
                )
                return {"ok": True, "reply": reply_text, "changed_files": [], "provider": provider_label}

        # 1. Apply any drop_files
        for drop_rel in res.get("drop_files") or []:
            if isinstance(drop_rel, str) and drop_rel in manifest.get("files", {}):
                manifest["files"].pop(drop_rel, None)
                (_safe_join(shadow, drop_rel)).unlink(missing_ok=True)
                changed_files.append(f"dropped:{drop_rel}")

        # 2. Apply any edits to shadow or project files
        for edit in res.get("edits") or []:
            if not isinstance(edit, dict):
                continue
            rel = str(edit.get("file") or "").strip()
            old_s = edit.get("old")
            new_s = edit.get("new")
            if not rel or not isinstance(new_s, str):
                continue
            try:
                sp = _safe_join(shadow, rel)
                lp = _safe_join(self.store.target, rel)
            except ProposalError:
                continue

            if sp.is_file():
                cur_text = sp.read_text(encoding="utf-8", errors="replace")
            elif lp.is_file():
                cur_text = lp.read_text(encoding="utf-8", errors="replace")
            else:
                cur_text = ""

            if isinstance(old_s, str) and old_s and old_s in cur_text:
                cand_text = cur_text.replace(old_s, new_s, 1)
            elif not old_s and new_s:
                cand_text = new_s
            else:
                rejected_edits.append(f"{rel} (target snippet not found)")
                continue

            if rel.endswith(".py"):
                try:
                    ast.parse(cand_text)
                except SyntaxError as exc:
                    rejected_edits.append(f"{rel} (syntax error: {exc.msg})")
                    continue

            _atomic_write(sp, cand_text.encode("utf-8"))
            if rel not in manifest["files"]:
                manifest["files"][rel] = {
                    "applied": ["coding-agent-edit"],
                    "llm_applied": ["coding-agent-edit"],
                    "verification": {"parses": True, "by": "CodingAgentBot"},
                }
            changed_files.append(rel)

        # 3. Create any newly generated files in the shadow folder
        for nf in res.get("new_files") or []:
            if not isinstance(nf, dict):
                continue
            rel = str(nf.get("file") or "").strip()
            content = nf.get("content")
            if not rel or not isinstance(content, str) or not content.strip():
                continue
            try:
                sp = _safe_join(shadow, rel)
            except ProposalError:
                continue
            if rel.endswith(".py"):
                try:
                    ast.parse(content)
                except SyntaxError as exc:
                    rejected_edits.append(f"{rel} (syntax error: {exc.msg})")
                    continue
            if not content.endswith("\n"):
                content += "\n"
            _atomic_write(sp, content.encode("utf-8"))
            manifest["files"][rel] = {
                "applied": ["coding-agent-generated"],
                "llm_applied": ["coding-agent-generated"],
                "verification": {"parses": True, "generated_new_file": True, "by": "CodingAgentBot"},
            }
            changed_files.append(rel)

        if changed_files:
            self._rebuild_proposal_diff_and_hashes(manifest)

        reply_text = str(res.get("reply") or "").strip() or (
            f"Updated {', '.join(changed_files)} in shadow proposal {self.pid}."
            if changed_files
            else "Reviewed proposal files."
        )
        if rejected_edits:
            reply_text += f" (Skipped invalid edit on: {', '.join(rejected_edits)})"

        self.history.append({"user": instruction, "agent": reply_text})
        return {
            "ok": True,
            "reply": reply_text,
            "changed_files": changed_files,
            "provider": provider_label,
        }


def print_proposal_files_banner(store: ProposalStore, pid: str) -> None:
    """Print the clear breakdown of Corrected Existing Files vs. Newly Generated Files in the shadow folder."""
    m = store.load(pid)
    shadow_dir = store._dir(pid) / "shadow"
    corrected = [r for r, info in sorted(m.get("files", {}).items()) if info.get("base_sha256") is not None]
    generated = [r for r, info in sorted(m.get("files", {}).items()) if info.get("base_sha256") is None]

    print("\n" + "=" * 78)
    print(f"  HIVEBOTS AUTONOMOUS SWARM PROPOSAL: {pid}  [{m['status'].upper()}]")
    print(f"  Shadow Folder (safe preview): {shadow_dir}")
    print("=" * 78)
    if corrected:
        print(f"  Corrected Existing Files ({len(corrected)}):")
        for r in corrected:
            print(f"    [CORRECTED]  {r}  ->  {shadow_dir / r}")
    if generated:
        print(f"  Newly Generated Files ({len(generated)}):")
        for r in generated:
            print(f"    [NEW FILE]   {r}  ->  {shadow_dir / r}")
    print("-" * 78)


def run_interactive_review_loop(
    store: ProposalStore,
    pid: str,
    *,
    chat_fn: ChatJSONFn | None = None,
    input_fn: Callable[[str], str] = input,
) -> str:
    """Interactive Human-in-the-Loop & AI Coding Agent Chatbot loop.

    Returns final status: 'applied' | 'rejected' | 'pending'.
    """
    agent = CodingAgentBot(store, pid, chat_fn=chat_fn)
    print_proposal_files_banner(store, pid)
    diff_txt = store.diff(pid).strip()
    if diff_txt:
        print("\nReview Diff (secrets redacted):")
        print(diff_txt)

    print("\n" + "-" * 78)
    print("  HIVECLAW (agent:hive-claw:chat) · HUMAN-IN-THE-LOOP & AI CODING AGENT")
    print("  • Type 'approve' (or 'yes')     -> Approve & apply these files to your backend")
    print("  • Type 'decline' (or 'no')      -> Decline & delete the shadow files")
    print("  • Type 'diff'                   -> Show the current unified diff again")
    print("  • Or type any instruction       -> Talk to HiveClaw to modify, move, exclude,")
    print("                                     or generate new files in the shadow folder!")
    print("-" * 78)

    while True:
        try:
            user_in = input_fn("\n[HiveClaw (hive-claw) | approve / decline / or ask me to edit] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nLeaving proposal pending. You can resume anytime with: hivegate chat " + pid)
            return "pending"

        if not user_in:
            continue

        low = user_in.lower()
        if low in {"approve", "a", "yes", "y", "apply", "/approve", "/apply"}:
            store.approve(pid, by=getpass.getuser())
            m = store.apply(pid)
            applied_files = m["approval"]["files"]
            print(f"\n[APPROVED & APPLIED by QueenGate] Wrote {len(applied_files)} file(s) to {store.target}:")
            for f in applied_files:
                print(f"  + {f}")
            print(f"Undo anytime with: hivegate rollback {pid}")
            return "applied"

        if low in {"decline", "d", "reject", "no", "n", "/decline", "/reject"}:
            store.reject(pid)
            print(f"\n[DECLINED] Discarded proposal {pid} and removed shadow folder. Your backend was not touched.")
            return "rejected"

        if low in {"exit", "quit", "q", "later"}:
            print(f"\nProposal {pid} kept as PENDING. Resume anytime with: hivegate chat {pid}")
            return "pending"

        if low in {"diff", "show", "/diff", "/show"}:
            print_proposal_files_banner(store, pid)
            print(store.diff(pid))
            continue

        # Otherwise, talk to HiveClaw!
        out = asyncio.run(agent.process_instruction(user_in))
        print(f"\n[HiveClaw · {out['provider']}]: {out['reply']}")
        if out.get("changed_files"):
            print_proposal_files_banner(store, pid)
            print(store.diff(pid))
