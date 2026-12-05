"""Optional Git Branch & Proof-Backed Commit helper for HiveBots (`--git-branch`).

Creates an isolated branch `hivebots/<proposal-id>`, applies an already-approved
proposal, and commits the verified files with the Before/After Replay + 30% Chaos
Proof Card embedded in the commit message. Never pushes to any remote automatically
and never touches `main` directly.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from .proposals import ProposalError, ProposalStore
from .trace_fixer import format_proof_card_text


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def apply_to_git_branch(
    project_root: str | Path,
    proposal_id: str,
    *,
    purge_secrets: bool = False,
) -> dict[str, Any]:
    """Create `hivebots/<proposal_id>`, apply approved proposal, and commit locally with Proof Card."""
    root = Path(project_root).resolve()
    check = _git(root, "rev-parse", "--is-inside-work-tree")
    if check.returncode != 0:
        raise ProposalError(f"not a git repository: {root}")

    store = ProposalStore(root)
    manifest = store.load(proposal_id)
    if manifest.get("status") != "approved":
        raise ProposalError(f"proposal {proposal_id} must be approved before --git-branch apply")

    orig_branch_res = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    orig_branch = (orig_branch_res.stdout or "main").strip()
    branch_name = f"hivebots/{proposal_id}"

    co = _git(root, "checkout", "-b", branch_name)
    if co.returncode != 0:
        raise ProposalError(f"failed to create branch {branch_name}: {co.stderr.strip()}")

    try:
        applied_manifest = store.apply(proposal_id, purge_secrets=purge_secrets)
        applied_files: list[str] = list((applied_manifest.get("approval") or {}).get("files") or [])
        if applied_files:
            add_res = _git(root, "add", "--", *applied_files)
            if add_res.returncode != 0:
                raise ProposalError(f"git add failed: {add_res.stderr.strip()}")

        proof_card = applied_manifest.get("proof_card")
        proof_block = format_proof_card_text(proof_card) if proof_card else "Static & CombGate verified."
        commit_msg = (
            f"hivebots: apply verified proposal {proposal_id}\n\n"
            f"Files ({len(applied_files)}): {', '.join(applied_files)}\n\n"
            f"{proof_block}\n"
        )
        cm = _git(root, "commit", "-m", commit_msg)
        if cm.returncode != 0:
            raise ProposalError(f"git commit failed: {cm.stderr.strip()}")
        sha = (_git(root, "rev-parse", "HEAD").stdout or "").strip()
        return {
            "status": "committed",
            "branch": branch_name,
            "base_branch": orig_branch,
            "commit_sha": sha,
            "files": applied_files,
            "manifest": applied_manifest,
        }
    except Exception:
        # Leave repository state safe by switching back if commit failed
        _git(root, "checkout", orig_branch)
        raise
