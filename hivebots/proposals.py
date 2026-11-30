"""Proposal store: shadow folder, patch-bound approval, safe apply, rollback.

Layout (inside the target project, never touching real code until `apply`):

    .hivegate/proposals/<id>/
        manifest.json   findings, plan, per-file hashes, verification, approval
        diff.patch      human-readable review diff (secrets redacted)
        events.jsonl    every action every bot took
        shadow/         the corrected files (deleted after apply / reject)
    .hivegate/backups/<id>/   originals of applied files (for rollback)
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import time
from pathlib import Path
from typing import Any

from .models import sha256_bytes

HIVE_DIR = ".hivegate"


class ProposalError(Exception):
    pass


class StaleBaseError(ProposalError):
    def __init__(self, files: list[str]) -> None:
        super().__init__(
            "live files changed since the swarm read them: " + ", ".join(files) + ". Re-run `hivegate fix`."
        )
        self.files = files


def find_root(start: Path) -> Path:
    """Walk up from `start` to the project that holds a .hivegate folder."""
    cur = start.resolve()
    for candidate in [cur, *cur.parents]:
        if (candidate / HIVE_DIR / "proposals").is_dir():
            return candidate
    raise ProposalError(f"no {HIVE_DIR}/proposals folder found at or above {start}")


def fingerprint(items: dict[str, tuple[str | None, str]]) -> str:
    """Hash of (file, base_sha, new_sha) for every approved file: binds approval to exact content."""
    h = hashlib.sha256()
    for rel in sorted(items):
        base, new = items[rel]
        h.update(f"{rel}\0{base or '-'}\0{new}\n".encode())
    return h.hexdigest()


def _safe_join(root: Path, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ProposalError(f"unsafe path in proposal: {rel}")
    full = (root / p).resolve()
    if root.resolve() not in full.parents and full != root.resolve():
        raise ProposalError(f"path escapes the project: {rel}")
    return full


def _atomic_write(path: Path, data: bytes, mode_from: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".hivetmp-{secrets.token_hex(3)}")
    tmp.write_bytes(data)
    if mode_from is not None and mode_from.exists():
        shutil.copymode(mode_from, tmp)
    os.replace(tmp, path)


class ProposalStore:
    def __init__(self, target: Path, *, ttl_seconds: float = 86400.0) -> None:
        self.target = target.resolve()
        self.root = self.target / HIVE_DIR / "proposals"
        self.backups = self.target / HIVE_DIR / "backups"
        self.ttl_seconds = ttl_seconds

    @staticmethod
    def is_expired(manifest: dict[str, Any]) -> bool:
        if manifest.get("status") != "pending":
            return False
        exp = manifest.get("expires_at")
        return isinstance(exp, (int, float)) and time.time() > float(exp)

    # ------------------------------------------------------------------ create / read

    def create(
        self,
        manifest: dict[str, Any],
        files: dict[str, tuple[bytes | None, bytes]],
        diff_text: str,
        events: list[dict[str, Any]],
    ) -> str:
        pid = f"p-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        pdir = self.root / pid
        (pdir / "shadow").mkdir(parents=True)
        for rel, (_base, new) in files.items():
            _atomic_write(pdir / "shadow" / rel, new)
        now = time.time()
        manifest = {
            **manifest,
            "id": pid,
            "kind": "code_proposal",
            "status": "pending",
            "created_at": now,
            "expires_at": now + self.ttl_seconds,
            "approval": None,
        }
        manifest["files"] = {
            rel: {**manifest["files"][rel], "base_sha256": sha256_bytes(base) if base is not None else None,
                  "new_sha256": sha256_bytes(new)}
            for rel, (base, new) in files.items()
        }
        (pdir / "diff.patch").write_text(diff_text, encoding="utf-8")
        (pdir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        self._save(pid, manifest)
        return pid

    def _dir(self, pid: str) -> Path:
        if "/" in pid or "\\" in pid or ".." in pid:
            raise ProposalError("bad proposal id")
        return self.root / pid

    def load(self, pid: str) -> dict[str, Any]:
        path = self._dir(pid) / "manifest.json"
        if not path.is_file():
            raise ProposalError(f"no such proposal: {pid}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _save(self, pid: str, manifest: dict[str, Any]) -> None:
        _atomic_write(self._dir(pid) / "manifest.json", json.dumps(manifest, indent=2).encode())

    def list(self) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        out = []
        for d in sorted(self.root.iterdir()):
            if (d / "manifest.json").is_file():
                out.append(json.loads((d / "manifest.json").read_text(encoding="utf-8")))
        return out

    def diff(self, pid: str) -> str:
        return (self._dir(pid) / "diff.patch").read_text(encoding="utf-8")

    # ------------------------------------------------------------------ human decisions

    def approve(
        self,
        pid: str,
        only: list[str] | None = None,
        by: str = "",
        *,
        only_findings: list[str] | None = None,
        role: str = "approver",
    ) -> dict[str, Any]:
        m = self.load(pid)
        if self.is_expired(m):
            m["status"] = "expired"
            self._save(pid, m)
            shutil.rmtree(self._dir(pid) / "shadow", ignore_errors=True)
            raise ProposalError(f"proposal {pid} has expired; re-run `hivegate fix`")
        if m["status"] != "pending":
            raise ProposalError(f"proposal is {m['status']}, only pending proposals can be approved")

        # Per-finding selective approval: rebuild shadow files applying only the chosen finding IDs
        approved_finding_ids: list[str] | None = None
        if only_findings:
            import asyncio as _asyncio
            import difflib as _difflib
            from .bots import PatcherBot
            from .detectors import SourceFile, run_detectors
            from .models import SwarmBudget, Trace

            requested = set(only_findings)
            all_applied = {fid for fm in m["files"].values() for fid in fm.get("applied", [])}
            unknown_f = sorted(requested - all_applied)
            if unknown_f:
                raise ProposalError(f"finding(s) not fixed in this proposal: {', '.join(unknown_f)}")

            findings_by_id = {f["id"]: f for f in m.get("findings", [])}
            selected_files: set[str] = set()
            for fid in requested:
                f_rec = findings_by_id.get(fid)
                if f_rec:
                    selected_files.add(f_rec["file"])

            shadow = self._dir(pid) / "shadow"
            rebuilt_diffs: list[str] = []
            for rel in sorted(selected_files):
                lp = _safe_join(self.target, rel)
                if not lp.is_file():
                    raise ProposalError(f"base file missing for per-finding rebuild: {rel}")
                base_bytes = lp.read_bytes()
                if sha256_bytes(base_bytes) != m["files"][rel]["base_sha256"]:
                    raise StaleBaseError([rel])
                sf = SourceFile.parse(rel, base_bytes)
                live_fs = run_detectors(sf)
                # Map manifest finding IDs by (detector, line) onto live AST findings
                wanted_keys = {
                    (findings_by_id[fid]["detector"], findings_by_id[fid]["line"])
                    for fid in requested
                    if fid in findings_by_id and findings_by_id[fid]["file"] == rel
                }
                chosen_ast = [f for f in live_fs if (f.detector, f.line) in wanted_keys]
                patch_res = _asyncio.run(PatcherBot("rebuild", Trace()).run(sf, chosen_ast))
                new_bytes = patch_res.new_data
                _atomic_write(shadow / rel, new_bytes)
                m["files"][rel]["new_sha256"] = sha256_bytes(new_bytes)
                m["files"][rel]["applied"] = sorted(
                    fid for fid in m["files"][rel].get("applied", []) if fid in requested
                )
                rebuilt_diffs.append(
                    "".join(
                        _difflib.unified_diff(
                            base_bytes.decode("utf-8", "replace").splitlines(keepends=True),
                            new_bytes.decode("utf-8", "replace").splitlines(keepends=True),
                            f"a/{rel}",
                            f"b/{rel}",
                        )
                    )
                )
            if rebuilt_diffs:
                (self._dir(pid) / "diff.patch").write_text("\n".join(rebuilt_diffs), encoding="utf-8")
            names = sorted(selected_files)
            approved_finding_ids = sorted(requested)
        else:
            names = sorted(m["files"])
            if only:
                unknown = [f for f in only if f not in m["files"]]
                if unknown:
                    raise ProposalError(f"not in this proposal: {', '.join(unknown)}")
                names = sorted(only)

        if not names:
            raise ProposalError("nothing to approve")
        fp = fingerprint({r: (m["files"][r]["base_sha256"], m["files"][r]["new_sha256"]) for r in names})
        m["status"] = "approved"
        m["approval"] = {
            "approval_id": pid,
            "kind": "code_proposal",
            "fingerprint": fp,
            "files": names,
            "declined": sorted(set(m["files"]) - set(names)),
            "approved_findings": approved_finding_ids,
            "by": by,
            "actor": by,
            "role": role,
            "expires_at": m.get("expires_at"),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        self._save(pid, m)
        return m

    def prune(self, *, expired_only: bool = True) -> list[str]:
        """Mark expired pending proposals and clean their shadow directories."""
        pruned: list[str] = []
        if not self.root.is_dir():
            return pruned
        for d in sorted(self.root.iterdir()):
            mpath = d / "manifest.json"
            if not mpath.is_file():
                continue
            m = json.loads(mpath.read_text(encoding="utf-8"))
            if self.is_expired(m) or (not expired_only and m.get("status") in {"rejected", "expired"}):
                if m.get("status") == "pending":
                    m["status"] = "expired"
                    self._save(m["id"], m)
                shutil.rmtree(d / "shadow", ignore_errors=True)
                pruned.append(m["id"])
        return pruned

    def purge_backups(self, pid: str | None = None) -> int:
        """Delete raw rollback backups (recommended after verifying hardcoded-secret fixes)."""
        count = 0
        if pid is not None:
            bdir = self.backups / pid
            if bdir.is_dir():
                shutil.rmtree(bdir, ignore_errors=True)
                count = 1
            try:
                m = self.load(pid)
                m["backups_purged"] = True
                m["contains_secret_backups"] = False
                self._save(pid, m)
            except ProposalError:
                pass
            return count
        if self.backups.is_dir():
            for d in sorted(self.backups.iterdir()):
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)
                    count += 1
                    try:
                        m = self.load(d.name)
                        m["backups_purged"] = True
                        m["contains_secret_backups"] = False
                        self._save(d.name, m)
                    except ProposalError:
                        pass
        return count

    def reject(self, pid: str) -> dict[str, Any]:
        m = self.load(pid)
        if m["status"] in ("applied",):
            raise ProposalError("already applied; use rollback instead")
        m["status"] = "rejected"
        self._save(pid, m)
        shutil.rmtree(self._dir(pid) / "shadow", ignore_errors=True)
        return m

    # ------------------------------------------------------------------ apply / rollback

    def apply(self, pid: str, *, purge_secrets: bool = False) -> dict[str, Any]:
        m = self.load(pid)
        if m["status"] != "approved" or not m.get("approval"):
            raise ProposalError(f"proposal is {m['status']}; it must be approved by a human first")
        appr = m["approval"]
        names: list[str] = appr["files"]
        shadow = self._dir(pid) / "shadow"

        # 1. approval still matches the exact content on disk (shadow not tampered with)
        new_bytes: dict[str, bytes] = {}
        for rel in names:
            sp = _safe_join(shadow, rel)
            if not sp.is_file():
                raise ProposalError(f"shadow file missing: {rel}")
            new_bytes[rel] = sp.read_bytes()
        fp = fingerprint({r: (m["files"][r]["base_sha256"], sha256_bytes(new_bytes[r])) for r in names})
        if fp != appr["fingerprint"]:
            raise ProposalError("shadow files differ from what was approved; re-run `hivegate approve`")

        # 2. the live code is exactly what the swarm saw
        stale = []
        live: dict[str, Path] = {}
        for rel in names:
            lp = _safe_join(self.target, rel)
            live[rel] = lp
            base = m["files"][rel]["base_sha256"]
            cur = sha256_bytes(lp.read_bytes()) if lp.is_file() else None
            if cur != base:
                stale.append(rel)
        if stale:
            raise StaleBaseError(stale)

        secret_files = {
            f["file"]
            for f in m.get("findings", [])
            if f.get("detector") == "hardcoded-secret" and f.get("file") in names
        }

        # 3. back up originals, write atomically, undo everything on any failure
        bdir = self.backups / pid
        written: list[str] = []
        try:
            for rel in names:
                if live[rel].is_file():
                    if purge_secrets and rel in secret_files:
                        continue
                    bp = bdir / rel
                    _atomic_write(bp, live[rel].read_bytes())
                    try:
                        os.chmod(bp, 0o600)
                    except OSError:
                        pass
            for rel in names:
                _atomic_write(live[rel], new_bytes[rel], mode_from=live[rel])
                written.append(rel)
        except Exception:
            for rel in written:
                if (bdir / rel).is_file():
                    _atomic_write(live[rel], (bdir / rel).read_bytes())
                else:
                    live[rel].unlink(missing_ok=True)
            raise

        m["status"] = "applied"
        m["applied_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        m["contains_secret_backups"] = bool(secret_files) and not purge_secrets
        m["backups_purged"] = bool(purge_secrets and secret_files)
        self._save(pid, m)
        shutil.rmtree(shadow, ignore_errors=True)  # the review folder is no longer needed
        return m

    def rollback(self, pid: str) -> dict[str, Any]:
        m = self.load(pid)
        if m["status"] != "applied":
            raise ProposalError(f"proposal is {m['status']}; only applied proposals can be rolled back")
        names = m["approval"]["files"]
        changed = []
        for rel in names:
            lp = _safe_join(self.target, rel)
            if not lp.is_file() or sha256_bytes(lp.read_bytes()) != m["files"][rel]["new_sha256"]:
                changed.append(rel)
        if changed:
            raise ProposalError("modified since apply, refusing to overwrite: " + ", ".join(changed))
        bdir = self.backups / pid
        for rel in names:
            lp = _safe_join(self.target, rel)
            if m["files"][rel]["base_sha256"] is None:
                lp.unlink(missing_ok=True)
            else:
                bp = bdir / rel
                if not bp.is_file():
                    raise ProposalError(f"backup was purged for {rel}; cannot roll back")
                _atomic_write(lp, bp.read_bytes(), mode_from=lp)
        m["status"] = "rolled_back"
        self._save(pid, m)
        return m
