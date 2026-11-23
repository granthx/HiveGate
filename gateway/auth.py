"""Signed Approver Identity, RBAC Enforcement & Immutable Audit Log Signing.

Replaces raw OS usernames with HMAC-SHA256 signed actor tokens carrying role claims
(`viewer`, `operator`, `approver`, `admin`), enforces minimum RBAC roles on high-risk
actions (proposal approval, apply, shield hot-reload), and cryptographically signs
every audit decision.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass
from typing import Any

ROLE_LEVELS: dict[str, int] = {
    "viewer": 10,
    "operator": 20,
    "approver": 30,
    "admin": 40,
}


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(token_part: str) -> bytes:
    pad = "=" * (-len(token_part) % 4)
    return base64.urlsafe_b64decode(token_part + pad)


@dataclass
class ActorClaims:
    """Verified actor identity extracted from a signed HiveGate RBAC token."""

    actor: str
    role: str
    issued_at: float
    expires_at: float

    def has_role(self, min_role: str) -> bool:
        return ROLE_LEVELS.get(self.role, 0) >= ROLE_LEVELS.get(min_role, 999)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor": self.actor,
            "role": self.role,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
        }


class AuthManager:
    """HMAC-SHA256 token issuer/verifier & audit-log signer (zero external JWT deps)."""

    def __init__(self, secret: str | None = None, *, enforce_rbac: bool = False) -> None:
        env_secret = os.getenv("HIVEGATE_AUTH_SECRET", "").strip()
        self._secret = (secret or env_secret or secrets.token_hex(32)).encode("utf-8")
        self.enforce_rbac = enforce_rbac or (os.getenv("HIVEGATE_ENFORCE_RBAC", "0") in ("1", "true", "yes"))

    def issue_token(self, actor: str, role: str = "approver", *, ttl_seconds: float = 3600.0) -> str:
        role_clean = role.strip().lower()
        if role_clean not in ROLE_LEVELS:
            raise ValueError(f"unknown role '{role}'; valid roles: {', '.join(ROLE_LEVELS)}")
        now = time.time()
        header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "HGT"}, separators=(",", ":")).encode("utf-8"))
        payload = _b64url_encode(
            json.dumps(
                {"sub": actor.strip(), "role": role_clean, "iat": now, "exp": now + ttl_seconds},
                separators=(",", ":"),
            ).encode("utf-8")
        )
        signing_input = f"{header}.{payload}".encode("ascii")
        sig = _b64url_encode(hmac.new(self._secret, signing_input, hashlib.sha256).digest())
        return f"{header}.{payload}.{sig}"

    def verify_token(self, token: str) -> ActorClaims | None:
        raw = token.strip()
        if raw.lower().startswith("bearer "):
            raw = raw[7:].strip()
        parts = raw.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        expected = _b64url_encode(
            hmac.new(self._secret, f"{header_b64}.{payload_b64}".encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(expected, sig_b64):
            return None
        try:
            claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
            if float(claims.get("exp", 0)) < time.time():
                return None
            role = str(claims.get("role", "")).lower()
            if role not in ROLE_LEVELS:
                return None
            return ActorClaims(
                actor=str(claims.get("sub", "")),
                role=role,
                issued_at=float(claims.get("iat", 0.0)),
                expires_at=float(claims.get("exp", 0.0)),
            )
        except Exception:
            return None

    def authorize_headers(
        self,
        headers: dict[str, str],
        *,
        min_role: str = "approver",
        require_token: bool | None = None,
    ) -> tuple[bool, ActorClaims | None, str]:
        """Verify Authorization Bearer token if required (or if present) and check RBAC role."""
        lower = {k.lower(): v for k, v in headers.items()}
        auth_val = lower.get("authorization", "").strip()
        must_enforce = self.enforce_rbac if require_token is None else require_token

        if auth_val:
            claims = self.verify_token(auth_val)
            if claims is None:
                return False, None, "invalid_or_expired_token"
            if not claims.has_role(min_role):
                return False, claims, f"insufficient_role:{claims.role}<{min_role}"
            return True, claims, "ok"

        if must_enforce:
            return False, None, "missing_bearer_token"

        fallback_actor = lower.get("x-actor", "").strip() or "local-operator"
        fallback_role = lower.get("x-actor-role", "").strip().lower() or min_role
        return True, ActorClaims(fallback_actor, fallback_role, time.time(), time.time() + 300.0), "ok"

    def sign_audit_entry(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of an audit record stamped with an HMAC-SHA256 integrity signature."""
        clean = {k: v for k, v in entry.items() if k != "audit_sig"}
        canonical = json.dumps(clean, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        sig = hmac.new(self._secret, canonical, hashlib.sha256).hexdigest()
        return {**clean, "audit_sig": sig}

    def verify_audit_entry(self, entry: dict[str, Any]) -> bool:
        sig = entry.get("audit_sig")
        if not isinstance(sig, str) or not sig:
            return False
        recomputed = self.sign_audit_entry(entry)["audit_sig"]
        return hmac.compare_digest(sig, recomputed)
