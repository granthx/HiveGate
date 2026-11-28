"""Deterministic detectors used by scout bots (and re-used by verifier bots).

Everything here is AST based: no LLM, no network. Each detector decides whether
its finding is auto-fixable and records the exact byte spans a fixer needs.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Callable

from .models import Finding


@dataclass
class SourceFile:
    rel: str
    data: bytes
    tree: ast.AST
    line_starts: list[int]

    @classmethod
    def parse(cls, rel: str, data: bytes) -> "SourceFile":
        tree = ast.parse(data)  # SyntaxError / ValueError propagate to the caller
        starts = [0] + [m.end() for m in re.finditer(rb"\n", data)]
        return cls(rel, data, tree, starts)

    def off(self, line: int, col: int) -> int:
        return self.line_starts[line - 1] + col

    def span(self, node: ast.AST) -> tuple[int, int]:
        return (
            self.off(node.lineno, node.col_offset),  # type: ignore[attr-defined]
            self.off(node.end_lineno, node.end_col_offset),  # type: ignore[attr-defined]
        )


# --------------------------------------------------------------------------- secrets

SECRET_NAME_RE = re.compile(
    r"(api[_-]?key|secret|passw(or)?d|token|auth[_-]?key|private[_-]?key|access[_-]?key)", re.I
)
NAME_EXCLUDE_RE = re.compile(
    r"(_(type|header|url|path|name|field|endpoint|limit|count|len|size|ttl|expires?)$)|(^(max|min|num)_)", re.I
)
SECRET_VALUE_RE = re.compile(
    r"^(gsk_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{12,}|AQ\.[A-Za-z0-9_-]{20,})"
)
PLACEHOLDER_RE = re.compile(
    r"(x{3,}|changeme|change_me|your[_-]|<.*>|example|dummy|placeholder|fake|test|todo|\*{3,}|^\$\{)", re.I
)


def _secretish(name: str, value: str) -> bool:
    if SECRET_VALUE_RE.match(value):
        return True
    if len(value) < 8 or " " in value or PLACEHOLDER_RE.search(value):
        return False
    lowered = name.lower()
    return bool(SECRET_NAME_RE.search(lowered)) and not NAME_EXCLUDE_RE.search(lowered)


def detect_secrets(sf: SourceFile) -> list[Finding]:
    out: list[Finding] = []

    def add(name: str, vnode: ast.Constant) -> None:
        val = vnode.value
        if not isinstance(val, str) or not _secretish(name, val):
            return
        start, end = sf.span(vnode)
        env = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").upper() or "SECRET"
        out.append(
            Finding(
                "hardcoded-secret",
                "high",
                sf.rel,
                vnode.lineno,
                "Hardcoded credential in source",
                f'{name} = "{val[:3]}…" ({len(val)} chars)',
                True,
                {"span": [start, end], "env": env},
            )
        )

    def target_name(t: ast.AST) -> str | None:
        if isinstance(t, ast.Name):
            return t.id
        if isinstance(t, ast.Attribute):
            return t.attr
        return None

    for node in ast.walk(sf.tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and len(node.targets) == 1:
            name = target_name(node.targets[0])
            if name:
                add(name, node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Constant):
            name = target_name(node.target)
            if name:
                add(name, node.value)
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg and isinstance(kw.value, ast.Constant):
                    add(kw.arg, kw.value)
    return out


# --------------------------------------------------------------------------- reliability


def detect_missing_timeout(sf: SourceFile) -> list[Finding]:
    """`requests.<verb>()`, `Session.<verb>()`, and `urllib.request.urlopen()` have no default timeout.

    (httpx defaults to 5s, so it is deliberately not flagged.)
    """
    verbs = {"get", "post", "put", "delete", "patch", "head", "options", "request"}
    out: list[Finding] = []
    data = sf.data

    # Track local variables assigned from requests.Session()
    session_vars: set[str] = {"session", "http_session", "req_session"}
    for node in ast.walk(sf.tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            val = node.value
            if (
                isinstance(val, ast.Call)
                and isinstance(val.func, ast.Attribute)
                and isinstance(val.func.value, ast.Name)
                and val.func.value.id == "requests"
                and val.func.attr == "Session"
            ):
                session_vars.add(node.targets[0].id)

    for node in ast.walk(sf.tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        call_label: str | None = None
        if isinstance(node.func, ast.Attribute):
            # requests.<verb>(...) or session.<verb>(...) or self.session.<verb>(...)
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in ({"requests"} | session_vars)
                and node.func.attr in verbs
            ):
                call_label = f"{node.func.value.id}.{node.func.attr}(...)"
            elif (
                isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr in session_vars
                and node.func.attr in verbs
            ):
                call_label = f"self.{node.func.value.attr}.{node.func.attr}(...)"
            # urllib.request.urlopen(...)
            elif node.func.attr == "urlopen":
                call_label = "urlopen(...)"
        elif isinstance(node.func, ast.Name) and node.func.id == "urlopen":
            call_label = "urlopen(...)"

        if call_label is None:
            continue
        if any(k.arg == "timeout" or k.arg is None for k in node.keywords):
            continue
        if any(isinstance(a, ast.Starred) for a in node.args):
            continue
        start, end = sf.span(node)
        meta: dict = {}
        fixable = False
        if data[end - 1 : end] == b")":
            last_end = max([sf.span(a)[1] for a in node.args] + [sf.span(k)[1] for k in node.keywords])
            close = end - 1
            if b"#" not in data[last_end:close]:
                q = close
                while q > start and data[q - 1 : q] in (b" ", b"\t", b"\r", b"\n"):
                    q -= 1
                trailing_comma = data[q - 1 : q] == b","
                meta = {
                    "insert_at": q,
                    "text": " timeout=10," if trailing_comma else ", timeout=10",
                }
                fixable = True
        out.append(
            Finding(
                "missing-timeout",
                "medium",
                sf.rel,
                node.lineno,
                "HTTP call without a timeout can hang forever",
                f"{call_label} has no timeout=",
                fixable,
                meta,
            )
        )
    return out


def detect_bare_except(sf: SourceFile) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(sf.tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            start = sf.off(node.lineno, node.col_offset)
            m = re.match(rb"except\s*:", sf.data[start : start + 40])
            out.append(
                Finding(
                    "bare-except",
                    "low",
                    sf.rel,
                    node.lineno,
                    "Bare `except:` swallows KeyboardInterrupt and SystemExit",
                    "except:",
                    bool(m),
                    {"start": start, "end": start + (m.end() if m else 0)},
                )
            )
    return out


def detect_debug_true(sf: SourceFile) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(sf.tree):
        if not isinstance(node, ast.Call):
            continue
        fname = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if fname != "run":
            continue
        for kw in node.keywords:
            if kw.arg == "debug" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                start, end = sf.span(kw.value)
                out.append(
                    Finding(
                        "debug-true",
                        "medium",
                        sf.rel,
                        node.lineno,
                        "Server started with debug=True (exposes an interactive debugger)",
                        "run(..., debug=True)",
                        True,
                        {"span": [start, end]},
                    )
                )
    return out


def detect_mutable_defaults(sf: SourceFile) -> list[Finding]:
    out: list[Finding] = []

    def is_mutable(d: ast.AST) -> bool:
        if isinstance(d, (ast.List, ast.Dict, ast.Set)):
            return True
        return (
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Name)
            and d.func.id in {"list", "dict", "set"}
            and not d.args
            and not d.keywords
        )

    for fn in ast.walk(sf.tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        a = fn.args
        pos = a.posonlyargs + a.args
        pairs = list(zip(pos[len(pos) - len(a.defaults) :], a.defaults))
        pairs += [(arg, d) for arg, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
        for arg, default in pairs:
            if not is_mutable(default):
                continue
            dstart, dend = sf.span(default)
            fixable, meta = False, {}
            body = fn.body
            has_doc = (
                isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            )
            first = (body[1] if len(body) > 1 else None) if has_doc else body[0]
            if first is not None and first.lineno > fn.lineno:
                line_start = sf.line_starts[first.lineno - 1]
                indent = sf.data[line_start : line_start + first.col_offset]
                if indent.strip() == b"":
                    fixable = True
                    meta = {
                        "default_span": [dstart, dend],
                        "default_src": sf.data[dstart:dend].decode("utf-8"),
                        "insert_at": line_start,
                        "indent": indent.decode("utf-8"),
                        "arg": arg.arg,
                    }
            out.append(
                Finding(
                    "mutable-default-arg",
                    "medium",
                    sf.rel,
                    default.lineno,
                    "Mutable default argument is shared across calls",
                    f"def {fn.name}(..., {arg.arg}={sf.data[dstart:dend].decode('utf-8', 'replace')})",
                    fixable,
                    meta,
                )
            )
    return out


def detect_unsafe_yaml_load(sf: SourceFile) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(sf.tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "yaml"
            and node.func.attr == "load"
            and len(node.args) == 1
            and not any(k.arg == "Loader" or k.arg is None for k in node.keywords)
        ):
            start, end = sf.span(node.func)
            out.append(
                Finding(
                    "unsafe-yaml-load",
                    "high",
                    sf.rel,
                    node.lineno,
                    "yaml.load() without a Loader can execute arbitrary code",
                    "yaml.load(<data>)",
                    sf.data[start:end] == b"yaml.load",
                    {"span": [start, end]},
                )
            )
    return out


# --------------------------------------------------------------------------- report-only
# These need judgement, so they are never auto-patched by the deterministic fixers.
# With --llm a patcher bot may *propose* a fix, which still passes the verifier.


def detect_shell_true(sf: SourceFile) -> list[Finding]:
    out: list[Finding] = []
    funcs = {"run", "call", "check_call", "check_output", "Popen"}
    for node in ast.walk(sf.tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
            literal_cmd = bool(node.args) and isinstance(node.args[0], ast.Constant)
            if f.value.id == "subprocess" and f.attr in funcs and any(
                k.arg == "shell" and isinstance(k.value, ast.Constant) and k.value.value is True
                for k in node.keywords
            ):
                out.append(
                    Finding(
                        "shell-true",
                        "low" if literal_cmd else "high",
                        sf.rel,
                        node.lineno,
                        "subprocess with shell=True" + ("" if literal_cmd else " and a dynamic command"),
                        f"subprocess.{f.attr}(..., shell=True)",
                        False,
                    )
                )
            elif f.value.id == "os" and f.attr == "system" and node.args and not literal_cmd:
                out.append(
                    Finding(
                        "shell-true", "high", sf.rel, node.lineno,
                        "os.system with a dynamic command", "os.system(<dynamic>)", False,
                    )
                )
    return out


def detect_sql_format(sf: SourceFile) -> list[Finding]:
    out: list[Finding] = []

    def dynamic_sql(arg: ast.AST) -> bool:
        if isinstance(arg, ast.JoinedStr):
            return True
        if isinstance(arg, ast.BinOp) and isinstance(arg.op, (ast.Mod, ast.Add)):
            return any(isinstance(s, ast.Constant) and isinstance(s.value, str) for s in (arg.left, arg.right))
        return (
            isinstance(arg, ast.Call)
            and isinstance(arg.func, ast.Attribute)
            and arg.func.attr == "format"
            and isinstance(arg.func.value, ast.Constant)
        )

    for node in ast.walk(sf.tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"execute", "executemany"}
            and node.args
            and dynamic_sql(node.args[0])
        ):
            out.append(
                Finding(
                    "sql-format",
                    "high",
                    sf.rel,
                    node.lineno,
                    "SQL built with string formatting (injection risk)",
                    f".{node.func.attr}(<formatted string>)",
                    False,
                )
            )
    return out


def detect_unsafe_eval(sf: SourceFile) -> list[Finding]:
    out: list[Finding] = []
    for node in ast.walk(sf.tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"eval", "exec"}
            and node.args
            and not isinstance(node.args[0], ast.Constant)
        ):
            out.append(
                Finding(
                    "unsafe-eval",
                    "high",
                    sf.rel,
                    node.lineno,
                    f"{node.func.id}() on a non-literal value",
                    f"{node.func.id}(<dynamic>)",
                    False,
                )
            )
    return out


# --------------------------------------------------------------------------- backend, async & AI agent detectors


def detect_ssl_verify_false(sf: SourceFile) -> list[Finding]:
    """TLS verification disabled (`verify=False`) in HTTP client calls."""
    out: list[Finding] = []
    http_funcs = {"get", "post", "put", "delete", "patch", "head", "options", "request", "Client", "AsyncClient"}
    for node in ast.walk(sf.tree):
        if not isinstance(node, ast.Call):
            continue
        fname = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if fname not in http_funcs:
            continue
        for kw in node.keywords:
            if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                start, end = sf.span(kw.value)
                out.append(
                    Finding(
                        "ssl-verify-false",
                        "high",
                        sf.rel,
                        node.lineno,
                        "TLS certificate verification disabled (verify=False)",
                        f"{fname}(..., verify=False)",
                        True,
                        {"span": [start, end]},
                    )
                )
    return out


def detect_jwt_verify_disabled(sf: SourceFile) -> list[Finding]:
    """JWT signature verification disabled in `jwt.decode(...)`."""
    out: list[Finding] = []
    for node in ast.walk(sf.tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "decode"
        ):
            continue
        for kw in node.keywords:
            if kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                start, end = sf.span(kw.value)
                out.append(
                    Finding(
                        "jwt-verify-disabled",
                        "high",
                        sf.rel,
                        node.lineno,
                        "JWT signature verification disabled (verify=False)",
                        "jwt.decode(..., verify=False)",
                        True,
                        {"span": [start, end]},
                    )
                )
            elif kw.arg == "options" and isinstance(kw.value, ast.Dict):
                for k_node, v_node in zip(kw.value.keys, kw.value.values):
                    if (
                        isinstance(k_node, ast.Constant)
                        and k_node.value == "verify_signature"
                        and isinstance(v_node, ast.Constant)
                        and v_node.value is False
                    ):
                        start, end = sf.span(v_node)
                        out.append(
                            Finding(
                                "jwt-verify-disabled",
                                "high",
                                sf.rel,
                                node.lineno,
                                "JWT signature verification disabled (verify_signature: False)",
                                'jwt.decode(..., options={"verify_signature": False})',
                                True,
                                {"span": [start, end]},
                            )
                        )
    return out


def detect_cors_wildcard_credentials(sf: SourceFile) -> list[Finding]:
    """FastAPI/Starlette CORSMiddleware with allow_origins=['*'] and allow_credentials=True."""
    out: list[Finding] = []
    for node in ast.walk(sf.tree):
        if not isinstance(node, ast.Call):
            continue
        has_wildcard = False
        cred_kw: ast.keyword | None = None
        for kw in node.keywords:
            if kw.arg == "allow_origins" and isinstance(kw.value, (ast.List, ast.Tuple)):
                if any(isinstance(el, ast.Constant) and el.value == "*" for el in kw.value.elts):
                    has_wildcard = True
            elif kw.arg == "allow_credentials" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                cred_kw = kw
        if has_wildcard and cred_kw is not None:
            start, end = sf.span(cred_kw.value)
            out.append(
                Finding(
                    "cors-wildcard-credentials",
                    "high",
                    sf.rel,
                    node.lineno,
                    "CORS wildcard origin ('*') combined with allow_credentials=True",
                    'allow_origins=["*"], allow_credentials=True',
                    True,
                    {"span": [start, end]},
                )
            )
    return out


def detect_weak_hash(sf: SourceFile) -> list[Finding]:
    """Weak cryptographic hash (`hashlib.md5` or `hashlib.sha1`) without `usedforsecurity=False`."""
    out: list[Finding] = []
    for node in ast.walk(sf.tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "hashlib"
            and node.func.attr in {"md5", "sha1"}
        ):
            continue
        if any(k.arg == "usedforsecurity" and isinstance(k.value, ast.Constant) and k.value.value is False for k in node.keywords):
            continue
        start, end = sf.span(node.func)
        out.append(
            Finding(
                "weak-hash",
                "medium",
                sf.rel,
                node.lineno,
                f"Weak hash algorithm hashlib.{node.func.attr}() used without usedforsecurity=False",
                f"hashlib.{node.func.attr}(...)",
                sf.data[start:end] in (b"hashlib.md5", b"hashlib.sha1"),
                {"span": [start, end]},
            )
        )
    return out


def detect_blocking_sleep_in_async(sf: SourceFile) -> list[Finding]:
    """`time.sleep(...)` inside an `async def` function freezes the asyncio event loop."""
    out: list[Finding] = []
    for fn in ast.walk(sf.tree):
        if not isinstance(fn, ast.AsyncFunctionDef):
            continue
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "time"
                and node.func.attr == "sleep"
            ):
                out.append(
                    Finding(
                        "blocking-sleep-in-async",
                        "medium",
                        sf.rel,
                        node.lineno,
                        f"Blocking time.sleep() inside async def {fn.name}() stalls the event loop",
                        "time.sleep(...) in async def",
                        False,
                    )
                )
    return out


def detect_unbounded_agent_loop(sf: SourceFile) -> list[Finding]:
    """`while True:` loop calling an LLM/agent/HTTP endpoint with no `break` or `return` guard."""
    out: list[Finding] = []
    agent_attrs = {"chat", "completions", "generate", "generate_content", "invoke", "run", "post", "get"}
    for node in ast.walk(sf.tree):
        if not (isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True):
            continue
        has_exit = any(isinstance(sub, (ast.Break, ast.Return, ast.Raise)) for sub in ast.walk(node))
        if has_exit:
            continue
        has_agent_call = any(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr in agent_attrs
            for sub in ast.walk(node)
        )
        if has_agent_call:
            out.append(
                Finding(
                    "unbounded-agent-loop",
                    "high",
                    sf.rel,
                    node.lineno,
                    "Unbounded `while True:` agent/LLM loop without a break or max-turn guard",
                    "while True: <agent/LLM call with no exit>",
                    False,
                )
            )
    return out


DETECTORS: dict[str, Callable[[SourceFile], list[Finding]]] = {
    "hardcoded-secret": detect_secrets,
    "missing-timeout": detect_missing_timeout,
    "bare-except": detect_bare_except,
    "debug-true": detect_debug_true,
    "mutable-default-arg": detect_mutable_defaults,
    "unsafe-yaml-load": detect_unsafe_yaml_load,
    "shell-true": detect_shell_true,
    "sql-format": detect_sql_format,
    "unsafe-eval": detect_unsafe_eval,
    "ssl-verify-false": detect_ssl_verify_false,
    "jwt-verify-disabled": detect_jwt_verify_disabled,
    "cors-wildcard-credentials": detect_cors_wildcard_credentials,
    "weak-hash": detect_weak_hash,
    "blocking-sleep-in-async": detect_blocking_sleep_in_async,
    "unbounded-agent-loop": detect_unbounded_agent_loop,
}


def run_detectors(sf: SourceFile) -> list[Finding]:
    findings: list[Finding] = []
    for fn in DETECTORS.values():
        findings.extend(fn(sf))
    findings.sort(key=lambda f: (f.line, f.detector))
    return findings
