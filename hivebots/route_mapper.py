"""AST & File-System Route Mapper: maps live failing HTTP paths to exact source handlers.

Supports:
- Python FastAPI / Starlette (`@app.get/post/...`, `@router.*`, `APIRouter(prefix=...)`, `Route(...)`)
- Python Flask (`@app.route(...)`, `@bp.route(...)`)
- JS / TS Express & Fastify (`app.get(...)`, `router.post(...)`)
- Next.js App Router (`app/api/.../route.ts` / `route.js`)
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

EXCLUDED_DIRS = {
    ".git",
    ".hivegate",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".next",
    "build",
    "dist",
}

_PY_HTTP_METHODS = {"get", "post", "put", "delete", "patch", "head", "options", "api_route", "route"}
_JS_ROUTE_RE = re.compile(
    r"\b(?:app|router|fastify|server)\.(get|post|put|delete|patch|all)\s*\(\s*['\"`]([^'\"`]+)['\"`]",
    re.I,
)


@dataclass
class RouteBinding:
    """One discovered HTTP route handler in the target codebase."""

    file: str
    line: int
    end_line: int
    handler_name: str
    framework: str
    methods: tuple[str, ...]
    path_template: str
    app_var: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["methods"] = list(self.methods)
        return d


def _normalize_path(path: str) -> str:
    clean = path.split("?", 1)[0].strip()
    if not clean.startswith("/"):
        clean = "/" + clean
    if len(clean) > 1 and clean.endswith("/"):
        clean = clean[:-1]
    return clean


def _template_to_regex(template: str) -> re.Pattern[str]:
    norm = _normalize_path(template)
    # Escape static parts, convert {param}, {param:path}, :param, [param], <int:param>
    parts = norm.split("/")
    regex_parts: list[str] = []
    for part in parts:
        if not part:
            continue
        if (part.startswith("{") and part.endswith("}")) or (part.startswith("<") and part.endswith(">")):
            if ":path" in part:
                regex_parts.append(".+")
            else:
                regex_parts.append("[^/]+")
        elif part.startswith(":"):
            regex_parts.append("[^/]+")
        elif part.startswith("[...") and part.endswith("]"):
            regex_parts.append(".+")
        elif part.startswith("[") and part.endswith("]"):
            regex_parts.append("[^/]+")
        else:
            regex_parts.append(re.escape(part))
    return re.compile("^/" + "/".join(regex_parts) + "$")


def _extract_str_const(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _extract_methods_kw(call: ast.Call, default_method: str) -> tuple[str, ...]:
    for kw in call.keywords:
        if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
            vals = [
                el.value.upper()
                for el in kw.value.elts
                if isinstance(el, ast.Constant) and isinstance(el.value, str)
            ]
            if vals:
                return tuple(vals)
    if default_method in {"api_route", "route"}:
        return ("GET", "POST")
    return (default_method.upper(),)


class RouteMapper:
    """Indexes HTTP routes in a project and resolves live failing paths to exact source handlers."""

    def __init__(self, project_root: str | Path) -> None:
        self.root = Path(project_root).resolve()
        self.routes: list[RouteBinding] = []
        self._compiled: list[tuple[re.Pattern[str], RouteBinding]] = []
        self.index()

    def index(self) -> list[RouteBinding]:
        self.routes = []
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS and not d.endswith(".egg-info"))
            for name in sorted(filenames):
                full = Path(dirpath) / name
                rel = full.relative_to(self.root).as_posix()
                if name.endswith(".py"):
                    self._scan_python_file(full, rel)
                elif name.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs")):
                    self._scan_js_file(full, rel)

        self._compiled = [(_template_to_regex(r.path_template), r) for r in self.routes]
        return self.routes

    def _scan_python_file(self, full: Path, rel: str) -> None:
        try:
            text = full.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text)
        except (OSError, SyntaxError):
            return

        # Track APIRouter(prefix="...") or Blueprint(..., url_prefix="...") variables
        prefixes: dict[str, str] = {}
        app_vars: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                func = node.value.func
                fname = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
                if fname in {"FastAPI", "Starlette", "Flask"}:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            app_vars.add(tgt.id)
                if fname in {"APIRouter", "Blueprint"}:
                    pref = ""
                    for kw in node.value.keywords:
                        if kw.arg in {"prefix", "url_prefix"}:
                            pref = _extract_str_const(kw.value) or ""
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            prefixes[tgt.id] = pref.rstrip("/")

        primary_app_var = sorted(app_vars)[0] if app_vars else None

        # Decorated functions (@app.post("/tools/refund"), @router.get("/orders/{id}"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                        attr = dec.func.attr.lower()
                        if attr not in _PY_HTTP_METHODS:
                            continue
                        raw_path = _extract_str_const(dec.args[0]) if dec.args else None
                        if raw_path is None:
                            for kw in dec.keywords:
                                if kw.arg in {"path", "rule"}:
                                    raw_path = _extract_str_const(kw.value)
                        if not raw_path:
                            continue
                        owner = dec.func.value.id if isinstance(dec.func.value, ast.Name) else ""
                        prefix = prefixes.get(owner, "")
                        full_path = _normalize_path(f"{prefix}/{raw_path.lstrip('/')}" if prefix else raw_path)
                        methods = _extract_methods_kw(dec, attr)
                        framework = "flask" if attr == "route" else "fastapi"
                        self.routes.append(
                            RouteBinding(
                                file=rel,
                                line=node.lineno,
                                end_line=getattr(node, "end_lineno", node.lineno),
                                handler_name=node.name,
                                framework=framework,
                                methods=methods,
                                path_template=full_path,
                                app_var=owner if owner in app_vars else primary_app_var,
                            )
                        )

        # Starlette Route("/path", handler, methods=[...])
        fn_map = {
            n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fname = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                if fname == "Route" and len(node.args) >= 2:
                    raw_path = _extract_str_const(node.args[0])
                    handler = node.args[1].id if isinstance(node.args[1], ast.Name) else ""
                    if raw_path and handler:
                        fn_node = fn_map.get(handler)
                        self.routes.append(
                            RouteBinding(
                                file=rel,
                                line=fn_node.lineno if fn_node else node.lineno,
                                end_line=getattr(fn_node, "end_lineno", node.lineno) if fn_node else node.lineno,
                                handler_name=handler,
                                framework="starlette",
                                methods=_extract_methods_kw(node, "route"),
                                path_template=_normalize_path(raw_path),
                                app_var=primary_app_var,
                            )
                        )

    def _scan_js_file(self, full: Path, rel: str) -> None:
        try:
            text = full.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return

        # Next.js App Router: app/api/.../route.ts
        parts = Path(rel).parts
        if Path(rel).stem == "route" and "app" in parts:
            idx = parts.index("app")
            route_parts = parts[idx + 1 : -1]
            path_tmpl = _normalize_path("/" + "/".join(route_parts))
            exported = tuple(
                m.group(1).upper()
                for m in re.finditer(r"export\s+(?:async\s+)?function\s+(GET|POST|PUT|DELETE|PATCH)\b", text)
            ) or ("GET", "POST")
            self.routes.append(
                RouteBinding(
                    file=rel,
                    line=1,
                    end_line=max(1, len(text.splitlines())),
                    handler_name="route",
                    framework="nextjs",
                    methods=exported,
                    path_template=path_tmpl,
                )
            )
            return

        for m in _JS_ROUTE_RE.finditer(text):
            method = m.group(1).upper()
            raw_path = m.group(2)
            line_no = text.count("\n", 0, m.start()) + 1
            self.routes.append(
                RouteBinding(
                    file=rel,
                    line=line_no,
                    end_line=min(len(text.splitlines()), line_no + 25),
                    handler_name=f"{method.lower()}_{raw_path.strip('/').replace('/', '_') or 'root'}",
                    framework="express",
                    methods=("GET", "POST", "PUT", "DELETE", "PATCH") if method == "ALL" else (method,),
                    path_template=_normalize_path(raw_path),
                )
            )

    def match(self, method: str, path: str, tool: str | None = None) -> RouteBinding | None:
        """Resolve a live HTTP (method, path) or tool name to the exact RouteBinding."""
        norm = _normalize_path(path)
        m_upper = method.upper()

        # 1. Exact path + method match
        for rx, binding in self._compiled:
            if rx.match(norm) and (m_upper in binding.methods or "*" in binding.methods):
                return binding

        # 2. Exact path match ignoring method
        for rx, binding in self._compiled:
            if rx.match(norm):
                return binding

        # 3. Suffix match (handles /v1/proxy/<target>/api/... or mounted prefixes)
        for binding in self.routes:
            tmpl = binding.path_template
            if norm.endswith(tmpl) and (m_upper in binding.methods or not binding.methods):
                return binding

        # 4. Tool name fallback (/tools/<tool> or handler name == tool)
        if tool:
            clean_tool = tool.split(":")[-1].strip()
            for binding in self.routes:
                if binding.handler_name == clean_tool or binding.path_template.endswith(f"/{clean_tool}"):
                    return binding
        return None

    def read_snippet(self, binding: RouteBinding, *, context_lines: int = 12) -> str:
        """Read the route handler source code with line numbers."""
        full = self.root / binding.file
        if not full.is_file():
            return ""
        lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
        lo = max(1, binding.line - context_lines)
        hi = min(len(lines), binding.end_line + context_lines)
        return "\n".join(f"{i:4d} | {lines[i - 1]}" for i in range(lo, hi + 1))
