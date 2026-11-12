"""Deterministic Schema & MCP Tool Enforcer with an Auto-Repair Loop.

Intercepts agent tool calls and structured outputs:
1. Validates payloads against strict JSON Schemas / Pydantic definitions.
2. Supports Model Context Protocol (MCP) inputSchema specifications.
3. Automatically repairs common agent formatting defects (type coercion,
   stringified JSON, numeric stripping, default injection) behind the scenes
   before forwarding to execution.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any


class SchemaValidationError(Exception):
    """Raised when an agent tool payload fails schema validation and auto-repair."""

    def __init__(self, tool: str, errors: list[str]) -> None:
        self.tool = tool
        self.errors = errors
        super().__init__(f"Tool '{tool}' schema validation failed: {'; '.join(errors)}")


class SchemaEnforcer:
    """Validates tool arguments against registered JSON Schemas / MCP tools with auto-repair."""

    def __init__(self) -> None:
        self._schemas: dict[str, dict[str, Any]] = {}
        self._mcp_tools: dict[str, dict[str, Any]] = {}

    def register_tool_schema(self, tool_name: str, schema: dict[str, Any]) -> None:
        """Register a JSON Schema for a tool or `path:/...` route template."""
        self._schemas[tool_name] = schema

    def unregister_tool_schema(self, tool_name: str) -> bool:
        """Remove a previously registered schema (used when retiring an Edge Shield)."""
        return self._schemas.pop(tool_name, None) is not None

    def resolve_schema_key(self, tool_name: str, path: str | None = None) -> str | None:
        """Return matching schema key for a tool name or normalized HTTP route path."""
        if tool_name in self._schemas:
            return tool_name
        if not path:
            return None
        clean_path = "/" + path.split("?", 1)[0].strip().lstrip("/")
        if f"path:{clean_path}" in self._schemas:
            return f"path:{clean_path}"
        # Match parameterized path templates e.g. path:/api/orders/{order_id}/refund
        for key in self._schemas:
            if not key.startswith("path:"):
                continue
            tmpl = key[5:].strip()
            parts = [p for p in tmpl.strip("/").split("/") if p]
            rx_parts = ["[^/]+" if (p.startswith("{") and p.endswith("}")) or p.startswith(":") else re.escape(p) for p in parts]
            rx = "^/" + "/".join(rx_parts) + "$"
            if re.match(rx, clean_path):
                return key
        return None

    def register_mcp_tool(self, tool_spec: dict[str, Any]) -> str:
        """Register a tool defined according to the Model Context Protocol (MCP)."""
        name = tool_spec.get("name")
        if not name:
            raise ValueError("MCP tool specification must contain a 'name'")
        schema = tool_spec.get("inputSchema") or {"type": "object", "properties": {}}
        self._schemas[name] = schema
        self._mcp_tools[name] = tool_spec
        return name

    def get_schema(self, tool_name: str) -> dict[str, Any] | None:
        return self._schemas.get(tool_name)

    def list_schemas(self) -> dict[str, dict[str, Any]]:
        return dict(self._schemas)

    def validate_and_repair(
        self,
        tool_name: str,
        payload: dict[str, Any] | Any,
        *,
        auto_repair: bool = True,
    ) -> tuple[bool, dict[str, Any], list[str]]:
        """Validate and repair payload against tool schema.

        Returns: (is_valid, final_payload, list_of_notes_or_errors)
        """
        schema = self._schemas.get(tool_name)
        if not schema:
            # If no schema is registered for this tool, permit it without restriction
            return True, payload if isinstance(payload, dict) else {}, []

        errors: list[str] = []
        fixes: list[str] = []

        # If payload was sent as stringified JSON, attempt unmarshaling
        if isinstance(payload, str):
            if auto_repair:
                try:
                    payload = json.loads(payload)
                    fixes.append("parsed_stringified_json_root")
                except Exception:
                    return False, {}, ["root payload is an invalid JSON string"]
            else:
                return False, {}, ["root payload must be an object, got string"]

        if not isinstance(payload, dict):
            return False, {}, [f"payload must be a JSON object, got {type(payload).__name__}"]

        working_payload = copy.deepcopy(payload)
        properties: dict[str, Any] = schema.get("properties", {})
        required: list[str] = schema.get("required", [])

        # Auto-inject defaults for missing properties with default definitions
        if auto_repair:
            for prop_name, prop_spec in properties.items():
                if (prop_name not in working_payload or working_payload[prop_name] is None) and "default" in prop_spec:
                    working_payload[prop_name] = prop_spec["default"]
                    fixes.append(f"injected_default_for_{prop_name}")

        # Check required properties
        for req_prop in required:
            if req_prop not in working_payload or working_payload[req_prop] is None:
                errors.append(f"missing required property '{req_prop}'")

        # Validate and coerce property types
        for prop_name, prop_spec in properties.items():
            if prop_name not in working_payload:
                continue

            val = working_payload[prop_name]
            expected_type = prop_spec.get("type")
            if not expected_type or val is None:
                continue

            # Number / Integer validation & coercion
            if expected_type in ("number", "integer"):
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    if expected_type == "integer" and not isinstance(val, int) and val.is_integer():
                        working_payload[prop_name] = int(val)
                elif auto_repair and isinstance(val, str):
                    # Strip currency symbols, commas, and whitespace: e.g. "$250.00 USD" -> 250.0
                    clean_num = re.sub(r"[^\d.-]", "", val.strip())
                    try:
                        parsed_num = float(clean_num) if "." in clean_num else int(clean_num)
                        if expected_type == "integer":
                            parsed_num = int(parsed_num)
                        working_payload[prop_name] = parsed_num
                        fixes.append(f"coerced_string_to_numeric_{prop_name}")
                    except ValueError:
                        errors.append(f"property '{prop_name}' cannot be parsed as {expected_type}")
                else:
                    errors.append(f"property '{prop_name}' must be a {expected_type}")

                # Bound checks (with opt-in edge-shield clamping when x-clamp-minimum/maximum is set)
                num_val = working_payload.get(prop_name)
                if isinstance(num_val, (int, float)):
                    if "minimum" in prop_spec and num_val < prop_spec["minimum"]:
                        if auto_repair and prop_spec.get("x-clamp-minimum"):
                            working_payload[prop_name] = prop_spec["minimum"]
                            fixes.append(f"clamped_minimum_{prop_name}")
                        else:
                            errors.append(f"property '{prop_name}' value {num_val} is less than minimum {prop_spec['minimum']}")
                    if "maximum" in prop_spec and num_val > prop_spec["maximum"]:
                        if auto_repair and prop_spec.get("x-clamp-maximum"):
                            working_payload[prop_name] = prop_spec["maximum"]
                            fixes.append(f"clamped_maximum_{prop_name}")
                        else:
                            errors.append(f"property '{prop_name}' value {num_val} exceeds maximum {prop_spec['maximum']}")

            # String validation & coercion
            elif expected_type == "string":
                if not isinstance(val, str):
                    if auto_repair and isinstance(val, (int, float, bool)):
                        working_payload[prop_name] = str(val)
                        fixes.append(f"coerced_{type(val).__name__}_to_string_{prop_name}")
                    else:
                        errors.append(f"property '{prop_name}' must be a string")

            # Boolean validation & coercion
            elif expected_type == "boolean":
                if not isinstance(val, bool):
                    if auto_repair and isinstance(val, str):
                        lower = val.strip().lower()
                        if lower in ("true", "1", "yes"):
                            working_payload[prop_name] = True
                            fixes.append(f"coerced_string_to_bool_{prop_name}")
                        elif lower in ("false", "0", "no"):
                            working_payload[prop_name] = False
                            fixes.append(f"coerced_string_to_bool_{prop_name}")
                        else:
                            errors.append(f"property '{prop_name}' must be a boolean")
                    elif auto_repair and isinstance(val, (int, float)):
                        working_payload[prop_name] = bool(val)
                        fixes.append(f"coerced_int_to_bool_{prop_name}")
                    else:
                        errors.append(f"property '{prop_name}' must be a boolean")

            # Array validation & coercion
            elif expected_type == "array":
                if not isinstance(val, list):
                    if auto_repair and isinstance(val, str):
                        try:
                            parsed_arr = json.loads(val)
                            if isinstance(parsed_arr, list):
                                working_payload[prop_name] = parsed_arr
                                fixes.append(f"parsed_string_to_array_{prop_name}")
                            else:
                                working_payload[prop_name] = [s.strip() for s in val.split(",") if s.strip()]
                                fixes.append(f"split_csv_to_array_{prop_name}")
                        except Exception:
                            working_payload[prop_name] = [s.strip() for s in val.split(",") if s.strip()]
                            fixes.append(f"split_csv_to_array_{prop_name}")
                    else:
                        errors.append(f"property '{prop_name}' must be an array")

        if errors:
            return False, payload if isinstance(payload, dict) else {}, errors

        notes = [f"auto_repaired:{fix}" for fix in fixes] if fixes else []
        return True, working_payload, notes

    def reset(self) -> None:
        self._schemas.clear()
        self._mcp_tools.clear()
