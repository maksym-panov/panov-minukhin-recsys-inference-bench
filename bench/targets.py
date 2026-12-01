from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import auth

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
DEFAULT_TEMPLATE = {"sessions": "$SESSIONS"}


def _expand(value):
    if isinstance(value, str):
        def sub(m):
            if m.group(1) not in os.environ:
                raise RuntimeError(f"environment variable {m.group(1)} is not set")
            return os.environ[m.group(1)]
        return _VAR.sub(sub, value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def _fill(template, session: list[int]):
    if template == "$SESSIONS":
        return [session]
    if template == "$SESSION":
        return session
    if isinstance(template, dict):
        return {k: _fill(v, session) for k, v in template.items()}
    if isinstance(template, list):
        return [_fill(v, session) for v in template]
    return template


def _get(obj, path: str):
    for part in path.split("."):
        if isinstance(obj, list):
            obj = obj[int(part)]
        elif isinstance(obj, dict):
            obj = obj[part]
        else:
            raise KeyError(part)
    return obj


@dataclass
class Target:
    name: str
    url: str
    method: str
    headers: dict
    body_template: object
    server_ms_path: str
    pricing: dict
    auth_spec: dict
    timeout_s: float
    description: str = ""
    auth: object = field(default=None, repr=False)

    def body(self, session: list[int]) -> bytes:
        return json.dumps(_fill(self.body_template, session), separators=(",", ":")).encode("utf-8")

    def request_headers(self, body: bytes) -> dict:
        h = {"Content-Type": "application/json"}
        h.update(self.headers)
        h.update(self.auth.headers(self.method, self.url, body))
        return h

    def server_ms(self, payload) -> float | None:
        for candidate in (payload, _unwrap(payload)):
            if candidate is None:
                continue
            try:
                v = _get(candidate, self.server_ms_path)
                return float(v)
            except (KeyError, IndexError, ValueError, TypeError):
                continue
        return None

    def public(self) -> dict:
        spec = {k: v for k, v in self.auth_spec.items() if k in ("type", "service", "region", "name")}
        return {"name": self.name, "description": self.description, "url": self.url, "method": self.method,
                "auth": spec, "body_template": self.body_template, "server_ms_path": self.server_ms_path,
                "pricing": self.pricing}


def _unwrap(payload):
    if isinstance(payload, dict) and isinstance(payload.get("body"), str):
        try:
            return json.loads(payload["body"])
        except json.JSONDecodeError:
            return None
    return None


def load(path: str | Path) -> Target:
    raw = json.loads(Path(path).read_text())
    spec = _expand(raw)
    t = Target(
        name=spec["name"],
        url=spec["url"],
        method=spec.get("method", "POST"),
        headers=spec.get("headers", {}),
        body_template=raw.get("body_template", DEFAULT_TEMPLATE),
        server_ms_path=spec.get("server_ms_path", "elapsed_ms"),
        pricing=spec.get("pricing", {}),
        auth_spec=spec.get("auth", {"type": "none"}),
        timeout_s=float(spec.get("timeout_s", 30)),
        description=spec.get("description", ""),
    )
    t.auth = auth.build(t.auth_spec)
    return t
