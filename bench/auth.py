from __future__ import annotations

import os
import subprocess
import time


def _resolve(value: str) -> str:
    if value.startswith("$"):
        name = value[1:]
        if name not in os.environ:
            raise RuntimeError(f"environment variable {name} is not set")
        return os.environ[name]
    return value


class NoAuth:
    def headers(self, method: str, url: str, body: bytes) -> dict:
        return {}


class HeaderAuth:
    def __init__(self, spec: dict):
        self.name = spec.get("name", "Authorization")
        self.value = _resolve(spec["value"])

    def headers(self, method: str, url: str, body: bytes) -> dict:
        return {self.name: self.value}


class BearerCommandAuth:
    def __init__(self, spec: dict):
        self.command = spec["command"]
        self.ttl = float(spec.get("refresh_s", 600))
        self.token = ""
        self.fetched = 0.0

    def headers(self, method: str, url: str, body: bytes) -> dict:
        if not self.token or time.monotonic() - self.fetched > self.ttl:
            out = subprocess.run(self.command, shell=True, check=True, capture_output=True, text=True)
            self.token = out.stdout.strip()
            self.fetched = time.monotonic()
        return {"Authorization": f"Bearer {self.token}"}


class AwsSigV4Auth:
    def __init__(self, spec: dict):
        try:
            import botocore.session
            from botocore.auth import SigV4Auth
            from botocore.awsrequest import AWSRequest
        except ImportError as exc:
            raise RuntimeError("aws_sigv4 needs botocore: pip install botocore") from exc
        self._SigV4Auth = SigV4Auth
        self._AWSRequest = AWSRequest
        session = botocore.session.Session(profile=spec.get("profile"))
        self.region = spec.get("region") or session.get_config_variable("region")
        if not self.region:
            raise RuntimeError("aws_sigv4 needs a region in the target or the AWS config")
        self.service = spec["service"]
        self.credentials = session.get_credentials()
        if self.credentials is None:
            raise RuntimeError("no AWS credentials found")

    def headers(self, method: str, url: str, body: bytes) -> dict:
        req = self._AWSRequest(method=method, url=url, data=body,
                               headers={"Content-Type": "application/json"})
        self._SigV4Auth(self.credentials.get_frozen_credentials(), self.service, self.region).add_auth(req)
        return {k: v for k, v in req.headers.items() if k.lower() != "content-type"}


def build(spec: dict | None):
    spec = spec or {"type": "none"}
    kind = spec.get("type", "none")
    if kind == "none":
        return NoAuth()
    if kind == "header":
        return HeaderAuth(spec)
    if kind == "bearer_command":
        return BearerCommandAuth(spec)
    if kind == "aws_sigv4":
        return AwsSigV4Auth(spec)
    raise ValueError(f"unknown auth type {kind!r}")
