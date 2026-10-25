"""Request hardening for the API: API-key auth, rate limiting, failed-auth lockout, size caps, security headers.

Scope and honest limits
- This is a single shared API key plus in-memory limits. It is a guardrail for a single-analyst or demo deployment.
  It is NOT user management, roles, or multi-tenant isolation, and the limits reset when the process restarts.
- Run behind TLS (a reverse proxy) for anything beyond localhost; the key travels in a request header.
- Rate limits are keyed on the TCP peer address; behind a proxy that is the proxy unless it is configured otherwise.
"""
from __future__ import annotations

import hmac
import json
import logging
import time
from collections import defaultdict, deque

log = logging.getLogger("echoforensics.security")

SECURITY_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
    (b"cross-origin-resource-policy", b"same-site"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'"),
]
PUBLIC_PATHS = {"/health"}


class SlidingWindow:
    def __init__(self, limit: int, window_s: float, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window_s, clock
        self.hits: dict[str, deque] = defaultdict(deque)

    def _trim(self, key: str) -> deque:
        q, now = self.hits[key], self.clock()
        while q and now - q[0] > self.window:
            q.popleft()
        return q

    def allow(self, key: str) -> bool:
        q = self._trim(key)
        if len(q) >= self.limit:
            return False
        q.append(self.clock())
        return True

    def add(self, key: str) -> None:
        self._trim(key).append(self.clock())

    def blocked(self, key: str) -> bool:
        return len(self._trim(key)) >= self.limit


class SecurityMiddleware:
    """Pure-ASGI middleware (does not buffer or break streamed uploads)."""

    def __init__(self, app, *, api_key: str | None, rate_limit_per_min: int = 240, max_json_bytes: int = 1_000_000,
                 max_upload_bytes: int = 100 * 1024 * 1024, auth_failures_per_min: int = 10, clock=time.monotonic):
        self.app = app
        self.key = api_key.encode() if api_key else None
        self.rate = SlidingWindow(rate_limit_per_min, 60.0, clock)
        self.fails = SlidingWindow(auth_failures_per_min, 60.0, clock)
        self.max_json = max_json_bytes
        self.max_upload = max_upload_bytes

    @staticmethod
    def _client(scope) -> str:
        c = scope.get("client")
        return c[0] if c else "unknown"

    async def _reply(self, send, status: int, detail: str, extra=()):
        body = json.dumps({"detail": detail}).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                *SECURITY_HEADERS, *extra]})
        await send({"type": "http.response.body", "body": body})

    def _presented_key(self, headers: dict[bytes, bytes]) -> bytes:
        if b"x-api-key" in headers:
            return headers[b"x-api-key"]
        auth = headers.get(b"authorization", b"")
        return auth[7:].strip() if auth.lower().startswith(b"bearer ") else b""

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path, method, client = scope["path"], scope["method"], self._client(scope)
        headers = dict(scope.get("headers", []))

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                have = {k.lower() for k, _ in message.get("headers", [])}
                message = {**message, "headers": [*message.get("headers", []),
                                                  *[h for h in SECURITY_HEADERS if h[0] not in have]]}
            await send(message)

        if method == "OPTIONS" or path in PUBLIC_PATHS:   # CORS preflight and health carry no data
            return await self.app(scope, receive, send_with_headers)
        if self.fails.blocked(client):
            return await self._reply(send, 429, "Too many failed authentication attempts; wait a minute.",
                                     [(b"retry-after", b"60")])
        if self.key is not None:
            if not hmac.compare_digest(self._presented_key(headers), self.key):
                self.fails.add(client)
                log.warning("rejected request without a valid API key: %s %s from %s", method, path, client)
                return await self._reply(send, 401, "A valid API key is required (X-API-Key header).",
                                         [(b"www-authenticate", b"Bearer")])
        if not self.rate.allow(client):
            return await self._reply(send, 429, "Rate limit exceeded.", [(b"retry-after", b"60")])
        try:
            declared = int(headers.get(b"content-length", b"0") or 0)
        except ValueError:
            return await self._reply(send, 400, "Invalid Content-Length.")
        is_upload = method == "POST" and path == "/api/v1/evidence"
        if is_upload and declared > self.max_upload + 64 * 1024:   # multipart overhead allowance
            return await self._reply(send, 413, "Upload exceeds the configured size limit.")
        if method in ("POST", "PUT", "PATCH") and not is_upload and declared > self.max_json:
            return await self._reply(send, 413, "Request body too large.")
        await self.app(scope, receive, send_with_headers)
