# Copyright 2026 Alibaba Cloud
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Loopback MCP bridge and infra probes must bypass ambient HTTP proxies."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Self
from unittest.mock import MagicMock, patch

import pytest

from ce_runner import infra
from ce_runner import mcp_sandbox_tools as mst

_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
)


class _RecordingProxy:
    """HTTP proxy server that records every proxied request target."""

    def __init__(self) -> None:
        self.hits: list[str] = []
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def _record_and_reply(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length:
                    self.rfile.read(length)
                proxy.hits.append(self.path)
                body = json.dumps({"via_proxy": True, "path": self.path}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                self._record_and_reply()

            def do_POST(self) -> None:
                self._record_and_reply()

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6


class _LoopbackTarget:
    """Local HTTP target simulating a sandbox container, gateway, or mock service."""

    def __init__(self, bind_host: str = "127.0.0.1") -> None:
        self.requests: list[tuple[str, str]] = []
        self._bind_host = bind_host
        target = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                target.requests.append(("GET", self.path))
                self._reply(200, {"status": "ok"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length:
                    self.rfile.read(length)
                target.requests.append(("POST", self.path))
                if self.path.startswith("/exec"):
                    self._reply(200, {"stdout": "ok\n", "stderr": "", "exit_code": 0})
                elif self.path.startswith("/reset"):
                    self._reply(200, {"reset": True})
                else:
                    self._reply(404, {"error": "not found"})

            def _reply(self, status: int, payload: dict[str, object]) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:
                pass

        server_cls = (
            _IPv6ThreadingHTTPServer if ":" in bind_host else ThreadingHTTPServer
        )
        self._httpd = server_cls((bind_host, 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    def url(self, host: str | None = None) -> str:
        if host is None:
            host = f"[{self._bind_host}]" if ":" in self._bind_host else self._bind_host
        return f"http://{host}:{self.port}"

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def _configure_ambient_proxy(monkeypatch: pytest.MonkeyPatch, proxy_url: str) -> None:
    for var in _PROXY_ENV_VARS:
        monkeypatch.setenv(var, proxy_url)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)


def _ipv6_loopback_available() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.bind(("::1", 0))
        return True
    except OSError:
        return False


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:8080/exec", True),
        ("http://127.0.1.1:8080/exec", True),
        ("http://localhost:8080/exec", True),
        ("http://LOCALHOST.:8080/exec", True),
        ("http://[::1]:8080/exec", True),
        ("http://[::ffff:127.0.0.1]:8080/exec", True),
        ("http://example.com:8080/exec", False),
        ("http://my-localhost.example.com:8080/exec", False),
        ("http://127.0.0.1.example.com:8080/exec", False),
        ("", False),
    ],
)
def test_is_loopback_url_classification(url: str, expected: bool) -> None:
    assert mst._is_loopback_url(url) is expected


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_mcp_sandbox_call_container_bypasses_ambient_proxy_for_loopback(
    monkeypatch: pytest.MonkeyPatch,
    host: str,
) -> None:
    with _RecordingProxy() as proxy, _LoopbackTarget("127.0.0.1") as target:
        _configure_ambient_proxy(monkeypatch, proxy.url)
        raw = mst._call_container(
            target.url(host),
            "Bash",
            {"command": "echo hi"},
        )

    assert json.loads(raw) == {"stdout": "ok\n", "stderr": "", "exit_code": 0}
    assert proxy.hits == []
    assert target.requests == [("POST", "/exec")]


@pytest.mark.skipif(not _ipv6_loopback_available(), reason="IPv6 loopback unavailable")
def test_mcp_sandbox_call_container_bypasses_ambient_proxy_for_ipv6_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _RecordingProxy() as proxy, _LoopbackTarget("::1") as target:
        _configure_ambient_proxy(monkeypatch, proxy.url)
        raw = mst._call_container(
            target.url("[::1]"),
            "Bash",
            {"command": "echo hi"},
        )

    assert json.loads(raw) == {"stdout": "ok\n", "stderr": "", "exit_code": 0}
    assert proxy.hits == []
    assert target.requests == [("POST", "/exec")]


def test_mcp_sandbox_call_container_honors_proxy_for_non_loopback_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _RecordingProxy() as proxy:
        _configure_ambient_proxy(monkeypatch, proxy.url)
        raw = mst._call_container(
            "http://sandbox.example.invalid:8080",
            "Bash",
            {"command": "echo hi"},
        )

    assert json.loads(raw) == {
        "via_proxy": True,
        "path": "http://sandbox.example.invalid:8080/exec",
    }
    assert proxy.hits == ["http://sandbox.example.invalid:8080/exec"]


def test_infra_check_gateway_bypasses_ambient_proxy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with _RecordingProxy() as proxy, _LoopbackTarget("127.0.0.1") as target:
        _configure_ambient_proxy(monkeypatch, proxy.url)
        cfg = tmp_path / "openclaw.json"
        cfg.write_text(
            json.dumps({"gateway": {"port": target.port}}),
            encoding="utf-8",
        )
        result = infra.check_gateway(str(cfg))

    assert result == target.port
    assert proxy.hits == []
    assert target.requests == [("GET", "/health")]


def test_infra_restart_gateway_readiness_poll_bypasses_ambient_proxy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ok_proc = MagicMock(returncode=0, stdout=b"", stderr=b"")
    with _RecordingProxy() as proxy, _LoopbackTarget("127.0.0.1") as target:
        _configure_ambient_proxy(monkeypatch, proxy.url)
        cfg = tmp_path / "openclaw.json"
        cfg.write_text(
            json.dumps({"gateway": {"port": target.port, "mode": "local"}}),
            encoding="utf-8",
        )
        with (
            patch.object(infra, "_check_user_bus"),
            patch.object(infra.subprocess, "run", return_value=ok_proc),
            patch.object(infra.time, "sleep"),
        ):
            assert infra.restart_gateway(str(cfg), target.port) is True

    assert proxy.hits == []
    assert target.requests == [("GET", "/health")]


def test_infra_reset_services_bypasses_ambient_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _RecordingProxy() as proxy, _LoopbackTarget("127.0.0.1") as target:
        _configure_ambient_proxy(monkeypatch, proxy.url)
        monkeypatch.setattr(infra, "RESET_PATHS", {target.port: "/reset"})
        infra.reset_services(None)

    assert proxy.hits == []
    assert target.requests == [("POST", "/reset")]
