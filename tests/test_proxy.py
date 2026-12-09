"""Real client addresses behind a reverse proxy, for per-client rate limiting."""
import socket
import threading
import time

import httpx
import pytest
import uvicorn

import app.main as main_module
from app import config
from app.main import app
from app.proxy import forwarded_client_ip


@pytest.mark.parametrize("header,expected", [
    ("203.0.113.9", "203.0.113.9"),
    # The nearest proxy appends last; earlier entries come from the client.
    ("1.2.3.4, 203.0.113.9", "203.0.113.9"),
    ("  203.0.113.9  ", "203.0.113.9"),
    ("2001:db8::7", "2001:db8::7"),
    ("2001:0db8:0000:0000:0000:0000:0000:0007", "2001:db8::7"),
    ("", None),
    (None, None),
    (",,", None),
    ("unknown", None),
    ("1.2.3.4, not-an-ip", None),
    ("203.0.113.9\r\nX-Evil: 1", None),
    ("<script>alert(1)</script>", None),
    ("999.1.1.1", None),
])
def test_forwarded_client_ip_only_returns_valid_addresses(header, expected):
    assert forwarded_client_ip(header) == expected


@pytest.fixture
def served(monkeypatch, tmp_path):
    """Run the real app under uvicorn with the given trusted-proxy setting."""
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    monkeypatch.setattr(config, "AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setattr(config, "AUTH_SECRET_KEY", "s" * 48)
    monkeypatch.setattr(config, "WARMUP_EMBEDDINGS", False)
    monkeypatch.setattr(config, "RATE_LIMIT_LOGIN_PER_IP", 2)
    monkeypatch.setattr(main_module, "UPLOAD_DIR", str(tmp_path / "uploads"))
    servers = []

    def start(forwarded_allow_ips):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="warning",
            proxy_headers=True, forwarded_allow_ips=forwarded_allow_ips,
        ))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.time() + 20
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        assert server.started
        servers.append((server, thread))
        return f"http://127.0.0.1:{port}"

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=10)


def _attempt(base, forwarded_for=None):
    headers = {"X-Forwarded-For": forwarded_for} if forwarded_for else {}
    return httpx.post(f"{base}/auth/login", json={"username": "nobody", "password": "x"}, headers=headers, timeout=10).status_code


def test_clients_behind_a_trusted_proxy_get_separate_login_limits(served):
    base = served("127.0.0.1")  # the proxy/UI connects from loopback, as in the container
    assert [_attempt(base, "203.0.113.1") for _ in range(3)] == [401, 401, 429]
    # A different visitor is not affected by the first one's attempts.
    assert _attempt(base, "203.0.113.2") == 401


def test_forwarded_addresses_are_ignored_from_an_untrusted_peer(served):
    base = served("10.99.99.99")  # loopback is NOT a trusted proxy here
    # A client cannot dodge the limit by changing the header on every request.
    results = [_attempt(base, f"203.0.113.{n}") for n in range(1, 5)]
    assert results == [401, 401, 429, 429]


def test_without_a_forwarded_header_all_clients_share_the_peer_address(served):
    base = served("127.0.0.1")
    assert [_attempt(base) for _ in range(3)] == [401, 401, 429]
