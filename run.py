"""Start the FastAPI backend and the Streamlit UI together (single-container mode).

Environment:
- BACKEND_HOST (default 127.0.0.1): bind address for the API. The UI reaches it
  on localhost, so the API stays private unless you set 0.0.0.0 deliberately.
- BACKEND_PORT (default 8000): API port.
- PORT (default 8501): Streamlit port (many PaaS platforms set PORT).
"""
import os
os.environ["USE_TF"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import signal
import subprocess
import sys
import time
import urllib.request

BACKEND_STARTUP_TIMEOUT_SEC = 120


def _wait_for_backend(url: str, proc: subprocess.Popen, timeout: float) -> bool:
    """Poll the health endpoint until it answers, the process dies, or time runs out."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(1)
    return False


def _prepare_sso_secrets() -> None:
    """Give Streamlit its [auth] settings, built from the OIDC_* variables.

    The file is written into the data directory (mode 600) and registered with
    STREAMLIT_SECRETS_FILES. A deployment that already sets that variable, or
    keeps its own .streamlit/secrets.toml with an [auth] section, is left alone.
    """
    from app import config, oidc

    if not config.OIDC_ENABLED or os.environ.get("STREAMLIT_SECRETS_FILES"):
        return
    path = oidc.write_streamlit_secrets(os.path.join(config.DATA_DIR, ".streamlit-secrets.toml"))
    os.environ["STREAMLIT_SECRETS_FILES"] = path
    print(f"[INFO] Single sign-on enabled ({config.OIDC_ISSUER}); Streamlit auth settings written to {path}", flush=True)


def _handle_sigterm(signum, frame):
    # Container runtimes send SIGTERM; unwind through `finally` to stop children.
    raise SystemExit(0)


def main():
    signal.signal(signal.SIGTERM, _handle_sigterm)
    backend_host = os.environ.get("BACKEND_HOST", "127.0.0.1")
    backend_port = os.environ.get("BACKEND_PORT", "8000")
    streamlit_port = os.environ.get("PORT", "8501")
    forwarded_allow_ips = os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1")
    # Streamlit defaults to accepting 200 MB uploads; match the API's limit instead.
    max_upload_mb = max(1, -(-int(os.environ.get("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024))) // (1024 * 1024)))
    os.environ.setdefault("API_URL", f"http://127.0.0.1:{backend_port}")

    print("[INFO] Starting Healthcare Document RAG Assistant...", flush=True)
    _prepare_sso_secrets()
    print(f"[INFO] Starting FastAPI backend on http://{backend_host}:{backend_port}...", flush=True)
    backend = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "app.main:app", "--host", backend_host, "--port", backend_port,
            # Honour X-Forwarded-For only from these addresses (the Streamlit
            # server on this host), so clients cannot choose their own address.
            "--proxy-headers", "--forwarded-allow-ips", forwarded_allow_ips,
        ],
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    frontend = None

    try:
        health_url = f"http://127.0.0.1:{backend_port}/health"
        if not _wait_for_backend(health_url, backend, BACKEND_STARTUP_TIMEOUT_SEC):
            print("[ERROR] FastAPI backend did not become healthy; shutting down.", flush=True)
            sys.exit(1)

        print(f"[INFO] Starting Streamlit frontend on port {streamlit_port}...", flush=True)
        frontend = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
                "--server.port", streamlit_port,
                "--server.address", "0.0.0.0",
                "--server.headless", "true",
                "--server.maxUploadSize", str(max_upload_mb),
                "--browser.gatherUsageStats", "false",
                # Headless Streamlit otherwise looks up the host's public IP for
                # its welcome banner; skipping the banner skips that lookup.
                "--logger.hideWelcomeMessage", "true",
            ],
            stdout=sys.stdout,
            stderr=sys.stderr,
        )

        while True:
            backend_code = backend.poll()
            if backend_code is not None:
                print(f"[ERROR] FastAPI backend exited unexpectedly with code {backend_code}", flush=True)
                sys.exit(1)
            frontend_code = frontend.poll()
            if frontend_code is not None:
                print(f"[ERROR] Streamlit frontend exited with code {frontend_code}", flush=True)
                sys.exit(1)
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[INFO] Terminating backend and frontend processes...", flush=True)
    finally:
        for proc in (frontend, backend):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
