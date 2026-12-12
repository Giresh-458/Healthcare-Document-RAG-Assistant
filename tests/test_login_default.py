"""Login is opt-in: off by default (open demo), and always on in the secured Compose deployment."""
import os
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AUTH_", "OIDC_", "PRIVACY_", "LOCAL_LOGIN"))}
    env.update(extra)
    env["DATA_DIR"] = os.environ["DATA_DIR"]
    return env


def test_login_is_off_unless_someone_turns_it_on():
    code = "import app.config as c; print(c.AUTH_ENABLED)"
    off = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=_clean_env(), cwd=ROOT)
    assert off.stdout.strip() == "False", off.stderr[-300:]
    on = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=_clean_env(AUTH_ENABLED="true"), cwd=ROOT)
    assert on.stdout.strip() == "True"


def test_a_default_install_serves_everything_without_signing_in():
    code = (
        "from fastapi.testclient import TestClient\n"
        "from app.main import app\n"
        "c = TestClient(app)\n"
        "print(c.get('/auth/config').json()['auth_enabled'], c.get('/documents', params={'session_id': 'x' * 20}).status_code)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=_clean_env(WARMUP_EMBEDDINGS="false"), cwd=ROOT)
    assert result.stdout.strip().splitlines()[-1] == "False 200", result.stderr[-400:]


def test_the_secured_compose_deployment_does_not_depend_on_the_default():
    compose = yaml.safe_load(open(os.path.join(ROOT, "docker-compose.yml"), encoding="utf-8"))
    assert compose["services"]["app"]["environment"]["AUTH_ENABLED"] == "true"


def test_strict_privacy_mode_still_refuses_to_run_without_login():
    env = _clean_env(PRIVACY_MODE="strict", LOCAL_LLM_MODEL="m", RETENTION_DAYS="30")
    result = subprocess.run([sys.executable, "-c", "import app.config"], capture_output=True, text=True, env=env, cwd=ROOT)
    assert result.returncode != 0 and "AUTH_ENABLED" in result.stderr
