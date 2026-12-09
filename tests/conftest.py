import atexit
import os
import shutil
import tempfile

# Point every store at a fresh temporary folder before any app module is
# imported, so tests never read or write the real data/ folder and one run's
# uploads cannot change the next run's results.
_TEST_DATA_DIR = tempfile.mkdtemp(prefix="healthrag-tests-")
os.environ["DATA_DIR"] = _TEST_DATA_DIR
os.environ["CHROMA_DIR"] = os.path.join(_TEST_DATA_DIR, "chroma")
os.environ["METRICS_DIR"] = os.path.join(_TEST_DATA_DIR, "metrics")
os.environ["UPLOAD_DIR"] = os.path.join(_TEST_DATA_DIR, "uploads")
# The suite exercises the legacy session mode; tests/test_auth.py switches
# authentication on explicitly.
os.environ["AUTH_ENABLED"] = "false"
atexit.register(shutil.rmtree, _TEST_DATA_DIR, ignore_errors=True)

import pytest

from app.rate_limit import limiter


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """Rate-limit state is process-global; isolate every test from the others."""
    limiter.reset()
    yield
    limiter.reset()
