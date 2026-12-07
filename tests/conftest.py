import pytest

from app.rate_limit import limiter


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """Rate-limit state is process-global; isolate every test from the others."""
    limiter.reset()
    yield
    limiter.reset()
