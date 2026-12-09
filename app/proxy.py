"""Client-address handling for deployments behind a reverse proxy.

In the container setup the browser talks to a reverse proxy (Caddy), which talks
to Streamlit, which talks to the API on localhost. Without help, the API sees
127.0.0.1 for every user, so per-client rate limits would be one shared bucket.
The proxy puts the real address in X-Forwarded-For, Streamlit forwards it, and
uvicorn (``--proxy-headers`` with ``--forwarded-allow-ips``) trusts it only from
the loopback address the Streamlit server connects from.
"""
import ipaddress
from typing import Optional


def forwarded_client_ip(header_value: Optional[str]) -> Optional[str]:
    """The client address from an ``X-Forwarded-For`` value, or None if unusable.

    Each proxy appends the address it received the request from, so the last
    entry is the one added by the nearest (trusted) proxy; earlier entries come
    from the client and can be forged. Only a syntactically valid IP address is
    returned, so arbitrary text can never be forwarded into a header.
    """
    if not header_value:
        return None
    entries = [part.strip() for part in header_value.split(",") if part.strip()]
    if not entries:
        return None
    try:
        return str(ipaddress.ip_address(entries[-1]))
    except ValueError:
        return None
