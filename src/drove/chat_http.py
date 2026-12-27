"""HTTPX settings shared by chat streams and model discovery."""

from ssl import SSLContext
from typing import TypedDict

import httpx

from drove.tool_policy import is_local_endpoint


class _ChatHTTPOptions(TypedDict, total=False):
    trust_env: bool
    verify: SSLContext


def chat_http_options(base_url: str) -> _ChatHTTPOptions:
    """Keep requests with local file permissions off environment proxies."""
    if not is_local_endpoint(base_url):
        return {}
    options: _ChatHTTPOptions = {"trust_env": False}
    if httpx.URL(base_url).scheme == "https":
        # trust_env=False also ignores SSL_CERT_FILE and SSL_CERT_DIR. Keep
        # HTTPX's normal certificate verification for local HTTPS endpoints.
        options["verify"] = httpx.create_ssl_context()
    return options
