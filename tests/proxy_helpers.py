"""Talk to the Python control plane the way drove-proxy does, without a Go binary."""

from __future__ import annotations

from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from drove.config import Config
from drove.proxy import create_app
from drove.proxy_control import PROTOCOL_VERSION, PROXY_TOKEN_HEADER

TOKEN = "test-token"
HEADERS = {PROXY_TOKEN_HEADER: TOKEN}


def control_app(config: Config) -> FastAPI:
    return create_app(config, control_token=TOKEN)


def claim_payload(body: dict[str, Any], claim_id: str = "c1") -> dict[str, Any]:
    """The claim drove-proxy sends for a request with this JSON *body*."""
    return {
        "version": PROTOCOL_VERSION,
        "claim_id": claim_id,
        "model": body.get("model"),
        "model_present": "model" in body,
    }


def claim(client: TestClient, body: dict[str, Any], claim_id: str = "c1") -> httpx.Response:
    payload = claim_payload(body, claim_id)
    return client.post("/internal/v1/claim", headers=HEADERS, json=payload)


def release(client: TestClient, claim_id: str = "c1", **result: Any) -> httpx.Response:
    payload = {"version": PROTOCOL_VERSION, "claim_id": claim_id, **result}
    response = client.post("/internal/v1/release", headers=HEADERS, json=payload)
    assert response.json()["released"] is True
    return response


def forward(client: TestClient, path: str, body: dict[str, Any]) -> httpx.Response:
    """Claim a model, send *body* to its worker and release it. Returns a failed claim as is."""
    claimed = claim(client, body)
    if claimed.status_code != 200:
        return claimed
    try:
        return httpx.post(
            f"{claimed.json()['upstream_url']}/{path}", json=body, timeout=10, trust_env=False
        )
    finally:
        release(client)
