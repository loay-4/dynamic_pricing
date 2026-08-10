"""Pricing recommendation API.

The service loads a policy table produced by training and answers state queries
with a price. It imports numpy and FastAPI, and deliberately nothing from the
training stack -- no PyTorch, no Stable-Baselines3, no environment simulator. That
is the whole point of exporting a table rather than a model checkpoint: see the
architecture section of the README.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from dynpricing.agents.base import PolicyTable


class PriceRequest(BaseModel):
    """A pricing query for one point in a selling season."""

    period: int = Field(ge=0, description="Zero-based period within the season")
    inventory: int = Field(gt=0, description="Units currently in stock")


class PriceResponse(BaseModel):
    """The recommended price and the state it was chosen for."""

    price: float
    period: int
    inventory: int
    policy: str


def create_app(policy_path: Path | str) -> FastAPI:
    """Build the application around an exported policy table.

    The table is read once at startup rather than per request: it is immutable, and
    a lookup should not touch the filesystem.
    """
    table = PolicyTable.load(policy_path)
    app = FastAPI(title="Dynamic pricing policy", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "policy": table.name,
            "horizon": table.horizon,
            "inventory_levels": len(table.inventory_levels),
        }

    @app.post("/price", response_model=PriceResponse)
    def price(request: PriceRequest) -> PriceResponse:
        try:
            recommended = table.price(request.period, request.inventory)
        except ValueError as exc:
            # The table knows the valid state space; a query outside it is a client
            # error rather than a server fault.
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return PriceResponse(
            price=recommended,
            period=request.period,
            inventory=request.inventory,
            policy=table.name,
        )

    return app
