"""Backend entry point: creates the FastAPI app, triggers the one-time
expensive load at startup, and mounts every route.

This file itself carries almost no business logic — it's the assembler:
  1. `lifespan` calls deps.load_app_state() exactly once, when the process starts
     (NOT per-request — see api/deps.py for why that split matters).
  2. CORS is configured here because it's a global, cross-cutting concern
     (which frontend origins may call this API), not specific to any one route.
  3. Routers are registered here (app.include_router(...)) — this is the literal
     "mount /ask to routes/ask.py" step: it populates FastAPI's internal
     (method, path) -> handler lookup table.

Run: uvicorn api.main:app --reload   (from the project root, in .venv)
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.deps import AppState, get_app_state, load_app_state
from api.routes.ask import router as ask_router
from api.schemas import CompaniesResponse, HealthResponse
from observability.logger import get_layer_logger

logger = get_layer_logger("api_main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up: loading models + indexes (this takes tens of seconds)...")
    load_app_state()
    logger.info("Startup complete — ready to serve requests")
    yield
    logger.info("Shutting down")


app = FastAPI(title="Financial RAG API", lifespan=lifespan)

# MVP setting: wide open so any frontend can call this during development.
# Before a real deployment, restrict allow_origins to the actual frontend
# domain(s) — "*" is a real security decision, not an oversight.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.get("/companies", response_model=CompaniesResponse)
def companies(state: AppState = Depends(get_app_state)) -> CompaniesResponse:
    """Lets a frontend build ticker/year pickers without hardcoding what's servable."""
    return CompaniesResponse(tickers=state.tickers, fiscal_years=state.fiscal_years)


app.include_router(ask_router)
