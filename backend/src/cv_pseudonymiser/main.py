"""FastAPI entry point for the CV Pseudonymiser prototype."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .api import auth, campaigns, exporter, pseudonymise, settings


def create_app() -> FastAPI:
    app = FastAPI(
        title="CV Pseudonymiser",
        version=__version__,
        description=(
            "Prototype for the bachelor thesis on AI-supported pseudonymisation "
            "of personal applicant data."
        ),
    )

    # CORS is locked down — only the local Vite dev server and the same-origin
    # production build talk to this API. No outbound HTTP from the backend
    # except the configured LLM endpoint.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(auth.router)
    app.include_router(campaigns.router)
    app.include_router(pseudonymise.router)
    app.include_router(exporter.router)
    app.include_router(settings.router)

    @app.get("/api/health", tags=["meta"])
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    return app


app = create_app()
