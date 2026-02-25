"""
FastAPI Application Factory
===========================
Creates and configures the FastAPI app with CORS and routing.

Run with:
    uvicorn memory_system.api.main:app --reload
    or
    python -m uvicorn memory_system.api.main:app --reload
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from memory_system.api.routes import router


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Long-Form Memory System",
        description=(
            "Production-grade memory system for AI agents. "
            "Extracts, stores, retrieves, and injects user memories "
            "across 1,000+ conversation turns with minimal latency."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS — allow all origins for hackathon demo
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routes
    app.include_router(router, prefix="/api/v1", tags=["Memory System"])

    @app.get("/")
    async def root():
        return {
            "name": "Long-Form Memory System",
            "version": "1.0.0",
            "docs": "/docs",
            "description": "Memory-augmented AI assistant with persistent recall",
        }

    return app


# Application instance (used by uvicorn)
app = create_app()
