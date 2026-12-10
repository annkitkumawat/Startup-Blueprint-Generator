"""
main.py — FastAPI backend for the Startup Blueprint Generator Agent.

Endpoints:
  GET  /           → Serve the web UI (templates/index.html)
  POST /generate   → Accept a StartupRequest JSON, return a StartupBlueprint
  GET  /health     → Health-check endpoint (used by IBM Cloud probes)
  GET  /status     → Index status (is the vector store ready?)

Run locally:
    uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Configure logging early
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("startup_blueprint")

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Startup Blueprint Generator Agent",
    description=(
        "RAG-powered startup blueprint generator using IBM Granite on watsonx.ai. "
        "Generates a full Business Model Canvas, Budget, GTM Strategy, "
        "Government Schemes, and Investor recommendations."
    ),
    version="1.0.0",
)

# Serve static files (CSS, JS assets if any)
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------------------------------------------------------------------------
# Pydantic request / response models
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    idea: str = Field(..., min_length=10, description="Plain-language startup idea")
    target_market: str = Field(default="", description="Target customer segment")
    stage: str = Field(
        default="pre-seed",
        description="Funding stage: pre-seed, seed, series-a",
    )
    region: str = Field(default="India", description="Country or region")
    budget_inr: str = Field(
        default="",
        description="Available budget (e.g. ₹10 lakhs or $20,000)",
    )


class SectionResponse(BaseModel):
    title: str
    content: str


class BlueprintResponse(BaseModel):
    idea: str
    business_model_canvas: SectionResponse
    estimated_budget: SectionResponse
    gtm_strategy: SectionResponse
    government_schemes: SectionResponse
    investors_incubators: SectionResponse
    retrieved_sources: list[str]
    model_used: str
    generation_time_seconds: float


# ---------------------------------------------------------------------------
# Startup event — pre-load vector store (fail fast)
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def preload_vector_store():
    """
    Load the FAISS index on app startup so the first request is not slow.
    If the index is missing, the app still starts but /generate will return
    a clear 503 instead of crashing.
    """
    from config import VECTOR_STORE_DIR, RAG_TOP_K

    try:
        from rag_pipeline import get_vector_store
        get_vector_store(VECTOR_STORE_DIR)
        logger.info("Vector store pre-loaded successfully.")
    except FileNotFoundError as e:
        logger.warning(
            "Vector store not found at startup (%s). "
            "Run `python index_docs.py` and restart the server.",
            e,
        )
    except Exception as e:
        logger.error("Failed to pre-load vector store: %s", e)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_ui():
    """Serve the main web interface."""
    index_html = Path("templates/index.html")
    if not index_html.exists():
        return HTMLResponse("<h1>UI not found. Place templates/index.html.</h1>", status_code=500)
    return HTMLResponse(index_html.read_text(encoding="utf-8"))


@app.get("/health")
async def health_check():
    """Health check endpoint for IBM Cloud Code Engine / CF probes."""
    return {"status": "ok", "service": "startup-blueprint-generator"}


@app.get("/status")
async def index_status():
    """Return whether the vector store index is ready."""
    from config import VECTOR_STORE_DIR

    index_path = os.path.join(VECTOR_STORE_DIR, "index.faiss")
    meta_path = os.path.join(VECTOR_STORE_DIR, "metadata.pkl")

    index_ready = os.path.exists(index_path) and os.path.exists(meta_path)
    details = {}
    if index_ready:
        try:
            from rag_pipeline import get_vector_store
            vs = get_vector_store(VECTOR_STORE_DIR)
            details["vector_count"] = vs.index.ntotal
        except Exception:
            pass

    return {
        "index_ready": index_ready,
        "index_path": index_path,
        **details,
    }


@app.post("/generate", response_model=BlueprintResponse)
async def generate_blueprint(request: GenerateRequest):
    """
    Core endpoint: accepts a startup idea and returns a full blueprint.
    
    - Retrieves relevant context from the local FAISS vector store.
    - Calls IBM Granite via watsonx.ai to generate the structured blueprint.
    - Returns all five blueprint sections as structured JSON.
    """
    from config import VECTOR_STORE_DIR, RAG_TOP_K
    from rag_pipeline import generate_blueprint as _generate, StartupRequest

    logger.info(
        "Blueprint request — idea: %s | stage: %s | region: %s",
        request.idea[:60],
        request.stage,
        request.region,
    )

    start_time = time.monotonic()

    try:
        result = _generate(
            request=StartupRequest(
                idea=request.idea,
                target_market=request.target_market,
                stage=request.stage,
                region=request.region,
                budget_inr=request.budget_inr,
            ),
            vector_store_dir=VECTOR_STORE_DIR,
            top_k=RAG_TOP_K,
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=(
                "Vector store index not found. "
                "Please run `python index_docs.py` to build the index first. "
                f"Details: {e}"
            ),
        )
    except EnvironmentError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Configuration error: {e}",
        )
    except Exception as e:
        logger.exception("Unexpected error during blueprint generation")
        raise HTTPException(
            status_code=500,
            detail=f"Blueprint generation failed: {str(e)}",
        )

    elapsed = time.monotonic() - start_time
    logger.info("Blueprint generated in %.2f seconds", elapsed)

    return BlueprintResponse(
        idea=result.idea,
        business_model_canvas=SectionResponse(
            title=result.business_model_canvas.title,
            content=result.business_model_canvas.content,
        ),
        estimated_budget=SectionResponse(
            title=result.estimated_budget.title,
            content=result.estimated_budget.content,
        ),
        gtm_strategy=SectionResponse(
            title=result.gtm_strategy.title,
            content=result.gtm_strategy.content,
        ),
        government_schemes=SectionResponse(
            title=result.government_schemes.title,
            content=result.government_schemes.content,
        ),
        investors_incubators=SectionResponse(
            title=result.investors_incubators.title,
            content=result.investors_incubators.content,
        ),
        retrieved_sources=result.retrieved_sources,
        model_used=result.model_used,
        generation_time_seconds=round(elapsed, 2),
    )


# ---------------------------------------------------------------------------
# Entry point for direct execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    from config import APP_HOST, APP_PORT, DEBUG

    uvicorn.run(
        "main:app",
        host=APP_HOST,
        port=APP_PORT,
        reload=DEBUG,
        log_level="info",
    )
