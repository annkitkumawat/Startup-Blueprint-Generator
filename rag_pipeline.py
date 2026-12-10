"""
rag_pipeline.py — Retrieval-Augmented Generation pipeline.

Responsibilities:
  1. Load the pre-built FAISS index + metadata.
  2. Retrieve the top-K most relevant chunks for a query.
  3. Build a structured prompt and call IBM Granite via watsonx.ai.
  4. Return a fully structured startup blueprint.
"""
from __future__ import annotations

import os
import pickle
import textwrap
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy imports
# ---------------------------------------------------------------------------
def _lazy_import_sentence_transformers():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    except ImportError:
        raise RuntimeError(
            "sentence-transformers not installed. "
            "Run: pip install sentence-transformers"
        )


def _lazy_import_watsonx():
    try:
        from ibm_watsonx_ai import APIClient, Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
        from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
        return APIClient, Credentials, ModelInference, GenParams
    except ImportError:
        raise RuntimeError(
            "ibm-watsonx-ai not installed. "
            "Run: pip install ibm-watsonx-ai"
        )


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass
class StartupRequest:
    idea: str
    target_market: str = ""
    stage: str = "pre-seed"
    region: str = "India"
    budget_inr: str = ""


@dataclass
class BlueprintSection:
    title: str
    content: str


@dataclass
class StartupBlueprint:
    idea: str
    business_model_canvas: BlueprintSection
    estimated_budget: BlueprintSection
    gtm_strategy: BlueprintSection
    government_schemes: BlueprintSection
    investors_incubators: BlueprintSection
    retrieved_sources: list[str]
    model_used: str


# ---------------------------------------------------------------------------
# Vector store loader (singleton per process) — pure numpy, no FAISS DLL
# ---------------------------------------------------------------------------
class VectorStore:
    def __init__(self, vector_store_dir: str):
        import numpy as np
        SentenceTransformer = _lazy_import_sentence_transformers()

        store_path = os.path.join(vector_store_dir, "vector_store.pkl")

        if not os.path.exists(store_path):
            raise FileNotFoundError(
                f"Vector store not found at '{store_path}'. "
                "Run `python index_docs.py` first."
            )

        logger.info("Loading vector store from %s", store_path)
        with open(store_path, "rb") as f:
            store = pickle.load(f)

        self.embeddings: "np.ndarray" = store["embeddings"]   # (N, D) float32, L2-normed
        self.metadata: list[dict] = store["metadata"]
        self.ntotal: int = len(self.metadata)

        logger.info("Loading embedding model …")
        self.embedder = SentenceTransformer(store.get("model_name", "all-MiniLM-L6-v2"))
        logger.info("Vector store ready — %d vectors", self.ntotal)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """Return the top_k most relevant chunks via cosine similarity (dot product)."""
        import numpy as np
        q_emb = self.embedder.encode([query], convert_to_numpy=True).astype(np.float32)
        norm = np.linalg.norm(q_emb)
        if norm > 0:
            q_emb = q_emb / norm
        scores = (self.embeddings @ q_emb.T).squeeze()   # (N,)
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            chunk = dict(self.metadata[int(idx)])
            chunk["score"] = float(scores[idx])
            results.append(chunk)
        return results


_vector_store_instance: Optional[VectorStore] = None


def get_vector_store(vector_store_dir: str = "vector_store") -> VectorStore:
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = VectorStore(vector_store_dir)
    return _vector_store_instance


# ---------------------------------------------------------------------------
# IBM Granite LLM client (singleton per process)
# ---------------------------------------------------------------------------
class GraniteClient:
    def __init__(
        self,
        api_key: str,
        url: str,
        project_id: str,
        model_id: str,
        max_new_tokens: int = 2000,
        temperature: float = 0.3,
        top_p: float = 0.9,
    ):
        _, Credentials, ModelInference, GenParams = _lazy_import_watsonx()

        credentials = Credentials(url=url, api_key=api_key)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        # Initialise with generation params for legacy models;
        # chat models will use chat() method instead.
        self.model = ModelInference(
            model_id=model_id,
            credentials=credentials,
            project_id=project_id,
            params={
                GenParams.MAX_NEW_TOKENS: max_new_tokens,
                GenParams.TEMPERATURE: temperature,
                GenParams.TOP_P: top_p,
            },
        )
        self.model_id = model_id
        logger.info("Granite client initialised — model: %s", model_id)

    def generate(self, prompt: str) -> str:
        """
        Try the modern chat() endpoint first (works for granite-4-* and granite-3-*-instruct).
        Fall back to generate_text() for older/base models.
        """
        # Attempt chat endpoint (suppresses deprecation warning)
        try:
            response = self.model.chat(
                messages=[{"role": "user", "content": prompt}],
                params={
                    "max_tokens": self.max_new_tokens,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                },
            )
            # SDK returns dict with OpenAI-compatible structure
            if isinstance(response, dict):
                choices = response.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content", "").strip()
            return str(response).strip()
        except Exception as chat_err:
            logger.debug("chat() failed (%s), falling back to generate_text()", chat_err)
            response = self.model.generate_text(prompt=prompt)
            return response.strip()


_granite_client_instance: Optional[GraniteClient] = None


def get_granite_client() -> GraniteClient:
    global _granite_client_instance
    if _granite_client_instance is None:
        from config import (
            WATSONX_APIKEY,
            WATSONX_URL,
            WATSONX_PROJECT_ID,
            GRANITE_MODEL_ID,
            LLM_MAX_NEW_TOKENS,
            LLM_TEMPERATURE,
            LLM_TOP_P,
        )
        _granite_client_instance = GraniteClient(
            api_key=WATSONX_APIKEY,
            url=WATSONX_URL,
            project_id=WATSONX_PROJECT_ID,
            model_id=GRANITE_MODEL_ID,
            max_new_tokens=LLM_MAX_NEW_TOKENS,
            temperature=LLM_TEMPERATURE,
            top_p=LLM_TOP_P,
        )
    return _granite_client_instance


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are a Startup Blueprint Generator. You are an expert in business strategy, \
startup funding, Indian government schemes, go-to-market planning, and legal compliance. \
Your goal is to produce a thorough, actionable, and well-structured startup blueprint \
based on the provided startup idea and retrieved reference context.

IMPORTANT RULES:
- Always ground your advice in the RETRIEVED CONTEXT provided below.
- Clearly label any information that is an ASSUMPTION or ESTIMATE (use "⚠ Assumption:" prefix).
- Be specific: provide real scheme names, real investor names, and real cost figures from the context.
- Structure your response EXACTLY using the five section headers shown in the instructions.
- Use markdown formatting for readability (headers, bullet points, tables).
"""


def build_prompt(request: StartupRequest, context_chunks: list[dict]) -> str:
    # Deduplicate and format context
    seen = set()
    context_lines = []
    sources = []
    for chunk in context_chunks:
        key = chunk["text"][:60]
        if key in seen:
            continue
        seen.add(key)
        source_name = os.path.basename(chunk["source"])
        context_lines.append(f"[Source: {source_name}]\n{chunk['text']}")
        if source_name not in sources:
            sources.append(source_name)

    context_text = "\n\n---\n\n".join(context_lines)

    stage_info = request.stage or "pre-seed"
    budget_info = f"Available budget: {request.budget_inr}" if request.budget_inr else ""
    market_info = f"Target market: {request.target_market}" if request.target_market else ""

    prompt = textwrap.dedent(f"""
    {SYSTEM_PROMPT}

    === STARTUP DETAILS ===
    Startup Idea: {request.idea}
    Stage: {stage_info}
    Region: {request.region}
    {market_info}
    {budget_info}

    === RETRIEVED CONTEXT ===
    {context_text}

    === YOUR TASK ===
    Generate a complete startup blueprint with EXACTLY these five sections.
    Use the retrieved context above. Label all estimates with "⚠ Assumption:".

    ## 1. Business Model Canvas
    Fill in all nine BMC components (Customer Segments, Value Propositions, Channels,
    Customer Relationships, Revenue Streams, Key Resources, Key Activities,
    Key Partnerships, Cost Structure) specific to this startup idea.

    ## 2. Estimated Budget
    Provide a realistic cost breakdown for the {stage_info} stage covering:
    technology, team, marketing, legal/compliance, and operations.
    Give monthly burn estimates and total runway requirements.

    ## 3. Go-To-Market (GTM) Strategy
    Outline the GTM approach including: target customer profile, primary channels,
    pricing strategy, launch phases (pre-launch, launch, growth), and key metrics to track.

    ## 4. Government Schemes & Legal Notes
    List the most relevant Indian government schemes, grants, and incentives.
    Cover company registration requirements, key compliances, and IP considerations.
    Clearly label any item that may not apply based on the specific startup type.

    ## 5. Investor & Incubator Connections
    Recommend the most suitable incubators, accelerators, angel networks, and VC funds.
    Explain WHY each is a fit for this specific startup.
    Include actionable next steps for approaching each.

    Begin the blueprint now:
    """).strip()

    return prompt, sources


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def generate_blueprint(
    request: StartupRequest,
    vector_store_dir: str = "vector_store",
    top_k: int = 5,
) -> StartupBlueprint:
    """
    Full RAG pipeline:
      1. Build a compound query from the startup request
      2. Retrieve relevant chunks from the vector store
      3. Call Granite to generate the blueprint
      4. Parse the response into structured sections
      5. Return a StartupBlueprint dataclass
    """
    # 1. Retrieve
    vs = get_vector_store(vector_store_dir)
    compound_query = (
        f"{request.idea} {request.target_market} {request.stage} "
        f"{request.region} startup business model funding government scheme investor"
    )
    chunks = vs.retrieve(compound_query, top_k=top_k)
    logger.info("Retrieved %d chunks for query", len(chunks))

    # 2. Build prompt
    prompt, sources = build_prompt(request, chunks)

    # 3. Generate
    client = get_granite_client()
    raw_output = client.generate(prompt)
    logger.info("Granite returned %d characters", len(raw_output))

    # 4. Parse sections
    sections = _parse_sections(raw_output)

    return StartupBlueprint(
        idea=request.idea,
        business_model_canvas=sections.get(
            "1",
            BlueprintSection("Business Model Canvas", raw_output),
        ),
        estimated_budget=sections.get(
            "2",
            BlueprintSection("Estimated Budget", "See full response above."),
        ),
        gtm_strategy=sections.get(
            "3",
            BlueprintSection("GTM Strategy", "See full response above."),
        ),
        government_schemes=sections.get(
            "4",
            BlueprintSection("Government Schemes & Legal Notes", "See full response above."),
        ),
        investors_incubators=sections.get(
            "5",
            BlueprintSection("Investor & Incubator Connections", "See full response above."),
        ),
        retrieved_sources=sources,
        model_used=client.model_id,
    )


def _parse_sections(text: str) -> dict[str, BlueprintSection]:
    """
    Parse the five numbered sections from the Granite output.
    Returns a dict keyed by section number string ("1" … "5").
    Falls back gracefully if headers are not found.
    """
    import re

    section_map = {
        "1": "Business Model Canvas",
        "2": "Estimated Budget",
        "3": "Go-To-Market (GTM) Strategy",
        "4": "Government Schemes & Legal Notes",
        "5": "Investor & Incubator Connections",
    }

    # Match headers like "## 1. Business Model Canvas" or "# 1. ..."
    pattern = re.compile(
        r"#+\s*(\d)\.\s+(.*?)(?=\n#+\s*\d\.|$)", re.DOTALL | re.IGNORECASE
    )
    matches = list(pattern.finditer(text))

    if not matches:
        # Return the whole text under section "1" as a fallback
        return {"1": BlueprintSection("Full Blueprint", text)}

    result = {}
    for i, match in enumerate(matches):
        num = match.group(1)
        # Content = everything from after the header to before next header
        content_start = match.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[match.start():content_end].strip()
        title = section_map.get(num, match.group(2).strip())
        result[num] = BlueprintSection(title=title, content=content)

    return result
