# 🚀 Startup Blueprint Generator Agent

> **Problem Statement #20** — Hackathon MVP  
> RAG-powered startup blueprint generator using **IBM Granite** on **IBM watsonx.ai**

---

## What It Does

Given a plain-language startup idea (plus optional target market, stage, region, budget), the agent generates a fully structured **Startup Blueprint** comprising:

| # | Section | Description |
|---|---------|-------------|
| 1 | **Business Model Canvas** | All 9 BMC components tailored to your idea |
| 2 | **Estimated Budget** | Stage-appropriate cost breakdown with burn rate |
| 3 | **Go-To-Market Strategy** | Channels, pricing, launch phases, key metrics |
| 4 | **Government Schemes & Legal Notes** | Relevant Indian government schemes & compliance |
| 5 | **Investor & Incubator Connections** | Matched VCs, angels, incubators with rationale |

Answers are **grounded in retrieved reference documents** (RAG), not just hallucinated. All assumptions are explicitly labelled with `⚠ Assumption:`.

---

## Architecture

```
User (Browser) ──► FastAPI (/generate) ──► RAG Pipeline
                                               │
                        ┌──────────────────────┤
                        │                      │
                  FAISS Index             IBM Granite
                (local vector store)   (ibm-watsonx-ai)
                        │
              data/startup_docs/*.md
              (Markdown reference docs)
```

- **Embedding**: `all-MiniLM-L6-v2` sentence-transformer (local, CPU, ~90 MB)
- **Vector store**: FAISS flat index (local file, no paid DB needed)
- **LLM**: IBM Granite via `ibm-watsonx-ai` Python SDK
- **Backend**: FastAPI + Uvicorn
- **Frontend**: Pure HTML/JS (no framework, no Streamlit)

---

## Prerequisites

- Python 3.10 or 3.11
- An [IBM Cloud account](https://cloud.ibm.com/registration) (free Lite tier works)
- A [watsonx.ai project](https://dataplatform.cloud.ibm.com/) with an IBM Granite model enabled
- An IBM Cloud API key with `watsonx.ai` access

---

## Quick Start

### 1. Clone / Download

```bash
# If using git:
git clone <repo-url>
cd startup-blueprint-generator

# Or unzip the downloaded project folder.
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure credentials

```bash
cp .env.example .env
# Now edit .env and fill in:
#   WATSONX_APIKEY      — your IBM Cloud API key
#   WATSONX_URL         — your watsonx.ai region URL
#   WATSONX_PROJECT_ID  — your watsonx.ai project ID
```

Minimum `.env` content:

```env
WATSONX_APIKEY=your-ibm-cloud-api-key
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_PROJECT_ID=your-project-id
```

> **Tip**: For the Lite tier, use `GRANITE_MODEL_ID=ibm/granite-3-8b-instruct` (lighter and faster).

### 5. Build the vector index

```bash
python index_docs.py
```

This reads all `.md` files in `data/startup_docs/`, splits them into chunks, embeds them with `all-MiniLM-L6-v2`, and saves a FAISS index to `vector_store/`. Run once; re-run if you add/update docs.

Expected output:
```
📂 Reading documents from: data/startup_docs
   Found 6 document(s).
   Created 142 text chunk(s).
🔄 Loading embedding model (all-MiniLM-L6-v2) …
🔄 Embedding 142 chunk(s) …
✅ FAISS index built — 142 vectors, dim=384.
💾 Saved index  → vector_store/index.faiss
💾 Saved metadata → vector_store/metadata.pkl
🎉 Indexing complete.
```

### 6. Start the server

```bash
uvicorn main:app --reload --port 8000
```

### 7. Open the UI

Navigate to [http://localhost:8000](http://localhost:8000) in your browser.

---

## REST API

### `POST /generate`

Generate a blueprint from JSON.

**Request body:**
```json
{
  "idea": "An AI platform that helps farmers monitor crop health via satellite imagery and WhatsApp alerts",
  "target_market": "Small-scale farmers in Tier 2/3 India",
  "stage": "pre-seed",
  "region": "India",
  "budget_inr": "₹25 lakhs"
}
```

**Response** (`200 OK`):
```json
{
  "idea": "...",
  "business_model_canvas": { "title": "...", "content": "..." },
  "estimated_budget":       { "title": "...", "content": "..." },
  "gtm_strategy":           { "title": "...", "content": "..." },
  "government_schemes":     { "title": "...", "content": "..." },
  "investors_incubators":   { "title": "...", "content": "..." },
  "retrieved_sources": ["business_models.md", "government_schemes.md"],
  "model_used": "ibm/granite-3-8b-instruct",
  "generation_time_seconds": 18.4
}
```

### `GET /health`
Returns `{"status": "ok"}` — used by IBM Cloud probes.

### `GET /status`
Returns vector store readiness and vector count.

---

## Adding Your Own Reference Documents

1. Add any `.md` file to `data/startup_docs/`
2. Re-run `python index_docs.py`
3. Restart the server

The RAG pipeline will automatically use the new content in future queries.

---

## Deployment to IBM Cloud

### Option A — IBM Cloud Code Engine (Recommended)

Code Engine is serverless and scales to zero — ideal for the Lite/free tier.

**Step 1: Build and push Docker image**

```bash
# Using IBM Cloud Container Registry (free 500 MB on Lite)
ibmcloud login
ibmcloud cr login
ibmcloud cr namespace-add <your-namespace>

docker build -t us.icr.io/<your-namespace>/startup-blueprint:latest .
docker push us.icr.io/<your-namespace>/startup-blueprint:latest
```

**Step 2: Create a Code Engine project and secrets**

```bash
ibmcloud ce project create --name startup-blueprint-proj
ibmcloud ce project select --name startup-blueprint-proj

# Store secrets securely
ibmcloud ce secret create --name watsonx-secrets \
  --from-literal WATSONX_APIKEY=<your-key> \
  --from-literal WATSONX_PROJECT_ID=<your-project-id>
```

**Step 3: Deploy the application**

```bash
ibmcloud ce application create \
  --name startup-blueprint-generator \
  --image us.icr.io/<your-namespace>/startup-blueprint:latest \
  --port 8080 \
  --env WATSONX_URL=https://us-south.ml.cloud.ibm.com \
  --env GRANITE_MODEL_ID=ibm/granite-3-8b-instruct \
  --env-from-secret watsonx-secrets \
  --min-scale 0 \
  --max-scale 3 \
  --memory 2G \
  --cpu 1
```

**Step 4: Get the URL**

```bash
ibmcloud ce application get --name startup-blueprint-generator \
  | grep "URL:"
```

---

### Option B — IBM Cloud Foundry

> Note: CF Lite has 256 MB memory limit. Use `ibm/granite-3-8b-instruct` model.

```bash
ibmcloud login
ibmcloud target --cf

# Set secrets (do not put in manifest.yml)
ibmcloud cf set-env startup-blueprint-generator WATSONX_APIKEY <your-key>
ibmcloud cf set-env startup-blueprint-generator WATSONX_PROJECT_ID <your-project-id>

# Build index locally and include vector_store/ in push
python index_docs.py

# Push
ibmcloud cf push
```

---

## Project Structure

```
startup-blueprint-generator/
├── main.py                    # FastAPI app — routes and request handling
├── rag_pipeline.py            # RAG: retrieval + Granite LLM generation
├── index_docs.py              # Build FAISS index from Markdown docs
├── config.py                  # Environment variable configuration
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Container build (IBM Cloud Code Engine)
├── Procfile                   # IBM Cloud Foundry / Heroku-style process file
├── manifest.yml               # Cloud Foundry manifest
├── code_engine_config.yaml    # Code Engine deployment reference
├── .env.example               # Environment variable template
├── templates/
│   └── index.html             # Web UI (pure HTML/JS, no framework)
├── static/                    # Static assets (empty; add CSS/JS if needed)
├── data/
│   └── startup_docs/          # Reference Markdown documents (add more here)
│       ├── business_models.md
│       ├── budget_planning.md
│       ├── funding_stages.md
│       ├── government_schemes.md
│       ├── gtm_strategy.md
│       └── investors_incubators.md
└── vector_store/              # Generated by index_docs.py (not committed)
    ├── index.faiss
    ├── metadata.pkl
    └── model_name.txt
```

---

## IBM Cloud Lite Tier Compatibility

| Resource | Lite Limit | This App |
|----------|-----------|----------|
| watsonx.ai API calls | 20 free units/month | ~1–2 units per blueprint |
| IBM Container Registry | 500 MB free | Image ~800 MB compressed |
| Code Engine | 100K vCPU-s free | Scale-to-zero keeps costs zero |
| FAISS index | Local file | No external DB needed |
| Embedding model | Local CPU | No API calls for embeddings |

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `WATSONX_APIKEY is not set` | Copy `.env.example` to `.env` and fill in credentials |
| `FAISS index not found` | Run `python index_docs.py` |
| `503 Service Unavailable` on /generate | Vector store not built; run index_docs.py |
| `ModuleNotFoundError: faiss` | Run `pip install faiss-cpu` |
| `ModuleNotFoundError: sentence_transformers` | Run `pip install sentence-transformers` |
| Slow first request | Embedding model loads on first call; subsequent requests are fast |
| watsonx.ai auth error | Verify WATSONX_APIKEY, WATSONX_URL, and WATSONX_PROJECT_ID |

---

## License

MIT — built for the IBM Hackathon Problem Statement #20.
