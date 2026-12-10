"""
streamlit_app.py — Startup Blueprint Generator Agent
Streamlit frontend over the same RAG + IBM Granite pipeline.

Run locally:
    streamlit run streamlit_app.py

Deploy to Streamlit Cloud:
    Push to GitHub and connect at https://share.streamlit.io
    Set secrets in the Streamlit Cloud dashboard (see .streamlit/secrets.toml.example)
"""

import os
import time
import streamlit as st

# ── Page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="Startup Blueprint Generator",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load credentials from Streamlit secrets or .env ─────────────────────────
def _load_env():
    """
    Priority order:
      1. st.secrets (Streamlit Cloud deployment)
      2. .env file (local development)
      3. OS environment variables
    """
    try:
        # Streamlit Cloud: secrets are injected via st.secrets
        for key in ["WATSONX_APIKEY", "WATSONX_URL", "WATSONX_PROJECT_ID"]:
            if key in st.secrets and not os.environ.get(key):
                os.environ[key] = st.secrets[key]
        # Optional overrides
        for key in ["GRANITE_MODEL_ID", "RAG_TOP_K", "LLM_MAX_NEW_TOKENS"]:
            if key in st.secrets and not os.environ.get(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass  # st.secrets not available; fall through to .env

    # Load .env for local dev (safe no-op if file missing)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

_load_env()

# ── Custom CSS — IBM Carbon-inspired ────────────────────────────────────────
st.markdown("""
<style>
/* Import IBM Plex Sans */
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif;
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, #001d6c 0%, #0043ce 100%);
    color: white;
    padding: 2.5rem 2rem;
    border-radius: 4px;
    margin-bottom: 1.5rem;
    text-align: center;
}
.hero-banner h1 { font-size: 2rem; font-weight: 700; margin: 0 0 0.5rem; }
.hero-banner p  { font-size: 1rem; opacity: 0.85; margin: 0; }

/* Section cards */
.section-card {
    background: #f4f4f4;
    border: 1px solid #e0e0e0;
    border-left: 4px solid #0f62fe;
    border-radius: 4px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}
.section-card h3 {
    color: #0043ce;
    font-size: 1.05rem;
    font-weight: 600;
    margin: 0 0 0.75rem;
}

/* Meta tags */
.meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 1rem;
}
.meta-tag {
    background: #edf5ff;
    color: #0043ce;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
    display: inline-block;
}
.sources-bar {
    background: #f4f4f4;
    border: 1px solid #e0e0e0;
    border-radius: 4px;
    padding: 10px 14px;
    font-size: 12px;
    color: #6f6f6f;
    margin-top: 1rem;
}

/* Assumption callout */
.assumption {
    background: #fff8e1;
    border-left: 4px solid #f1c21b;
    padding: 8px 12px;
    border-radius: 0 4px 4px 0;
    font-size: 13px;
    margin: 6px 0;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background-color: #262626;
    color: #f4f4f4;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] p {
    color: #f4f4f4 !important;
}

/* Button */
div.stButton > button {
    background-color: #0f62fe;
    color: white;
    border: none;
    border-radius: 4px;
    padding: 0.6rem 1.5rem;
    font-size: 15px;
    font-weight: 600;
    width: 100%;
    transition: background 0.15s;
}
div.stButton > button:hover {
    background-color: #0043ce;
    color: white;
}
div.stButton > button:disabled {
    background-color: #c6c6c6;
    color: #8d8d8d;
}
</style>
""", unsafe_allow_html=True)


# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <h1>🚀 Startup Blueprint Generator Agent</h1>
    <p>Describe your startup idea and get a complete, grounded blueprint powered by <strong>IBM Granite</strong> and RAG.</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar — inputs ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📝 Startup Details")
    st.markdown("---")

    idea = st.text_area(
        "Startup Idea *",
        placeholder=(
            "e.g. An AI-powered platform that helps farmers in rural India "
            "monitor crop health using satellite imagery and WhatsApp-based alerts…"
        ),
        height=140,
        help="Describe your startup idea in plain language.",
    )

    target_market = st.text_input(
        "Target Market",
        placeholder="e.g. Small-scale farmers in Tier 2 India",
        help="Who are your primary customers?",
    )

    col1, col2 = st.columns(2)
    with col1:
        stage = st.selectbox(
            "Funding Stage",
            ["pre-seed", "seed", "series-a"],
            index=0,
        )
    with col2:
        region = st.text_input("Region", value="India")

    budget = st.text_input(
        "Available Budget",
        placeholder="e.g. ₹25 lakhs or $30,000",
    )

    st.markdown("---")
    generate_btn = st.button("⚡ Generate Blueprint", use_container_width=True)

    st.markdown("---")
    st.markdown("""
<small style="color:#a8a8a8">
Powered by <strong style="color:#78a9ff">IBM Granite</strong> via watsonx.ai<br>
RAG over local startup knowledge base<br><br>
<em>Assumptions are labelled ⚠</em>
</small>
""", unsafe_allow_html=True)


# ── Credential check helper ──────────────────────────────────────────────────
def _credentials_ok() -> tuple[bool, str]:
    missing = []
    for k in ["WATSONX_APIKEY", "WATSONX_URL", "WATSONX_PROJECT_ID"]:
        v = os.environ.get(k, "")
        if not v or "your-" in v:
            missing.append(k)
    if missing:
        return False, "Missing credentials: " + ", ".join(missing)
    return True, ""


# ── Vector store check helper ────────────────────────────────────────────────
def _index_ready() -> bool:
    vs_path = os.environ.get("VECTOR_STORE_DIR", "vector_store")
    return os.path.exists(os.path.join(vs_path, "vector_store.pkl"))


# ── Render one blueprint section ─────────────────────────────────────────────
def render_section(icon: str, title: str, content: str):
    # Split lines and highlight ⚠ Assumption lines
    lines = content.split("\n")
    rendered_lines = []
    for line in lines:
        if line.strip().startswith("⚠"):
            rendered_lines.append(
                f'<div class="assumption">{line.strip()}</div>'
            )
        else:
            rendered_lines.append(line)
    body = "\n".join(rendered_lines)

    st.markdown(
        f'<div class="section-card"><h3>{icon} {title}</h3></div>',
        unsafe_allow_html=True,
    )
    st.markdown(body, unsafe_allow_html=True)


# ── Main area ─────────────────────────────────────────────────────────────────
# Show credential warning in sidebar if not set
creds_ok, creds_msg = _credentials_ok()
if not creds_ok:
    st.warning(
        f"⚠️ **IBM watsonx.ai credentials not configured.** {creds_msg}\n\n"
        "**Local dev:** Add them to `.env`\n\n"
        "**Streamlit Cloud:** Add them in *App settings → Secrets*",
        icon="🔑",
    )

if not _index_ready():
    st.error(
        "📂 **Vector store index not found.** "
        "Run `python index_docs.py` before starting this app.",
        icon="❌",
    )

# Generate on button click
if generate_btn:
    if not idea.strip():
        st.error("Please describe your startup idea in the sidebar.", icon="✏️")
    elif not creds_ok:
        st.error(f"Cannot generate: {creds_msg}", icon="🔑")
    elif not _index_ready():
        st.error("Cannot generate: vector store index not found. Run `python index_docs.py`.", icon="❌")
    else:
        # Build the pipeline lazily (cached after first run per session)
        with st.spinner("🔍 Retrieving context from knowledge base…"):
            try:
                from rag_pipeline import generate_blueprint, StartupRequest
                request = StartupRequest(
                    idea=idea.strip(),
                    target_market=target_market.strip(),
                    stage=stage,
                    region=region.strip() or "India",
                    budget_inr=budget.strip(),
                )
            except Exception as e:
                st.error(f"Failed to load RAG pipeline: {e}", icon="❌")
                st.stop()

        with st.spinner("⚙️ IBM Granite is generating your blueprint (20–60 seconds)…"):
            t0 = time.monotonic()
            try:
                result = generate_blueprint(
                    request=request,
                    vector_store_dir=os.environ.get("VECTOR_STORE_DIR", "vector_store"),
                    top_k=int(os.environ.get("RAG_TOP_K", "5")),
                )
                elapsed = time.monotonic() - t0
            except Exception as e:
                st.error(f"Blueprint generation failed: {e}", icon="❌")
                st.stop()

        # ── Success banner ───────────────────────────────────────────────────
        st.success(f"✅ Blueprint generated in {elapsed:.1f}s", icon="🎉")

        # Meta row
        st.markdown(
            f'<div class="meta-row">'
            f'<span class="meta-tag">Model: {result.model_used}</span>'
            f'<span class="meta-tag">Time: {elapsed:.1f}s</span>'
            f'<span class="meta-tag">Stage: {stage}</span>'
            f'<span class="meta-tag">Region: {region or "India"}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Five section tabs ────────────────────────────────────────────────
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 Business Model Canvas",
            "💰 Budget",
            "📣 GTM Strategy",
            "🏛️ Gov. Schemes",
            "🤝 Investors",
        ])

        with tab1:
            st.markdown(result.business_model_canvas.content, unsafe_allow_html=True)

        with tab2:
            st.markdown(result.estimated_budget.content, unsafe_allow_html=True)

        with tab3:
            st.markdown(result.gtm_strategy.content, unsafe_allow_html=True)

        with tab4:
            st.markdown(result.government_schemes.content, unsafe_allow_html=True)

        with tab5:
            st.markdown(result.investors_incubators.content, unsafe_allow_html=True)

        # ── Sources ──────────────────────────────────────────────────────────
        if result.retrieved_sources:
            st.markdown(
                '<div class="sources-bar">📚 <strong>Retrieved from:</strong> '
                + " · ".join(result.retrieved_sources)
                + "</div>",
                unsafe_allow_html=True,
            )

        # ── Download as Markdown ─────────────────────────────────────────────
        full_md = f"""# Startup Blueprint: {result.idea}

**Model:** {result.model_used}  
**Stage:** {stage} | **Region:** {region or 'India'}  
**Sources:** {', '.join(result.retrieved_sources)}

---

{result.business_model_canvas.content}

---

{result.estimated_budget.content}

---

{result.gtm_strategy.content}

---

{result.government_schemes.content}

---

{result.investors_incubators.content}
"""
        st.download_button(
            label="⬇️ Download Blueprint as Markdown",
            data=full_md.encode("utf-8"),
            file_name="startup_blueprint.md",
            mime="text/markdown",
        )

else:
    # Landing state — show feature overview
    st.markdown("### What you'll get")
    cols = st.columns(5)
    features = [
        ("📋", "Business Model Canvas", "All 9 BMC components tailored to your idea"),
        ("💰", "Estimated Budget", "Stage-appropriate cost breakdown & burn rate"),
        ("📣", "GTM Strategy", "Channels, pricing, launch phases, key metrics"),
        ("🏛️", "Gov. Schemes", "Indian government grants & legal requirements"),
        ("🤝", "Investors", "Matched VCs, angels & incubators with rationale"),
    ]
    for col, (icon, title, desc) in zip(cols, features):
        with col:
            st.markdown(f"**{icon} {title}**")
            st.caption(desc)

    st.markdown("---")
    st.info(
        "👈 Fill in your startup details in the **sidebar** and click **Generate Blueprint**",
        icon="💡",
    )
