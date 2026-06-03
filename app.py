import streamlit as st
import uuid
from datetime import datetime, timezone
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import re
import json
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd
from pypdf import PdfReader
import docx

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
torch.set_float32_matmul_precision("high")



st.set_page_config(page_title="Industry Agent Builder", page_icon="🤖", layout="wide")

# ----------------------------
# Session State Setup
# ----------------------------
APP_DIR = Path(__file__).parent
STORAGE_DIR = APP_DIR / "storage"
CHROMA_DIR = APP_DIR / "chroma_db"

AGENTS_DB_PATH = STORAGE_DIR / "agents_db.json"
AGENTS_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

def load_agents_db():
    if AGENTS_DB_PATH.exists():
        return json.loads(AGENTS_DB_PATH.read_text(encoding="utf-8"))
    return []

def save_agents_db(agents):
    AGENTS_DB_PATH.write_text(json.dumps(agents, indent=2), encoding="utf-8")

def init_state():
    if "agents" not in st.session_state:
        # agents: list of dicts
        st.session_state.agents = load_agents_db()

    if "draft" not in st.session_state:
        st.session_state.draft = {
            "id": None,
            "name": "",
            "industry": "",
            "tone": "Professional",
            "files": [],  # list of dicts: {name, size, uploaded_at}
            "ingestion_status": "Not started",  # Not started / In progress / Complete
            "guardrails": [],
            "escalation_message": "",
            "published": False,
            "published_at": None,
        }

    if "route" not in st.session_state:
        st.session_state.route = "admin_home"  # admin_home, create_wizard, publish_view, customer_view

    if "selected_agent_id" not in st.session_state:
        st.session_state.selected_agent_id = None

    if "uploaded_file_objects" not in st.session_state:
        st.session_state.uploaded_file_objects = []


init_state()

# ----------------------------
# Helpers
# ----------------------------
INDUSTRIES = ["Ecommerce", "Law Agency", "Tax Agency"]
TONES = ["Professional", "Friendly", "Formal"]

DEFAULT_GUARDRAILS = {
    "Ecommerce": [
        "Do not claim order status without an order system/API.",
        "Do not invent prices/availability if not in uploaded documents.",
        "If answer is not in docs, ask the customer to contact support.",
    ],
    "Law Agency": [
        "Always include: 'This is not legal advice.'",
        "Do not provide personalized legal advice; recommend consultation.",
        "Do not guarantee outcomes.",
    ],
    "Tax Agency": [
        "Always include: 'This is not tax advice.'",
        "Do not request sensitive info (SSN, full EIN) in chat.",
        "For personalized guidance, recommend scheduling a call.",
    ],
}




EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@st.cache_resource
def get_embedder():
    return SentenceTransformer(EMBED_MODEL_NAME)

@st.cache_resource
def get_chroma_client():
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False)
    )

def ensure_agent_dirs(agent_id: str) -> Tuple[Path, Path]:
    raw_dir = STORAGE_DIR / "agents" / agent_id / "raw"
    proc_dir = STORAGE_DIR / "agents" / agent_id / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)
    return raw_dir, proc_dir

def sanitize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    text = sanitize_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks

def extract_text_from_pdf(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages = [(p.extract_text() or "") for p in reader.pages]
    return "\n".join(pages)

def extract_text_from_docx(file_path: Path) -> str:
    d = docx.Document(str(file_path))
    return "\n".join([p.text for p in d.paragraphs if p.text])

def extract_text_from_txt(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="ignore")

def extract_text_from_csv(file_path: Path) -> str:
    df = pd.read_csv(file_path)
    return df.to_csv(index=False)

def extract_text(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    if ext == ".docx":
        return extract_text_from_docx(file_path)
    if ext == ".txt":
        return extract_text_from_txt(file_path)
    if ext == ".csv":
        return extract_text_from_csv(file_path)
    return ""

def get_collection(agent_id: str):
    client = get_chroma_client()
    return client.get_or_create_collection(name=f"agent_{agent_id}")

def load_ingested_manifest(agent_id: str) -> Dict[str, str]:
    _, proc_dir = ensure_agent_dirs(agent_id)
    manifest_path = proc_dir / "ingested_files.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {}

def save_ingested_manifest(agent_id: str, manifest: Dict[str, str]) -> None:
    _, proc_dir = ensure_agent_dirs(agent_id)
    manifest_path = proc_dir / "ingested_files.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

def file_fingerprint(uploaded_file) -> str:
    # Fast fingerprint using name + size. (Good enough for demo)
    # If you want stronger: hash file bytes (slower).
    return f"{uploaded_file.name}:{getattr(uploaded_file, 'size', 0)}"


def ingest_files_for_agent(agent_id: str, uploaded_files: list, progress_cb=None) -> Dict:
    """
    Saves files -> extracts -> chunks -> embeds -> upserts into Chroma.
    """
    raw_dir, proc_dir = ensure_agent_dirs(agent_id)
    embedder = get_embedder()
    col = get_collection(agent_id)
    manifest = load_ingested_manifest(agent_id)


    # For demo simplicity: re-ingest replaces old vectors for this agent
    #try:
       ## col.delete(where={})
    #except Exception:
        #pass

    all_ids, all_docs, all_metas = [], [], []
    total_files = len(uploaded_files)

    for i, uf in enumerate(uploaded_files, start=1):
        fp = file_fingerprint(uf)
        if uf.name in manifest and manifest[uf.name] == fp:
            if progress_cb:
                progress_cb(i / max(total_files, 1), f"Skipped {uf.name} (already ingested)")
            continue
        file_path = raw_dir / uf.name
        file_path.write_bytes(uf.getbuffer())

        if progress_cb:
            progress_cb(i / max(total_files, 1), f"Saved {uf.name}")

        text = sanitize_text(extract_text(file_path))
        chunks = chunk_text(text)
        manifest[uf.name] = fp


        for ci, chunk in enumerate(chunks):
            all_ids.append(f"{agent_id}_{uf.name}_{ci}")
            all_docs.append(chunk)
            all_metas.append({
                "agent_id": agent_id,
                "source_file": uf.name,
                "chunk_index": ci,
                "path": str(file_path),
            })

        if progress_cb:
            progress_cb(i / max(total_files, 1), f"Chunked {uf.name} ({len(chunks)} chunks)")

    # Embed + upsert batches
    batch = 64
    indexed = 0
    for start in range(0, len(all_docs), batch):
        end = start + batch
        docs_b = all_docs[start:end]
        ids_b = all_ids[start:end]
        meta_b = all_metas[start:end]

        embs = embedder.encode(docs_b, normalize_embeddings=True).tolist()
        col.upsert(ids=ids_b, documents=docs_b, metadatas=meta_b, embeddings=embs)

        indexed += len(docs_b)
        if progress_cb:
            progress_cb(min(1.0, indexed / max(len(all_docs), 1)), f"Indexed {indexed}/{len(all_docs)} chunks")

    stats = {
        "agent_id": agent_id,
        "files_saved": total_files,
        "chunks_indexed": len(all_docs),
        "embedding_model": EMBED_MODEL_NAME,
        "chroma_collection": f"agent_{agent_id}",
    }
    (proc_dir / "ingest_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    save_ingested_manifest(agent_id, manifest)
    return stats


def go(route: str):
    st.session_state.route = route

def reset_draft():
    st.session_state.draft = {
        "id": None,
        "name": "",
        "industry": "",
        "tone": "Professional",
        "files": [],
        "ingestion_status": "Not started",
        "guardrails": [],
        "escalation_message": "",
        "published": False,
        "published_at": None,
    }

def get_agent(agent_id: str):
    for a in st.session_state.agents:
        if a["id"] == agent_id:
            return a
    return None

def upsert_agent(agent: dict):
    # If exists, update; else insert
    for i, a in enumerate(st.session_state.agents):
        if a["id"] == agent["id"]:
            st.session_state.agents[i] = agent
            save_agents_db(st.session_state.agents)
            return
    st.session_state.agents.append(agent)
    save_agents_db(st.session_state.agents)


def status_badge(published: bool, ingestion_status: str):
    if published:
        return "🟢 Published"
    if ingestion_status == "Complete":
        return "🟡 Ready"
    if ingestion_status == "In progress":
        return "🟠 Ingesting"
    return "⚪ Draft"

# ----------------------------
# Sidebar Navigation
# ----------------------------
with st.sidebar:
    st.title("🤖 Agent Builder")
    st.caption("Demo: Create → Upload docs → Publish → Customer Chat")

    if st.button("🏠 My Agents", use_container_width=True):
        go("admin_home")

    if st.button("➕ Create Agent", use_container_width=True):
        reset_draft()
        go("create_wizard")

    st.divider()
    st.subheader("Quick Open")
    if st.session_state.agents:
        for a in st.session_state.agents[-5:][::-1]:
            if st.button(f"🔗 {a['name']}", use_container_width=True):
                st.session_state.selected_agent_id = a["id"]
                go("publish_view")
    else:
        st.caption("No agents yet.")

HF_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

@st.cache_resource
def get_hf_llm(model_id: str = HF_MODEL_ID):
    """
    Windows-stable loader:
    - Load on CPU first
    - Then move to GPU manually
    """

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    # 1️⃣ Load on CPU first
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map=None,
    )

    # 2️⃣ Move to GPU if available
    if torch.cuda.is_available():
        model = model.to("cuda")

    model.eval()
    return model, tokenizer


    # Move to GPU if available
    if torch.cuda.is_available():
        model = model.to("cuda")

    model.eval()
    return tokenizer, model



def hf_generate(prompt: str, max_new_tokens: int = 150) -> str:
    with st.spinner("Loading model / generating answer... (first run takes longer)"):
        
        # FIXED ORDER
        model, tokenizer = get_hf_llm(HF_MODEL_ID)

        inputs = tokenizer(prompt, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                top_p=0.9,
                repetition_penalty=1.05,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True
            )

        text = tokenizer.decode(out[0], skip_special_tokens=True)

        if "ANSWER:" in text:
            text = text.split("ANSWER:", 1)[-1].strip()

        return text.strip()



def retrieve_top_k(agent_id: str, query: str, k: int = 4):
    col = get_collection(agent_id)
    embedder = get_embedder()

    q_emb = embedder.encode([query], normalize_embeddings=True).tolist()[0]

    res = col.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, dists):
        hits.append({
            "text": doc,
            "source_file": meta.get("source_file", "unknown"),
            "chunk_index": meta.get("chunk_index", -1),
            "distance": dist,
        })
    return hits


def build_rag_prompt(agent: dict, question: str, hits: list) -> str:
    industry = agent.get("industry", "")
    tone = agent.get("tone", "Professional")
    guardrails = agent.get("guardrails", [])
    escalation = agent.get("escalation_message", "Please contact us.")

    disclaimer = ""
    if industry == "Law Agency":
        disclaimer = "This is not legal advice. "
    elif industry == "Tax Agency":
        disclaimer = "This is not tax advice. "

    rules = "\n".join([f"- {g}" for g in guardrails]) if guardrails else "- Use only provided sources."

    if hits:
        sources = []
        for i, h in enumerate(hits, start=1):
            sources.append(f"[{i}] {h['source_file']} (chunk {h['chunk_index']})\n{h['text']}")
        sources_block = "\n\n".join(sources)
    else:
        sources_block = "NO_RELEVANT_SOURCES"

    prompt = f"""
You are a customer-facing assistant for a {industry} business.
Tone: {tone}

RULES (must follow):
{rules}

CRITICAL:
- Answer using ONLY the SOURCES below.
- If the answer is not in SOURCES, say you don't have that information and provide this escalation message: {escalation}
- Add citations like [1], [2] that refer to the sources.
- If industry is Law Agency or Tax Agency, start with this disclaimer exactly once: "{disclaimer}"

SOURCES:
{sources_block}

QUESTION:
{question}

ANSWER:
""".strip()

    return prompt



# ----------------------------
# Pages
# ----------------------------
def page_admin_home():
    
    st.header("My Agents")
    st.write("Create an industry agent, upload business documents, and publish it for customers to chat.")

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("➕ Create New Agent", type="primary", use_container_width=True):
            reset_draft()
            go("create_wizard")
    with col2:
        st.caption("Tip: Start with Ecommerce for the simplest demo.")

    st.divider()

    if not st.session_state.agents:
        st.info("No agents created yet. Click **Create New Agent** to start.")
        return

    # Table-like display
    for a in st.session_state.agents[::-1]:
        c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
        with c1:
            st.write(f"**{a['name']}**")
            st.caption(f"Industry: {a['industry']} • Tone: {a['tone']}")
        with c2:
            st.write(status_badge(a["published"], a["ingestion_status"]))
        with c3:
            st.write(f"Docs: {len(a['files'])}")
        with c4:
            if st.button("Open", key=f"open_{a['id']}", use_container_width=True):
                st.session_state.selected_agent_id = a["id"]
                go("publish_view")

def page_create_wizard():
    st.header("Create Agent (Wizard)")
    d = st.session_state.draft
    # Create agent_id as soon as wizard starts so it stays stable
    if not d["id"]:
        d["id"] = str(uuid.uuid4())[:8]
    st.caption(f"Agent ID: `{d['id']}`")



    # Wizard steps via tabs (simple + clickable)
    tab1, tab2, tab3, tab4 = st.tabs(["1) Basics", "2) Upload", "3) Guardrails", "4) Publish"])

    # ------------------------
    # Step 1: Basics
    # ------------------------
    with tab1:
        st.subheader("Basics")

        d["name"] = st.text_input("Agent Name", value=d["name"], placeholder="e.g., Acme Store Assistant")
        d["industry"] = st.radio("Industry", INDUSTRIES, index=INDUSTRIES.index(d["industry"]) if d["industry"] in INDUSTRIES else 0, horizontal=True)
        d["tone"] = st.selectbox("Tone", TONES, index=TONES.index(d["tone"]) if d["tone"] in TONES else 0)

        # Preload defaults when industry chosen
        if st.button("Load default guardrails for this industry"):
            d["guardrails"] = DEFAULT_GUARDRAILS.get(d["industry"], []).copy()
            if d["industry"] == "Ecommerce":
                d["escalation_message"] = "For order-specific help, please contact support at support@yourstore.com."
            elif d["industry"] == "Law Agency":
                d["escalation_message"] = "For legal guidance on your situation, please schedule a consultation with our team."
            else:
                d["escalation_message"] = "For personalized tax guidance, please schedule a call with our tax specialist."

        st.caption("Next: upload documents that contain business info (policies, FAQs, services, pricing, etc.).")

    # ------------------------
    # Step 2: Upload (UI only)
    # ------------------------
    with tab2:
        st.subheader("Upload Business Documents")
        st.write("Upload files your agent will use as its knowledge base (RAG).")

        uploaded = st.file_uploader(
            "Upload PDFs / DOCX / TXT / CSV",
            type=["pdf", "docx", "txt", "csv"],
            accept_multiple_files=True,
        )

        # Store uploaded file objects in session_state (needed for ingestion)
        if uploaded:
            st.session_state.uploaded_file_objects = uploaded

            # Also store metadata in the draft (for display)
            d["files"] = [{
                "name": f.name,
                "size": getattr(f, "size", None),
                "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")
,
            } for f in uploaded]

            st.success(f"Selected {len(uploaded)} file(s). Ready to ingest.")

        # Show selected files
        if d["files"]:
            st.markdown("**Files selected:**")
            for i, f in enumerate(d["files"], start=1):
                size_txt = f"{f['size']} bytes" if f["size"] else "size unknown"
                st.write(f"{i}. {f['name']} ({size_txt})")

        st.divider()

        colA, colB = st.columns([1, 2])
        with colA:
            can_ingest = len(d["files"]) > 0 and d["ingestion_status"] != "Complete"
            if st.button("Ingest Documents", type="primary", disabled=not can_ingest, use_container_width=True):
                # Ensure draft has an ID (needed for per-agent vector namespace)
                #if not d["id"]:
                    #d["id"] = str(uuid.uuid4())[:8]

                d["ingestion_status"] = "In progress"

                prog = st.progress(0)
                status = st.empty()

                def progress_cb(pct, msg):
                    prog.progress(min(max(float(pct), 0.0), 1.0))
                    status.info(msg)

                stats = ingest_files_for_agent(
                    agent_id=d["id"],
                    uploaded_files=st.session_state.uploaded_file_objects,
                    progress_cb=progress_cb
                )

                d["ingestion_status"] = "Complete"
                status.success(f"✅ Ingestion complete. Indexed {stats['chunks_indexed']} chunks.")
                st.success("Next: Guardrails → Publish.")
                # Debug: confirm Chroma indexed chunks
                if st.button("Debug: show indexed count"):
                    col = get_collection(d["id"])
                    st.write(f"Chroma count: {col.count()}")


        with colB:
            if d["ingestion_status"] == "Complete":
                st.success("Ingestion complete. Proceed to Guardrails.")
            elif d["ingestion_status"] == "In progress":
                st.info("Ingestion running...")
            else:
                st.caption("Upload docs, then click **Ingest Documents**.")


    # ------------------------
    # Step 3: Guardrails
    # ------------------------
    with tab3:
        st.subheader("Guardrails & Escalation")
        st.write("These rules keep answers safe and grounded. Defaults depend on industry.")

        if not d["guardrails"]:
            st.warning("No guardrails loaded yet. Go to **Basics** and click 'Load default guardrails'.")

        # Editable guardrails
        guardrails_text = "\n".join(d["guardrails"]) if d["guardrails"] else ""
        edited = st.text_area("Guardrails (one per line)", value=guardrails_text, height=160)
        d["guardrails"] = [line.strip() for line in edited.splitlines() if line.strip()]

        d["escalation_message"] = st.text_area(
            "Escalation message (when agent can’t answer / needs a human)",
            value=d["escalation_message"],
            height=90,
            placeholder="e.g., Please contact us at (xxx) xxx-xxxx or email support@...",
        )

        st.caption("Next: publish to generate a share link and open the customer chat view.")

    # ------------------------
    # Step 4: Publish (UI only)
    # ------------------------
    with tab4:
        st.subheader("Publish Agent")

        ready = (
            d["name"].strip() != ""
            and d["industry"].strip() != ""
            and d["ingestion_status"] == "Complete"
        )

        if not ready:
            st.warning("To publish: set a name + choose industry + complete ingestion (simulated for now).")
        else:
            if st.button("Publish", type="primary"):
                if not d["id"]:
                    d["id"] = str(uuid.uuid4())[:8]
                d["published"] = True
                d["published_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")


                # Save to agents list
                upsert_agent(d.copy())
                st.session_state.selected_agent_id = d["id"]
                go("publish_view")

        st.info("In the next step, we’ll make ingestion real (chunk → embed → vector DB) and chat real (RAG).")

def page_publish_view():
    agent_id = st.session_state.selected_agent_id
    agent = get_agent(agent_id) if agent_id else None

    if not agent:
        st.header("Agent")
        st.warning("No agent selected. Go to **My Agents** and open one.")
        return

    st.header(f"✅ {agent['name']}")
    st.caption(f"Industry: {agent['industry']} • Tone: {agent['tone']} • Status: {status_badge(agent['published'], agent['ingestion_status'])}")
    st.caption(f"Agent ID: `{agent['id']}`")


    st.divider()

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Share Link (Demo)")
        share_link = f"/?view=customer&agent_id={agent['id']}"
        st.code(share_link, language="text")
        st.caption("For now this is an internal app route. Later we’ll generate a public URL.")

    with col2:
        st.subheader("Embed Snippet (Demo)")
        embed = f"""<iframe src="YOUR_PUBLIC_URL/?view=customer&agent_id={agent['id']}" style="width:100%;height:600px;border:0;border-radius:12px;"></iframe>"""
        st.code(embed, language="html")
        st.caption("Later we’ll replace YOUR_PUBLIC_URL with the hosted link.")

    st.divider()
    st.subheader("Knowledge & Guardrails")
    st.write(f"**Docs:** {len(agent['files'])}")
    if agent["files"]:
        for f in agent["files"]:
            st.write(f"- {f['name']}")

    st.write("**Guardrails:**")
    if agent["guardrails"]:
        for g in agent["guardrails"]:
            st.write(f"- {g}")
    else:
        st.caption("No guardrails set.")

    st.write("**Escalation message:**")
    st.info(agent["escalation_message"] or "Not set")

    st.divider()
    colA, colB = st.columns([1, 1])
    with colA:
        if st.button("Open Customer View", type="primary", use_container_width=True):
            go("customer_view")
    with colB:
        if st.button("Back to My Agents", use_container_width=True):
            go("admin_home")

def page_customer_view():
    agent_id = st.session_state.selected_agent_id

    # Allow opening customer view from query param in future
    # (kept simple for now)

    agent = get_agent(agent_id) if agent_id else None
    if not agent:
        st.header("Customer Chat")
        st.warning("No published agent selected. Ask admin to publish an agent first.")
        return

    st.header(f"💬 Chat with {agent['name']}")
    st.caption(f"Industry: {agent['industry']} • RAG + Hugging Face (Qwen2.5-7B-Instruct)")


    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

            

    with st.expander("Model status / warmup", expanded=True):
        if st.button("Warm up model (load into GPU)"):
            with st.spinner("Loading Qwen2.5-7B-Instruct into GPU..."):
                _ = get_hf_llm(HF_MODEL_ID)
            st.success("Model loaded!")
 
    user_msg = st.chat_input("Ask a question about this business...")
    if user_msg:
        st.session_state.chat_history.append({"role": "user", "content": user_msg})

        # 1) Retrieve relevant chunks from Chroma (RAG)
        hits = retrieve_top_k(agent["id"], user_msg, k=4)

        # 2) Build grounded prompt with citations + guardrails
        prompt = build_rag_prompt(agent, user_msg, hits)

        # 3) Generate with Hugging Face (Qwen2.5-7B-Instruct)
        try:
            answer = hf_generate(prompt)
        except Exception as e:
            answer = f"Model error: {e}"

        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()


    st.divider()
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("⬅️ Back to Publish View", use_container_width=True):
            go("publish_view")
    with col2:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

# ----------------------------
# Router
# ----------------------------
route = st.session_state.route
if route == "admin_home":
    page_admin_home()
elif route == "create_wizard":
    page_create_wizard()
elif route == "publish_view":
    page_publish_view()
elif route == "customer_view":
    page_customer_view()
else:
    page_admin_home()
