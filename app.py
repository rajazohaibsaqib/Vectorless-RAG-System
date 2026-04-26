"""
app.py
------
Developer Pipeline Dashboard — PageIndex Vectorless RAG.

Shows every internal step for both pipelines:
  Ingest : Upload → Submit API → Poll Index → LLM Builds Tree → Fetch Tree
  Query  : Input → Compress Tree → LLM Reasoning → Node Select → Fetch Content → Answer

Tabs:
  1. 📤 Ingest Pipeline  — live step-by-step ingestion with data at every stage
  2. 🌲 Tree Explorer    — browse & inspect every node in the JSON tree
  3. 🔍 Query Pipeline   — full developer trace of the 5-step RAG process
  4. 💬 Chat             — multi-turn conversation via PageIndex Chat API

Run:
    streamlit run app.py
"""

import os
import json
import time
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PageIndex RAG · Dev Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1rem; }

    /* ── Pipeline bar ── */
    .pip-bar {
        display: flex; align-items: center; gap: 0;
        background: #0d1117; border: 1px solid #21262d;
        border-radius: 12px; padding: 14px 18px;
        margin-bottom: 20px; overflow-x: auto;
    }
    .pip-step {
        display: flex; flex-direction: column; align-items: center;
        justify-content: space-between;
        min-width: 96px; padding: 10px 12px;
        border-radius: 10px; border: 2px solid;
        text-align: center; flex-shrink: 0;
    }
    .pip-step.pending { border-color:#374151; background:#1c2333; }
    .pip-step.running { border-color:#3b82f6; background:#1e3a5f;
                        box-shadow: 0 0 14px #3b82f660; }
    .pip-step.done    { border-color:#10b981; background:#064e3b; }
    .pip-step.error   { border-color:#ef4444; background:#450a0a; }
    .pip-icon  { font-size:1.4rem; }
    .pip-name  { font-size:0.69rem; font-weight:700; color:#e5e7eb;
                 margin-top:4px; letter-spacing:.2px; }
    .pip-badge { font-size:0.66rem; margin-top:5px; padding:2px 8px;
                 border-radius:20px; font-weight:700; }
    .pending .pip-badge { background:#374151; color:#9ca3af; }
    .running .pip-badge { background:#1d4ed8; color:#bfdbfe; }
    .done    .pip-badge { background:#065f46; color:#6ee7b7; }
    .error   .pip-badge { background:#7f1d1d; color:#fca5a5; }
    .pip-arrow { color:#4b5563; font-size:1.2rem; padding:0 5px;
                 flex-shrink:0; margin-top:-4px; }

    /* ── Data display ── */
    .data-label {
        font-size:0.71rem; font-weight:700; color:#6b7280;
        text-transform:uppercase; letter-spacing:.7px; margin-bottom:4px;
    }
    .data-value {
        font-size:0.83rem; color:#e5e7eb; font-family:monospace;
        background:#161b22; border-radius:6px; padding:8px 12px;
        white-space:pre-wrap; overflow-x:auto; max-height:240px; overflow-y:auto;
    }

    /* ── LLM reasoning ── */
    .thinking-block {
        background:#0f1c30; border-left:4px solid #6366f1;
        border-radius:6px; padding:12px 16px;
        font-size:0.83rem; color:#c7d2fe; line-height:1.65;
        white-space:pre-wrap; max-height:280px; overflow-y:auto;
    }

    /* ── Node badges ── */
    .node-pill {
        display:inline-block; background:#1e3a5f; border:1px solid #3b82f6;
        border-radius:20px; padding:3px 12px; font-size:0.76rem;
        color:#93c5fd; margin:3px 3px; font-family:monospace;
    }

    /* ── Section content card ── */
    .section-card {
        background:#161b22; border:1px solid #30363d;
        border-radius:8px; padding:12px 16px; margin-bottom:10px;
    }
    .section-title { font-size:0.87rem; font-weight:700; color:#58a6ff; }
    .section-meta  { font-size:0.73rem; color:#8b949e; margin:2px 0 6px; }
    .section-text  {
        font-size:0.79rem; color:#c9d1d9; line-height:1.55;
        white-space:pre-wrap; max-height:160px; overflow-y:auto;
        background:#0d1117; border-radius:4px; padding:8px; margin-top:6px;
    }

    /* ── Final answer ── */
    .answer-box {
        background:#0a1628; border-left:4px solid #38bdf8;
        border-radius:8px; padding:18px 22px;
        color:#e2e8f0; font-size:0.91rem; line-height:1.8;
        white-space:pre-wrap;
    }

    /* ── Token savings ── */
    .savings-badge {
        display:inline-block; background:#14532d; border:1px solid #16a34a;
        border-radius:6px; padding:4px 12px;
        font-size:0.78rem; color:#86efac; font-weight:700;
    }

    /* ── Tree explorer ── */
    .node-id-tag {
        display:inline-block; background:#1c2b3a; border:1px solid #1d4ed8;
        border-radius:4px; padding:1px 7px; font-size:0.73rem;
        color:#60a5fa; margin-right:5px;
    }

    [data-testid="metric-container"] {
        background:#161b22; border:1px solid #21262d;
        border-radius:8px; padding:6px 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state ─────────────────────────────────────────────────────────────
_INIT = {
    "pi_client":      None,
    "openai_client":  None,
    "clients_ready":  False,
    "pi_key_cached":  "",
    "oai_key_cached": "",
    "doc_id":         "",
    "tree":           [],
    "ingest_run":     None,   # dict of step_name → step result
    "query_run":      None,   # dict of step_name → step result
    "chat_history":   [],
}
for _k, _v in _INIT.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Import project modules ────────────────────────────────────────────────────
try:
    from pageindex import PageIndexClient
    from openai import OpenAI
    from document_manager import get_document_tree, count_nodes
    from tree_search import llm_tree_search, compress_tree, find_nodes_by_ids
    from rag_pipeline import generate_answer
    from expert_rules import (
        llm_tree_search_with_expert,
        TECHNICAL_EXPERT_RULES,
        FINANCIAL_EXPERT_RULES,
    )
    from config import PAGEINDEX_API_KEY, OPENAI_API_KEY
except ImportError as exc:
    st.error(f"**Missing dependency:** `{exc}`\n\nRun: `pip install -r requirements.txt`")
    st.stop()

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_OPTIONS = ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"]
EXPERT_OPTIONS = {
    "Technical / ML / Engineering":  TECHNICAL_EXPERT_RULES,
    "Financial / Annual Report":     FINANCIAL_EXPERT_RULES,
    "None — Basic RAG":              "",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _tok(obj) -> int:
    """Rough token estimate (no tiktoken needed)."""
    return max(1, len(str(obj)) // 4)


def _count_compressed(nodes: list) -> int:
    total = len(nodes)
    for n in nodes:
        if n.get("children"):
            total += _count_compressed(n["children"])
    return total


def pipeline_bar(steps: list) -> str:
    """Build a horizontal HTML pipeline bar from a list of step dicts."""
    BADGE = {"pending": "waiting", "running": "running…", "done": "done ✓", "error": "error ✗"}
    parts = []
    for i, s in enumerate(steps):
        cls = s.get("status", "pending")
        parts.append(
            f'<div class="pip-step {cls}">'
            f'<div class="pip-icon">{s["icon"]}</div>'
            f'<div class="pip-name">{s["name"]}</div>'
            f'<div class="pip-badge">{BADGE[cls]}</div>'
            f'</div>'
        )
        if i < len(steps) - 1:
            parts.append('<div class="pip-arrow">▶</div>')
    return f'<div class="pip-bar">{"".join(parts)}</div>'


def _tree_html(nodes: list, indent: int = 0) -> list:
    """Recursively build HTML lines for the tree display."""
    lines = []
    for node in nodes:
        gap    = "&nbsp;&nbsp;&nbsp;&nbsp;" * indent
        prefix = "└─ " if indent > 0 else ""
        lines.append(
            f'{gap}<span style="color:#8b949e">{prefix}</span>'
            f'<span class="node-id-tag">{node.get("node_id","?")}</span>'
            f'<b style="color:#c9d1d9">{node.get("title","?")}</b>'
            f'<span style="color:#6b7280;font-size:.74rem"> (p.{node.get("page_index","?")})</span>'
        )
        if node.get("nodes"):
            lines.extend(_tree_html(node["nodes"], indent + 1))
    return lines


def _init_clients(pi_key: str, oai_key: str) -> None:
    st.session_state.pi_client      = PageIndexClient(api_key=pi_key)
    st.session_state.openai_client  = OpenAI(api_key=oai_key)
    st.session_state.clients_ready  = True
    st.session_state.pi_key_cached  = pi_key
    st.session_state.oai_key_cached = oai_key


# ════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
# Load keys from .env (never shown in UI)
pi_key  = PAGEINDEX_API_KEY or ""
oai_key = OPENAI_API_KEY     or ""
keys_ok = bool(pi_key and oai_key)

if keys_ok and not st.session_state.clients_ready:
    _init_clients(pi_key, oai_key)

with st.sidebar:
    st.markdown("## 🔬 Dev Dashboard")
    st.caption("PageIndex · Vectorless RAG")
    st.divider()

    # ── Key status (read-only, loaded from .env) ─────────────────────────────
    st.markdown("### 🔑 API Status")
    c1, c2 = st.columns(2)
    c1.metric("PageIndex", "✅" if pi_key  else "❌")
    c2.metric("OpenAI",    "✅" if oai_key else "❌")
    if not keys_ok:
        st.error("Add keys to your `.env` file and restart.")

    st.divider()
    st.markdown("### 🤖 Model")
    sel_model: str = st.selectbox("OpenAI model", MODEL_OPTIONS, index=0)

    # Expert rules default (not shown in UI)
    rule_choice: str = "Technical / ML / Engineering"
    sel_rules: str   = EXPERT_OPTIONS[rule_choice]
    use_expert: bool = bool(sel_rules)

    st.divider()
    st.markdown("### 📄 Active Document")
    if st.session_state.doc_id:
        st.success(f"`{st.session_state.doc_id[:28]}…`")
        n_nodes = count_nodes(st.session_state.tree) if st.session_state.tree else "–"
        st.caption(f"Nodes in tree: {n_nodes}")
    else:
        st.info("No document indexed yet.")

    manual_id = st.text_input("Or paste an existing doc_id",
                               placeholder="pi-cmnj5e1b801f801qpozge1pvx")
    if manual_id and manual_id.strip() != st.session_state.doc_id:
        if st.button("Load doc_id", use_container_width=True):
            st.session_state.doc_id = manual_id.strip()
            with st.spinner("Fetching tree…"):
                st.session_state.tree = get_document_tree(
                    st.session_state.pi_client, manual_id.strip()
                )
            st.rerun()


# ════════════════════════════════════════════════════════════════════════════
#  HEADER
# ════════════════════════════════════════════════════════════════════════════
st.markdown("# 🔬 PageIndex RAG — Developer Pipeline Dashboard")
st.caption(
    "Watch every internal step: what data flows in, what the LLM sees, "
    "what comes out — at every stage of both ingest and query pipelines."
)
st.divider()

if not keys_ok:
    st.error("⚠️ API keys missing. Add `PAGEINDEX_API_KEY` and `OPENAI_API_KEY` to your `.env` file and restart the app.")
    st.stop()

tab_ingest, tab_tree, tab_query, tab_chat = st.tabs([
    "📤  Ingest Pipeline",
    "🌲  Tree Explorer",
    "🔍  Query Pipeline",
    "💬  Chat",
])


# ════════════════════════════════════════════════════════════════════════════
#  TAB 1 — INGEST PIPELINE
# ════════════════════════════════════════════════════════════════════════════
with tab_ingest:
    st.markdown("## 📤 Document Ingestion Pipeline")
    st.caption(
        "Upload a PDF → PageIndex submits it to the cloud → "
        "LLM reads document structure (detects TOC or infers from headings) → "
        "Builds a hierarchical JSON tree → stored for zero-vector retrieval."
    )

    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])
    run_ingest_btn = st.button(
        "🚀 Run Ingest Pipeline", type="primary",
        use_container_width=True, disabled=uploaded_file is None,
    )

    # Pipeline bar — derive status from stored run
    ir = st.session_state.ingest_run or {}
    def _si(k: str) -> str:
        return ir.get(k, {}).get("status", "pending")

    ingest_steps = [
        {"icon": "📤", "name": "Upload PDF",   "status": _si("upload")},
        {"icon": "📡", "name": "Submit API",   "status": _si("submit")},
        {"icon": "⏳", "name": "Index Build",  "status": _si("index")},
        {"icon": "🌲", "name": "Fetch Tree",   "status": _si("fetch_tree")},
    ]
    ingest_bar_ph = st.empty()
    ingest_bar_ph.markdown(pipeline_bar(ingest_steps), unsafe_allow_html=True)

    # ── Execute pipeline ───────────────────────────────────────────────────────
    if run_ingest_btn and uploaded_file:
        tmp = f"./tmp_{uploaded_file.name}"
        rd: dict = {}

        # STEP 1 — save file locally
        t0 = time.time()
        with open(tmp, "wb") as fh:
            fh.write(uploaded_file.getvalue())
        rd["upload"] = {
            "status": "done",
            "data": {
                "filename": uploaded_file.name,
                "size_kb":  round(len(uploaded_file.getvalue()) / 1024, 1),
            },
            "duration_ms": int((time.time() - t0) * 1000),
        }
        ingest_steps[0]["status"] = "done"
        ingest_bar_ph.markdown(pipeline_bar(ingest_steps), unsafe_allow_html=True)

        # STEP 2 — submit to PageIndex API
        ingest_steps[1]["status"] = "running"
        ingest_bar_ph.markdown(pipeline_bar(ingest_steps), unsafe_allow_html=True)
        t0 = time.time()
        try:
            with st.spinner("📡 Submitting to PageIndex API…"):
                api_resp = st.session_state.pi_client.submit_document(tmp)
            doc_id = api_resp["doc_id"]
            st.session_state.doc_id = doc_id
            rd["submit"] = {
                "status": "done",
                "data": {"doc_id": doc_id, "api_response": api_resp,
                         "endpoint": "POST /documents"},
                "duration_ms": int((time.time() - t0) * 1000),
            }
            ingest_steps[1]["status"] = "done"
        except Exception as exc:
            rd["submit"] = {"status": "error", "data": {"error": str(exc)}, "duration_ms": 0}
            ingest_steps[1]["status"] = "error"
            ingest_bar_ph.markdown(pipeline_bar(ingest_steps), unsafe_allow_html=True)
            os.remove(tmp)
            st.error(f"Submit failed: {exc}")
            st.stop()
        ingest_bar_ph.markdown(pipeline_bar(ingest_steps), unsafe_allow_html=True)
        st.info(f"📋 Document ID: `{doc_id}`  *(save this to skip re-upload later)*")

        # STEP 3 — poll until index complete
        ingest_steps[2]["status"] = "running"
        ingest_bar_ph.markdown(pipeline_bar(ingest_steps), unsafe_allow_html=True)
        t0 = time.time()
        polls = 0
        stat_ph = st.empty()
        final_status = "unknown"
        while True:
            polls += 1
            res = st.session_state.pi_client.get_document(doc_id)
            final_status = res.get("status", "unknown")
            stat_ph.info(
                f"⏳ Building tree index… **{final_status}** "
                f"— poll {polls} (~{polls * 5}s elapsed)"
            )
            if final_status == "completed":
                stat_ph.success(f"✅ Index ready! ({polls} polls, {polls * 5}s)")
                break
            if final_status == "failed":
                stat_ph.error("❌ Indexing failed.")
                break
            time.sleep(5)

        rd["index"] = {
            "status": "done" if final_status == "completed" else "error",
            "data": {
                "final_status":  final_status,
                "poll_attempts": polls,
                "total_wait_s":  polls * 5,
                "what_pageindex_does": (
                    "1. Receives the PDF in the cloud\n"
                    "2. Scans first ~20 pages for an existing Table of Contents\n"
                    "3a. TOC found  → uses it as skeleton, LLM enriches & nests the hierarchy\n"
                    "3b. No TOC     → LLM reads full document, infers structure from headings\n"
                    "4. Each section boundary becomes one tree node:\n"
                    "   { node_id, title, page_index, text, summary, nodes[] }\n"
                    "5. Tree is cached — subsequent fetches are instant, no re-indexing needed"
                ),
            },
            "duration_ms": int((time.time() - t0) * 1000),
        }
        ingest_steps[2]["status"] = rd["index"]["status"]
        ingest_bar_ph.markdown(pipeline_bar(ingest_steps), unsafe_allow_html=True)
        if final_status != "completed":
            os.remove(tmp)
            st.stop()

        # STEP 4 — fetch the tree
        ingest_steps[3]["status"] = "running"
        ingest_bar_ph.markdown(pipeline_bar(ingest_steps), unsafe_allow_html=True)
        t0 = time.time()
        with st.spinner("📥 Fetching document tree…"):
            tree = get_document_tree(st.session_state.pi_client, doc_id)
        st.session_state.tree = tree

        # Collect first 3 nodes (flatten top-level + children until we get 3)
        def _first_n(nodes, n=3):
            out = []
            for nd in nodes:
                if len(out) >= n:
                    break
                out.append({k: v for k, v in nd.items() if k != "nodes"})
                if nd.get("nodes"):
                    for ch in nd["nodes"]:
                        if len(out) >= n:
                            break
                        out.append({k: v for k, v in ch.items() if k != "nodes"})
            return out[:n]

        rd["fetch_tree"] = {
            "status": "done",
            "data": {
                "top_level_sections": len(tree),
                "total_nodes":        count_nodes(tree),
                "endpoint":           f"GET /documents/{doc_id}/tree?node_summary=true",
                "sample_nodes":       _first_n(tree, 3),
            },
            "duration_ms": int((time.time() - t0) * 1000),
        }
        ingest_steps[3]["status"] = "done"
        ingest_bar_ph.markdown(pipeline_bar(ingest_steps), unsafe_allow_html=True)

        os.remove(tmp)
        st.session_state.ingest_run = rd
        st.success(f"✅ Pipeline complete!  `doc_id = {doc_id}`")
        st.rerun()

    # ── Render step cards from stored run ─────────────────────────────────────
    ir = st.session_state.ingest_run
    if ir:
        st.divider()
        st.markdown("### 🔎 Step-by-Step Breakdown")

        # Card 1: Upload
        d = ir.get("upload", {})
        with st.expander(f"📤 Step 1 — Upload PDF  ({d.get('duration_ms',0)} ms)", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="data-label">File Info</div>', unsafe_allow_html=True)
                st.json({"filename": d["data"]["filename"], "size_kb": d["data"]["size_kb"]})
            with c2:
                st.info(
                    "The PDF is saved to a temporary local path then submitted "
                    "to the PageIndex Cloud SDK. No parsing or chunking happens here."
                )

        # Card 2: Submit API
        d = ir.get("submit", {})
        with st.expander(f"📡 Step 2 — Submit to PageIndex API  ({d.get('duration_ms',0)} ms)", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="data-label">API Call</div>', unsafe_allow_html=True)
                st.code(
                    f"POST /documents\nContent-Type: multipart/form-data\n\n"
                    f"← doc_id: {d['data'].get('doc_id','')}",
                    language="bash",
                )
            with c2:
                st.markdown('<div class="data-label">Full API Response</div>', unsafe_allow_html=True)
                st.json(d["data"].get("api_response", {}))

        # Card 3: Index Build
        d = ir.get("index", {})
        with st.expander(f"🧠 Step 3 — LLM Tree Index Build  ({d['data'].get('total_wait_s',0)}s)", expanded=True):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric("Poll attempts",      d["data"].get("poll_attempts", 0))
                st.metric("Total wait",         f"{d['data'].get('total_wait_s', 0)} s")
                st.metric("Final status",       d["data"].get("final_status", "?"))
            with c2:
                st.markdown('<div class="data-label">What PageIndex does internally</div>',
                            unsafe_allow_html=True)
                st.markdown(
                    f'<div class="data-value">{d["data"].get("what_pageindex_does","")}</div>',
                    unsafe_allow_html=True,
                )
            st.info(
                "📌 **The tree is cached server-side.** You only pay this one-time "
                "LLM build cost once per document — every future query reuses the same tree instantly."
            )

        # Card 4: Fetch Tree
        d = ir.get("fetch_tree", {})
        with st.expander(f"🌲 Step 4 — Fetch Document Tree  ({d.get('duration_ms',0)} ms)", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Top-level sections", d["data"].get("top_level_sections", 0))
            c2.metric("Total nodes",        d["data"].get("total_nodes", 0))
            c3.metric("Duration",           f"{d.get('duration_ms',0)} ms")
            st.markdown('<div class="data-label" style="margin-top:12px">API Call</div>',
                        unsafe_allow_html=True)
            st.code(d["data"].get("endpoint", ""), language="bash")
            st.markdown('<div class="data-label" style="margin-top:10px">Sample Tree Nodes (first 3)</div>',
                        unsafe_allow_html=True)
            for i, sn in enumerate(d["data"].get("sample_nodes", [])):
                with st.expander(f"Node {i+1} — [{sn.get('node_id','?')}] {sn.get('title','?')}  (p.{sn.get('page_index','?')})", expanded=(i == 0)):
                    # Show all fields clearly labelled
                    st.markdown(
                        f'<div class="data-label">node_id</div>'
                        f'<div class="data-value">{sn.get("node_id","?")}</div>'
                        f'<div class="data-label" style="margin-top:8px">title</div>'
                        f'<div class="data-value">{sn.get("title","?")}</div>'
                        f'<div class="data-label" style="margin-top:8px">page_index</div>'
                        f'<div class="data-value">{sn.get("page_index","?")}</div>'
                        f'<div class="data-label" style="margin-top:8px">summary (LLM-generated)</div>'
                        f'<div class="data-value">{(sn.get("prefix_summary") or sn.get("summary") or "–")[:400]}</div>'
                        f'<div class="data-label" style="margin-top:8px">text (raw PDF content preview)</div>'
                        f'<div class="data-value">{(sn.get("text") or "–")[:300]}…</div>',
                        unsafe_allow_html=True,
                    )
            st.caption(
                "**Each node contains:** `node_id` · `title` · `page_index` · "
                "`text` (raw section text) · `summary` (LLM-generated) · `nodes[]` (children)"
            )


# ════════════════════════════════════════════════════════════════════════════
#  TAB 2 — TREE EXPLORER
# ════════════════════════════════════════════════════════════════════════════
with tab_tree:
    st.markdown("## 🌲 Document Tree Explorer")

    if not st.session_state.tree:
        st.warning("Run the Ingest Pipeline first (or paste a doc_id in the sidebar).")
    else:
        tree = st.session_state.tree
        total_n = count_nodes(tree)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Top-level sections", len(tree))
        c2.metric("Total nodes",        total_n)
        c3.metric("Tree depth",         "multi-level")
        c4.metric("doc_id",             st.session_state.doc_id[:14] + "…")

        st.divider()
        col_l, col_r = st.columns([2, 3])

        with col_l:
            st.markdown("### 🗂 Full Hierarchy")
            st.caption("Every node = one retrievable section of the document")
            st.markdown(
                "<br>".join(_tree_html(tree)),
                unsafe_allow_html=True,
            )

        with col_r:
            st.markdown("### 🔎 Node Inspector")
            st.caption("Select any node_id to inspect its full data")

            def _flat(nodes: list) -> list:
                out = []
                for n in nodes:
                    out.append((n["node_id"], n["title"]))
                    if n.get("nodes"):
                        out.extend(_flat(n["nodes"]))
                return out

            flat   = _flat(tree)
            opts   = [f"[{nid}]  {t}" for nid, t in flat]
            picked = st.selectbox("Node", opts, index=0)
            picked_id = picked.split("]")[0].lstrip("[").strip()

            matched = find_nodes_by_ids(tree, [picked_id])
            if matched:
                nd = matched[0]
                st.markdown(f"#### `[{nd['node_id']}]`  {nd['title']}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Page",         nd.get("page_index", "?"))
                m2.metric("Children",     len(nd.get("nodes", [])))
                m3.metric("Chars",        len(nd.get("text", "")))

                t1, t2, t3 = st.tabs(["📋 Summary", "📄 Raw Text", "📦 Full JSON"])
                with t1:
                    summary = nd.get("summary") or nd.get("text", "")[:400]
                    st.markdown(
                        f'<div class="data-value">{summary}</div>',
                        unsafe_allow_html=True)
                with t2:
                    raw = nd.get("text", "No content.")
                    st.markdown(
                        f'<div class="data-value">{raw[:2500]}{"…" if len(raw)>2500 else ""}</div>',
                        unsafe_allow_html=True)
                    st.caption(f"Total: {len(raw)} chars · ~{_tok(raw)} tokens")
                with t3:
                    display = {k: v for k, v in nd.items() if k != "nodes"}
                    display["nodes"] = f"[{len(nd.get('nodes',[]))} child(ren)]"
                    st.json(display)


# ════════════════════════════════════════════════════════════════════════════
#  TAB 3 — QUERY PIPELINE
# ════════════════════════════════════════════════════════════════════════════
with tab_query:
    st.markdown("## 🔍 Query Pipeline — Full Developer Trace")
    st.caption(
        "See exactly what the LLM receives, how it reasons over the tree, "
        "which nodes it selects, what content is retrieved, "
        "and how the cited answer is assembled — step by step."
    )

    if not st.session_state.tree:
        st.warning("Index a document first (📤 **Ingest Pipeline** tab).")
    else:
        q_input = st.text_area(
            "Your question",
            placeholder="e.g. What topics are covered in modern LLM finetuning?",
            height=80,
        )

        info_col, btn_col = st.columns([4, 1])
        mode_label = "⭐ Expert-Guided RAG" if use_expert else "🔵 Basic RAG"
        info_col.info(
            f"**Mode:** {mode_label}  ·  **Model:** {sel_model}"
            + (f"  ·  **Rules:** {rule_choice}" if use_expert else "")
        )
        run_q_btn = btn_col.button("▶ Run", type="primary", use_container_width=True)

        # Pipeline bar placeholder
        qr = st.session_state.query_run or {}
        def _sq(k: str) -> str:
            return qr.get(k, {}).get("status", "pending")

        q_steps = [
            {"icon": "❓", "name": "Query Input",  "status": _sq("input")},
            {"icon": "🗜", "name": "Compress Tree", "status": _sq("compress")},
            {"icon": "🧠", "name": "LLM Reasoning", "status": _sq("llm")},
            {"icon": "🎯", "name": "Node Select",   "status": _sq("select")},
            {"icon": "📄", "name": "Fetch Content", "status": _sq("fetch")},
            {"icon": "✍",  "name": "Generate",      "status": _sq("generate")},
        ]
        q_bar_ph = st.empty()
        q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)

        # ── Execute query pipeline ─────────────────────────────────────────────
        if run_q_btn:
            if not q_input.strip():
                st.warning("Please enter a question.")
            else:
                tree   = st.session_state.tree
                oc     = st.session_state.openai_client
                qd: dict = {}

                # S1 — input (instant)
                qd["input"] = {
                    "status": "done",
                    "data": {"query": q_input, "mode": mode_label,
                             "model": sel_model, "rules": rule_choice},
                    "duration_ms": 0,
                }
                q_steps[0]["status"] = "done"
                q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)

                # S2 — compress tree
                q_steps[1]["status"] = "running"
                q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)
                t0 = time.time()
                compressed = compress_tree(tree)
                n_full     = count_nodes(tree)
                n_comp     = _count_compressed(compressed)
                tok_before = _tok(json.dumps(tree))
                tok_after  = _tok(json.dumps(compressed))
                saving_pct = round((1 - tok_after / max(tok_before, 1)) * 100, 1)
                qd["compress"] = {
                    "status": "done",
                    "data": {
                        "nodes_in":            n_full,
                        "nodes_out":           n_comp,
                        "tokens_full_tree":    tok_before,
                        "tokens_compressed":   tok_after,
                        "saving_pct":          saving_pct,
                        "what_is_stripped":    (
                            "The full 'text' field (raw PDF content) is removed from every node.\n"
                            "Only kept: node_id, title, page, summary[:150], children.\n"
                            "The LLM only needs structure to decide relevance — not full text."
                        ),
                        "compressed_sample":   compressed[:2],
                    },
                    "duration_ms": int((time.time() - t0) * 1000),
                }
                q_steps[1]["status"] = "done"
                q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)

                # S3 — LLM reasoning
                q_steps[2]["status"] = "running"
                q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)
                t0 = time.time()
                try:
                    with st.spinner("🧠 LLM reasoning over the compressed tree…"):
                        if use_expert:
                            sr = llm_tree_search_with_expert(
                                q_input, tree, sel_rules, oc, model=sel_model)
                        else:
                            sr = llm_tree_search(q_input, tree, oc, model=sel_model)
                except Exception as exc:
                    qd["llm"] = {"status": "error", "data": {"error": str(exc)}, "duration_ms": 0}
                    q_steps[2]["status"] = "error"
                    q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)
                    st.error(str(exc))
                    st.stop()

                qd["llm"] = {
                    "status": "done",
                    "data": {
                        "model":            sel_model,
                        "approx_tokens_in": tok_after + _tok(q_input),
                        "thinking":         sr.get("thinking", ""),
                        "node_list":        sr.get("node_list", []),
                        "nodes_selected":   len(sr.get("node_list", [])),
                        "used_expert_rules": use_expert,
                    },
                    "duration_ms": int((time.time() - t0) * 1000),
                }
                q_steps[2]["status"] = "done"
                q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)

                # S4 — node selection
                t0       = time.time()
                nids     = sr.get("node_list", [])
                ret_nodes = find_nodes_by_ids(tree, nids)
                qd["select"] = {
                    "status": "done",
                    "data": {
                        "selected_ids": nids,
                        "count":        len(ret_nodes),
                        "total_in_tree": n_full,
                        "sections":      [
                            {"id": n["node_id"], "title": n["title"],
                             "page": n.get("page_index", "?")}
                            for n in ret_nodes
                        ],
                    },
                    "duration_ms": int((time.time() - t0) * 1000),
                }
                q_steps[3]["status"] = "done"
                q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)

                # S5 — fetch content (nodes already in memory)
                t0 = time.time()
                total_chars = sum(len(n.get("text", "")) for n in ret_nodes)
                qd["fetch"] = {
                    "status": "done",
                    "data": {
                        "sections_count": len(ret_nodes),
                        "total_chars":    total_chars,
                        "approx_tokens":  _tok("x" * total_chars),
                        "sections": [
                            {
                                "node_id": n["node_id"],
                                "title":   n["title"],
                                "page":    n.get("page_index", "?"),
                                "text_preview": (n.get("text") or "")[:280],
                                "full_chars":   len(n.get("text") or ""),
                            }
                            for n in ret_nodes
                        ],
                    },
                    "duration_ms": int((time.time() - t0) * 1000),
                }
                q_steps[4]["status"] = "done"
                q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)

                # S6 — generate answer
                q_steps[5]["status"] = "running"
                q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)
                t0 = time.time()
                try:
                    with st.spinner("✍ Generating cited answer…"):
                        answer = generate_answer(q_input, ret_nodes, oc, model=sel_model)
                except Exception as exc:
                    qd["generate"] = {"status": "error", "data": {"error": str(exc)}, "duration_ms": 0}
                    q_steps[5]["status"] = "error"
                    q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)
                    st.error(str(exc))
                    st.stop()

                qd["generate"] = {
                    "status": "done",
                    "data": {
                        "model":       sel_model,
                        "answer":      answer,
                        "answer_chars": len(answer),
                        "answer_tokens": _tok(answer),
                    },
                    "duration_ms": int((time.time() - t0) * 1000),
                }
                q_steps[5]["status"] = "done"
                q_bar_ph.markdown(pipeline_bar(q_steps), unsafe_allow_html=True)

                st.session_state.query_run = qd
                st.rerun()

        # ── Render stored query step cards ─────────────────────────────────────
        qr = st.session_state.query_run
        if qr:
            # ── ANSWER FIRST ──────────────────────────────────────────────────
            gen = qr.get("generate", {})
            if gen.get("status") == "done":
                st.divider()
                st.markdown("### 📝 Answer")
                total_ms_top = sum(
                    qr.get(k, {}).get("duration_ms", 0)
                    for k in ("compress", "llm", "select", "fetch", "generate")
                )
                ac1, ac2, ac3 = st.columns(3)
                ac1.metric("Model",          gen["data"]["model"])
                ac2.metric("Answer tokens",  gen["data"]["answer_tokens"])
                ac3.metric("Total time",     f"{total_ms_top} ms")
                st.markdown(
                    f'<div class="answer-box">{gen["data"]["answer"]}</div>',
                    unsafe_allow_html=True,
                )

            st.divider()
            st.markdown("### 🔎 How It Got There — Pipeline Trace")
            st.caption("Every step below shows exactly what happened internally to produce the answer above.")

            # S1 — Input
            d = qr.get("input", {})
            with st.expander("❓ Step 1 — Query Input", expanded=True):
                st.markdown(
                    '<div class="data-label">Query text</div>'
                    f'<div class="data-value">{d["data"]["query"]}</div>',
                    unsafe_allow_html=True,
                )
                c1, c2, c3 = st.columns(3)
                c1.metric("Mode",   d["data"]["mode"])
                c2.metric("Model",  d["data"]["model"])
                c3.metric("Rules",  d["data"]["rules"])

            # S2 — Compress
            d = qr.get("compress", {})
            with st.expander(f"🗜 Step 2 — Tree Compression  ({d.get('duration_ms',0)} ms)", expanded=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Tree nodes",         d["data"]["nodes_in"])
                c2.metric("Tokens (full tree)",  d["data"]["tokens_full_tree"])
                c3.metric("Tokens (compressed)", d["data"]["tokens_compressed"])
                c4.metric("Token saving",        f"{d['data']['saving_pct']}%")

                st.markdown(
                    f'<span class="savings-badge">'
                    f'🎯 {d["data"]["saving_pct"]}% fewer tokens sent to the LLM</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-label" style="margin-top:12px">What gets stripped</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="data-value">{d["data"]["what_is_stripped"]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-label" style="margin-top:12px">How the tree is parsed before sending to LLM</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-value">'
                    '1. Walk every node recursively (depth-first)\n'
                    '2. For each node keep: node_id, title, page, summary[:150]\n'
                    '3. Strip the full "text" field entirely (too large)\n'
                    '4. Preserve parent→children nesting so LLM sees document hierarchy\n'
                    '5. Serialise the result to JSON and embed in the prompt\n'
                    '→ LLM receives a compact "Table of Contents" view, not raw PDF text'
                    '</div>',
                    unsafe_allow_html=True,
                )
                with st.expander("🔍 Compressed tree sample (first 2 nodes — exactly what LLM sees)", expanded=False):
                    st.json(d["data"]["compressed_sample"])

            # S3 — LLM Reasoning
            d = qr.get("llm", {})
            with st.expander(f"🧠 Step 3 — LLM Reasoning  ({d.get('duration_ms',0)} ms)", expanded=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Model",             d["data"]["model"])
                c2.metric("~Tokens in prompt", d["data"]["approx_tokens_in"])
                c3.metric("Nodes selected",    d["data"]["nodes_selected"])
                c4.metric("Expert rules used", "Yes" if d["data"]["used_expert_rules"] else "No")

                st.markdown(
                    '<div class="data-label" style="margin-top:12px">What the LLM is asked to do</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-value">'
                    'Prompt sent to LLM contains:\n'
                    '  • The user query\n'
                    '  • The full compressed tree (node_id + title + page + summary for every node)\n'
                    '  • (Optional) Expert routing rules\n'
                    '\n'
                    'LLM is instructed to:\n'
                    '  1. Read the query\n'
                    '  2. Scan the tree titles and summaries like a human reading a Table of Contents\n'
                    '  3. Reason step-by-step about which sections are relevant\n'
                    '  4. Return a JSON: { "thinking": "...", "node_list": ["0003", "0007", ...] }\n'
                    '\n'
                    'This replaces cosine-similarity entirely — no vectors, no embeddings.'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-label" style="margin-top:12px">'
                    'LLM Step-by-Step Reasoning (the "thinking" field returned by the model)</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="thinking-block">{d["data"]["thinking"]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-label" style="margin-top:12px">Selected Node IDs  (output of LLM reasoning)</div>',
                    unsafe_allow_html=True,
                )
                badges = "".join(
                    f'<span class="node-pill">{nid}</span>'
                    for nid in d["data"]["node_list"]
                )
                st.markdown(badges or "<i style='color:#6b7280'>none selected</i>",
                            unsafe_allow_html=True)

            # S4 — Node Selection
            d = qr.get("select", {})
            with st.expander(f"🎯 Step 4 — Node Selection  ({d.get('duration_ms',0)} ms)", expanded=True):
                c1, c2, c3 = st.columns(3)
                c1.metric("Nodes selected",  d["data"]["count"])
                c2.metric("Total in tree",   d["data"]["total_in_tree"])
                c3.metric("% of tree used",  f"{round(d['data']['count']/max(d['data']['total_in_tree'],1)*100,1)}%")

                st.markdown(
                    '<div class="data-label" style="margin-top:10px">How tree traversal works to fetch these nodes</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-value">'
                    'find_nodes_by_ids(tree, node_list):\n'
                    '  1. Start at the root list of the tree\n'
                    '  2. For each node, check if node["node_id"] is in the selected ID list\n'
                    '  3. If match → append full node (including raw text) to results\n'
                    '  4. Recurse into node["nodes"] (children) and repeat\n'
                    '  5. Continue until the entire tree has been walked\n'
                    '\n'
                    'Result: Full node objects are returned in tree-traversal order.\n'
                    'The raw "text" field (stripped during compression) is now included — this is\n'
                    'what gets passed to the LLM as context in the next step.'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-label" style="margin-top:10px">Matched Sections</div>',
                    unsafe_allow_html=True,
                )
                for i, sec in enumerate(d["data"]["sections"]):
                    st.markdown(
                        f'<div class="section-card">'
                        f'<span style="color:#6b7280;font-size:.73rem">#{i+1} &nbsp;</span>'
                        f'<span class="node-id-tag">{sec["id"]}</span>'
                        f'<span class="section-title">{sec["title"]}</span>'
                        f'<span class="section-meta"> — page {sec["page"]}</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            # S5 — Fetch Content
            d = qr.get("fetch", {})
            with st.expander(f"📄 Step 5 — Content Retrieval  ({d.get('duration_ms',0)} ms)", expanded=True):
                c1, c2, c3 = st.columns(3)
                c1.metric("Sections fetched",  d["data"]["sections_count"])
                c2.metric("Total chars",       d["data"]["total_chars"])
                c3.metric("~Tokens in context", d["data"]["approx_tokens"])

                st.markdown(
                    '<div class="data-label" style="margin-top:10px">Section Content (preview)</div>',
                    unsafe_allow_html=True,
                )
                for sec in d["data"]["sections"]:
                    preview_txt = sec["text_preview"] or "(no text)"
                    ellipsis    = "…" if sec["full_chars"] > 280 else ""
                    st.markdown(
                        f'<div class="section-card">'
                        f'<span class="node-id-tag">{sec["node_id"]}</span>'
                        f'<span class="section-title">{sec["title"]}</span>'
                        f'<span class="section-meta"> · p.{sec["page"]} · {sec["full_chars"]} chars</span>'
                        f'<div class="section-text">{preview_txt}{ellipsis}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            # S6 — Generate Answer (collapsed — answer already shown at top)
            d = qr.get("generate", {})
            with st.expander(f"✍ Step 6 — Answer Generation  ({d.get('duration_ms',0)} ms)", expanded=False):
                c1, c2, c3 = st.columns(3)
                c1.metric("Model",           d["data"]["model"])
                c2.metric("Answer length",   f"{d['data']['answer_chars']} chars")
                c3.metric("~Answer tokens",  d["data"]["answer_tokens"])
                st.markdown(
                    '<div class="data-label" style="margin-top:10px">What the LLM is given</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-value">'
                    'Prompt structure sent to LLM for answer generation:\n'
                    '  • System: "You are an expert document analyst. Answer using ONLY the provided context.\n'
                    '             For every claim, cite section title and page number."\n'
                    '  • Context block: each retrieved node formatted as:\n'
                    '      [Section: \'title\' | Page N]\n'
                    '      <full raw text of that section>\n'
                    '  • User question\n'
                    '\n'
                    'LLM produces a cited answer — it cannot hallucinate sections not in the context.'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="data-label" style="margin-top:12px">Answer (also shown at top of page)</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="answer-box">{d["data"]["answer"]}</div>',
                    unsafe_allow_html=True,
                )


# ════════════════════════════════════════════════════════════════════════════
#  TAB 4 — CHAT
# ════════════════════════════════════════════════════════════════════════════
with tab_chat:
    st.markdown("## 💬 Chat with Document")
    st.caption(
        "Multi-turn conversation via the **PageIndex Chat API**. "
        "No separate OpenAI call needed — PageIndex runs its own hosted LLM."
    )

    if not st.session_state.doc_id:
        st.warning("Index a document first (📤 Ingest Pipeline tab).")
    else:
        _, clr_col = st.columns([6, 1])
        with clr_col:
            if st.button("🗑 Clear"):
                st.session_state.chat_history = []
                st.rerun()

        # Render existing history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_msg = st.chat_input("Ask anything about your document…")
        if user_msg:
            with st.chat_message("user"):
                st.markdown(user_msg)

            st.session_state.chat_history.append({"role": "user", "content": user_msg})

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    try:
                        resp  = st.session_state.pi_client.chat_completions(
                            messages=st.session_state.chat_history,
                            doc_id=st.session_state.doc_id,
                        )
                        reply = resp["choices"][0]["message"]["content"]
                    except Exception as exc:
                        reply = f"⚠️ PageIndex Chat API error: {exc}"
                st.markdown(reply)

            st.session_state.chat_history.append({"role": "assistant", "content": reply})
