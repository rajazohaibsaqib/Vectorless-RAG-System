"""
main.py
-------
PageIndex — Vectorless RAG  |  End-to-End Demo Runner

Demonstrates every stage of the pipeline:
  1. Client initialisation (PageIndex + OpenAI)
  2. Upload PDF & wait for tree index to build
  3. Inspect the hierarchical tree structure
  4. Basic LLM tree search (raw node selection)
  5. Full Vectorless RAG pipeline (tree search → retrieve → answer)
  6. Expert-guided retrieval (domain rules injected into prompt)
  7. PageIndex Chat API (zero LLM setup, single-turn + multi-turn)

HOW TO RUN
----------
  1. pip install -r requirements.txt
  2. cp .env.example .env
     # Fill in PAGEINDEX_API_KEY (https://dash.pageindex.ai/api-keys)
     # Fill in OPENAI_API_KEY     (https://platform.openai.com)
  3. Place your PDF at the path set in PDF_PATH below
  4. python main.py

TIP: If you have already uploaded the document before, replace the call to
upload_pdf() + wait_for_indexing() with:
    doc_id = "pi-your-existing-doc-id-here"
and the notebook will skip re-upload and re-indexing entirely.
"""

import os
from pageindex import PageIndexClient
from openai import OpenAI

from config import PAGEINDEX_API_KEY, OPENAI_API_KEY
from document_manager import (
    upload_pdf,
    wait_for_indexing,
    get_document_tree,
    print_tree,
    count_nodes,
)
from tree_search import llm_tree_search, find_nodes_by_ids
from rag_pipeline import vectorless_rag
from expert_rules import (
    llm_tree_search_with_expert,
    expert_rag,
    TECHNICAL_EXPERT_RULES,
    FINANCIAL_EXPERT_RULES,
)
from chat_api import ask_document, chat_with_doc


# ── CONFIGURE THIS ────────────────────────────────────────────────────────────
PDF_PATH = "./sample_document.pdf"   # ← Change to the path of your PDF

# Optional: if you've already uploaded this document, paste its doc_id here
# and the script will skip upload + indexing.
EXISTING_DOC_ID = ""                 # e.g. "pi-cmnj5e1b801f801qpozge1pvx"

# Choose which expert rule set matches your document type:
#   TECHNICAL_EXPERT_RULES   for technical / ML / engineering documents
#   FINANCIAL_EXPERT_RULES   for annual reports / 10-K filings
#   Write your own string    for any other domain
EXPERT_RULES = TECHNICAL_EXPERT_RULES
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:

    # ── Section 1: Initialise Clients ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SECTION 1 — Client Initialisation")
    print("=" * 60)

    if not PAGEINDEX_API_KEY:
        raise ValueError(
            "PAGEINDEX_API_KEY is missing.\n"
            "Copy .env.example → .env and add your keys."
        )
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is missing.\n"
            "Copy .env.example → .env and add your keys."
        )

    pi_client     = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
    print("✅ PageIndex client ready")
    print("✅ OpenAI client ready")

    # ── Section 2: Upload & Index PDF ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SECTION 2 — Upload & Index PDF")
    print("=" * 60)

    if EXISTING_DOC_ID:
        doc_id = EXISTING_DOC_ID
        print(f"♻️  Reusing existing document: {doc_id}")
    else:
        if not os.path.exists(PDF_PATH):
            raise FileNotFoundError(
                f"PDF not found: {PDF_PATH}\n"
                "Update PDF_PATH at the top of main.py."
            )
        doc_id  = upload_pdf(pi_client, PDF_PATH)
        success = wait_for_indexing(pi_client, doc_id)
        if not success:
            return

    # ── Section 3: Inspect the Tree ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SECTION 3 — Document Tree Structure")
    print("=" * 60)

    tree = get_document_tree(pi_client, doc_id)
    print(f"📊 Top-level sections : {len(tree)}")
    print(f"🔢 Total nodes (all)  : {count_nodes(tree)}")
    print("\n🌲 Full Document Structure:")
    print_tree(tree)

    # ── Section 4: Basic LLM Tree Search ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("SECTION 4 — LLM Tree Search (raw node selection)")
    print("=" * 60)

    query = "What are the main topics covered in this document?"
    print(f"🔍 Query: {query}\n")

    result = llm_tree_search(query, tree, openai_client)
    print("🧠 LLM Reasoning:")
    print(result.get("thinking", "N/A"))
    print(f"\n🎯 Selected node IDs : {result.get('node_list', [])}")

    selected_nodes = find_nodes_by_ids(tree, result.get("node_list", []))
    print(f"📄 Matched sections  : {[n['title'] for n in selected_nodes]}")

    # ── Section 5: Full Vectorless RAG Pipeline ───────────────────────────────
    print("\n" + "=" * 60)
    print("SECTION 5 — Full Vectorless RAG Pipeline")
    print("=" * 60)

    demo_queries = [
        "Summarise what this document is about.",
        "What are the most advanced topics covered?",
    ]

    for q in demo_queries:
        print()
        answer = vectorless_rag(q, tree, openai_client, verbose=False)
        print(f"Q: {q}")
        print(f"A: {answer[:500]}…")
        print("-" * 55)

    # ── Section 6: Expert-Guided Retrieval ────────────────────────────────────
    print("\n" + "=" * 60)
    print("SECTION 6 — Expert-Guided Retrieval")
    print("=" * 60)

    expert_query = "What topics are covered and where should I start learning?"
    print(f"🔍 Query: {expert_query}\n")

    print("── Without Expert Rules ──")
    basic = llm_tree_search(expert_query, tree, openai_client)
    print(f"Nodes selected : {basic.get('node_list')}\n")

    print("── With Expert Rules ──")
    guided = llm_tree_search_with_expert(
        expert_query, tree, EXPERT_RULES, openai_client
    )
    print(f"Nodes selected : {guided.get('node_list')}")
    print(f"Reasoning      : {guided.get('thinking', '')[:350]}…")

    print("\n── Expert-Guided Full Answer ──")
    expert_answer = expert_rag(expert_query, tree, EXPERT_RULES, openai_client)
    print(expert_answer)

    # ── Section 7: Chat API ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SECTION 7 — PageIndex Chat API")
    print("=" * 60)

    # Single-turn
    single_question = "What are the key findings in this document?"
    print(f"💬 Single-turn question: {single_question}\n")
    single_answer = ask_document(single_question, doc_id, pi_client)
    print(f"🤖 Answer:\n{single_answer}\n")

    # Multi-turn conversation
    print("── Multi-turn Conversation ──")
    history = []
    conversation = [
        "Give me a brief overview of this document.",
        "Which section covers the most advanced content?",
        "How many total topics are included?",
    ]
    for cq in conversation:
        print(f"\n👤 User: {cq}")
        reply = chat_with_doc(cq, doc_id, pi_client, conversation_history=history)
        print(f"🤖 Assistant: {reply[:350]}…")
        print("-" * 55)

    # ── Done ───────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("✅ All sections complete!")
    print(f"📌 Document ID for reuse: {doc_id}")
    print("   Set EXISTING_DOC_ID = that ID to skip re-upload next run.")
    print("=" * 60)


if __name__ == "__main__":
    main()
