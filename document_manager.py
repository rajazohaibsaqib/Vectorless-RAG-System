"""
document_manager.py
-------------------
Handles all interactions with the PageIndex cloud:
  - Uploading a PDF
  - Polling until the tree index is ready
  - Fetching the tree structure
  - Utility helpers (print_tree, count_nodes)
"""

import time
from pageindex import PageIndexClient
from config import POLL_INTERVAL


def upload_pdf(pi_client: PageIndexClient, pdf_path: str) -> str:
    """
    Upload a PDF to PageIndex and return its doc_id.

    Args:
        pi_client:  Authenticated PageIndexClient instance.
        pdf_path:   Local path to the PDF file.

    Returns:
        doc_id (str) — used for all subsequent operations on that document.
    """
    print(f"📤 Uploading: {pdf_path}")
    result = pi_client.submit_document(pdf_path)
    doc_id: str = result["doc_id"]
    print(f"✅ Uploaded!  Document ID: {doc_id}")
    print("   (Save this ID — you can reuse it without re-uploading)")
    return doc_id


def wait_for_indexing(pi_client: PageIndexClient, doc_id: str) -> bool:
    """
    Poll the PageIndex API until the hierarchical tree index is built.

    PageIndex uses an LLM to read the document structure and build the tree
    asynchronously.  For a 50-page PDF this typically takes 30–90 seconds.

    Args:
        pi_client:  Authenticated PageIndexClient instance.
        doc_id:     Document ID returned by upload_pdf().

    Returns:
        True if indexing completed successfully, False if it failed.
    """
    print("\n⏳ Building tree index …")
    print("   (Runs once per document — the index is cached for reuse)")

    while True:
        status_result = pi_client.get_document(doc_id)
        status: str = status_result.get("status", "unknown")
        print(f"   Status: {status}")

        if status == "completed":
            print("\n✅ Tree index ready!")
            return True
        if status == "failed":
            print("\n❌ Processing failed. Check your PDF format and try again.")
            return False

        time.sleep(POLL_INTERVAL)


def get_document_tree(pi_client: PageIndexClient, doc_id: str) -> list:
    """
    Fetch the full hierarchical tree for an indexed document.

    Each node in the tree represents a section of the document and contains:
      - node_id     : unique ID used for retrieval
      - title       : section heading
      - page_index  : page number in the original PDF
      - text        : raw section text
      - summary     : LLM-generated summary (included when node_summary=True)
      - nodes       : list of child nodes (nested sections)

    Args:
        pi_client:  Authenticated PageIndexClient instance.
        doc_id:     Document ID.

    Returns:
        List of top-level tree nodes (the full tree, recursively nested).
    """
    tree_result = pi_client.get_tree(doc_id, node_summary=True)
    return tree_result.get("result", [])


def print_tree(nodes: list, indent: int = 0) -> None:
    """
    Recursively print tree node titles for a visual overview.

    Example output:
        [0000] Introduction  (p.1)
          └─ [0001] Background  (p.1)
        [0002] Results  (p.5)
    """
    for node in nodes:
        prefix = "  " * indent + ("└─ " if indent > 0 else "")
        page = node.get("page_index", "?")
        print(f"{prefix}[{node['node_id']}] {node['title']}  (p.{page})")
        if node.get("nodes"):
            print_tree(node["nodes"], indent + 1)


def count_nodes(nodes: list) -> int:
    """Recursively count all nodes (sections) in the tree."""
    total = len(nodes)
    for node in nodes:
        if node.get("nodes"):
            total += count_nodes(node["nodes"])
    return total
