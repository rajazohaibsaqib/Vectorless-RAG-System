"""
tree_search.py
--------------
Core PageIndex retrieval logic — the heart of Vectorless RAG.

HOW IT WORKS
------------
Traditional vector RAG:
    query → embed → cosine_similarity(all_chunks) → top-k chunks
    Problem: finds what is *similar*, not necessarily what is *relevant*.

PageIndex / Vectorless RAG:
    query + tree → LLM reasons over structure → returns exact node_ids
    Advantage: LLM understands document structure, context, and intent —
               like a human expert scanning a Table of Contents.

Key functions
-------------
  compress_tree()       – strip nodes down to titles/summaries to save tokens
  llm_tree_search()     – LLM picks relevant node IDs from the compressed tree
  find_nodes_by_ids()   – walk the tree and retrieve full node content
"""

import json
from openai import OpenAI
from config import DEFAULT_MODEL


def compress_tree(nodes: list) -> list:
    """
    Compress the full tree to a token-efficient representation for the LLM.

    Only the node_id, title, page, a short summary snippet (first 150 chars),
    and any child nodes are kept.  The full text is excluded — the LLM only
    needs structure to decide which nodes are relevant.

    Args:
        nodes: List of tree nodes (may be nested).

    Returns:
        Compressed list suitable for embedding in an LLM prompt.
    """
    out = []
    for node in nodes:
        # Prefer the LLM-generated 'summary' field (added when node_summary=True).
        # Fall back to the first 150 chars of raw 'text' only if summary is absent.
        summary = node.get("summary") or node.get("text", "")[:150]
        entry = {
            "node_id": node["node_id"],
            "title":   node["title"],
            "page":    node.get("page_index", "?"),
            "summary": summary,
        }
        if node.get("nodes"):
            entry["children"] = compress_tree(node["nodes"])
        out.append(entry)
    return out


def llm_tree_search(
    query: str,
    tree: list,
    openai_client: OpenAI,
    model: str = DEFAULT_MODEL,
) -> dict:
    """
    Send the query + compressed document tree to an LLM.
    The LLM reasons step-by-step over the tree structure and identifies
    which node IDs are most likely to contain the answer.

    This replaces cosine-similarity lookup entirely — no vectors needed.

    Args:
        query:          The user's question.
        tree:           Full tree returned by get_document_tree().
        openai_client:  Authenticated OpenAI client.
        model:          OpenAI model name (default: gpt-4o).

    Returns:
        Dict with two keys:
          "thinking"  – the LLM's step-by-step reasoning (useful for debugging)
          "node_list" – list of node_id strings the LLM selected
    """
    compressed_tree = compress_tree(tree)

    prompt = f"""You are given a query and a document's tree structure (like a Table of Contents).
Your task: identify which node IDs most likely contain the answer to the query.
Think step-by-step about which sections are relevant.

Query: {query}

Document Tree:
{json.dumps(compressed_tree, indent=2)}

Reply ONLY in this exact JSON format:
{{
  "thinking": "<your step-by-step reasoning>",
  "node_list": ["node_id1", "node_id2"]
}}"""

    response = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def find_nodes_by_ids(tree: list, target_ids: list) -> list:
    """
    Recursively walk the tree and collect all nodes whose node_id is in
    target_ids.  Returns the full node objects (including their text content).

    Args:
        tree:       Full tree returned by get_document_tree().
        target_ids: List of node_id strings to look up.

    Returns:
        List of matching node dicts (order matches the tree traversal order).
    """
    found = []
    for node in tree:
        if node["node_id"] in target_ids:
            found.append(node)
        if node.get("nodes"):
            found.extend(find_nodes_by_ids(node["nodes"], target_ids))
    return found
