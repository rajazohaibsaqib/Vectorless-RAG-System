"""
rag_pipeline.py
---------------
Full end-to-end Vectorless RAG pipeline.

Pipeline (3 steps)
------------------
  Step 1 — Tree Search   : LLM picks relevant node_ids from the document tree
  Step 2 — Node Retrieval: Fetch the actual section text for those node_ids
  Step 3 — Generation    : LLM writes a grounded answer with page citations

Why this beats vector RAG
--------------------------
  - Retrieved content has section titles + page numbers → fully traceable
  - LLM cites exactly WHICH section the answer comes from
  - No hallucination from irrelevant or mismatched chunks
  - Works out of the box on structured documents (reports, manuals, textbooks)
"""

from openai import OpenAI
from tree_search import llm_tree_search, find_nodes_by_ids
from config import DEFAULT_MODEL


def generate_answer(
    query: str,
    nodes: list,
    openai_client: OpenAI,
    model: str = DEFAULT_MODEL,
) -> str:
    """
    Generate a grounded, cited answer from the retrieved tree nodes.

    Each retrieved node is formatted as:
        [Section: '<title>' | Page <N>]
        <section text>

    The LLM is instructed to cite section title and page number for every
    claim it makes, ensuring full traceability back to the source document.

    Args:
        query:          The user's question.
        nodes:          List of tree nodes returned by find_nodes_by_ids().
        openai_client:  Authenticated OpenAI client.
        model:          OpenAI model name.

    Returns:
        A string answer with inline citations.
    """
    if not nodes:
        return "⚠️  No relevant sections found in the document for this query."

    # Build a readable context block from the retrieved nodes
    context_parts = []
    for node in nodes:
        context_parts.append(
            f"[Section: '{node['title']}' | Page {node.get('page_index', '?')}]\n"
            f"{node.get('text', 'Content not available.')}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are an expert document analyst.
Answer the question using ONLY the provided context.
For every claim you make, cite the section title and page number in parentheses.
Be concise and precise.

Question: {query}

Context:
{context}

Answer:"""

    response = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def vectorless_rag(
    query: str,
    tree: list,
    openai_client: OpenAI,
    model: str = DEFAULT_MODEL,
    verbose: bool = True,
) -> str:
    """
    Full end-to-end Vectorless RAG pipeline.

    Combines llm_tree_search → find_nodes_by_ids → generate_answer into
    a single callable.  With verbose=True it prints each intermediate step
    so you can observe the LLM's reasoning in real time.

    Args:
        query:          The user's question.
        tree:           Full tree returned by get_document_tree().
        openai_client:  Authenticated OpenAI client.
        model:          OpenAI model name (default: gpt-4o).
        verbose:        Print step-by-step progress (default: True).

    Returns:
        A cited answer string.
    """
    if verbose:
        print("=" * 55)
        print(f"🔍 Query: {query}")
        print("=" * 55)

    # ── Step 1: LLM Tree Search ───────────────────────────────────────────────
    search_result = llm_tree_search(query, tree, openai_client, model)
    node_ids: list = search_result.get("node_list", [])

    if verbose:
        reasoning_preview = search_result.get("thinking", "")[:250]
        print(f"\n🧠 Reasoning: {reasoning_preview}…")
        print(f"🎯 Retrieved node IDs: {node_ids}")

    # ── Step 2: Retrieve Nodes ────────────────────────────────────────────────
    nodes = find_nodes_by_ids(tree, node_ids)

    if verbose:
        print(f"📄 Sections found: {[n['title'] for n in nodes]}")

    # ── Step 3: Generate Answer ───────────────────────────────────────────────
    answer = generate_answer(query, nodes, openai_client, model)

    if verbose:
        print(f"\n📝 Answer:\n{answer}")

    return answer
