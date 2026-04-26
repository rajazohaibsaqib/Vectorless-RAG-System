"""
expert_rules.py
---------------
Expert-Guided Retrieval — the "killer feature" of PageIndex.

The Problem With Vector RAG Domain Knowledge
---------------------------------------------
With vector RAG, injecting domain expertise requires fine-tuning the embedding
model — expensive and time-consuming.

With PageIndex you just add routing RULES to the LLM prompt:
    "If the query mentions EBITDA → prioritise the MD&A section"
    "If the query is about risks  → check Part I, Item 1A"

This makes the system instantly adaptable to ANY domain (finance, legal,
medical, technical) without any model training or re-indexing.

Provided rule sets
------------------
  FINANCIAL_EXPERT_RULES  – for 10-K annual reports / financial documents
  TECHNICAL_EXPERT_RULES  – for technical / ML / engineering documentation

Key functions
-------------
  llm_tree_search_with_expert() – guided tree search using domain rules
  expert_rag()                  – full guided RAG pipeline
"""

import json
from openai import OpenAI
from tree_search import compress_tree, find_nodes_by_ids
from rag_pipeline import generate_answer
from config import DEFAULT_MODEL


# ── Predefined Expert Rule Sets ───────────────────────────────────────────────

FINANCIAL_EXPERT_RULES = """
Expert routing rules for financial documents (10-K filings, annual reports):
- EBITDA, profitability queries      → MD&A section (Management Discussion & Analysis)
- Liquidity, cash flow queries       → Cash Flow Statement + liquidity footnotes
- Risk factor queries                → Part I, Item 1A (Risk Factors)
- Revenue breakdown queries          → Segment reporting or Item 7
- Forward-looking / strategy queries → CEO letter, Outlook, or Strategy section
- Debt, credit, leverage queries     → Balance Sheet + debt footnotes
- Regulatory / compliance queries    → Legal Proceedings or regulatory filings
- Compensation / executive pay       → Proxy statement or Part III
"""

TECHNICAL_EXPERT_RULES = """
Expert routing rules for technical and ML/AI documentation:
- Architecture / model design queries    → sections covering model architecture, design choices
- Training / fine-tuning queries         → sections on training procedures, optimizers, loss
- Evaluation / benchmarks queries        → sections on metrics, benchmarks, evaluation strategy
- Deployment / inference queries         → sections on serving, quantization, latency
- Data / preprocessing queries           → sections on datasets, data preparation, pipelines
- Retrieval / RAG queries                → sections on retrieval methods, indexing, chunking
- Agents / tool-use queries              → sections on agent frameworks, tool calling, planning
- Security / safety queries              → sections on alignment, safety, guardrails
- Performance / optimization queries     → sections on profiling, efficiency, scaling
- Getting started / overview queries     → introduction, summary, or overview sections first

Cross-cutting rules:
- "compare X and Y"        → look for sections that discuss both topics or trade-offs
- "best practice"          → look for recommendation or tips sections
- "example" or "how to"   → look for tutorial, example, or walkthrough sections
"""


# ── Functions ─────────────────────────────────────────────────────────────────

def llm_tree_search_with_expert(
    query: str,
    tree: list,
    expert_rules: str,
    openai_client: OpenAI,
    model: str = DEFAULT_MODEL,
) -> dict:
    """
    Same as llm_tree_search() but with domain expert routing rules injected
    into the prompt.  The LLM uses those rules to guide its section selection.

    This is purely prompt engineering — no model training required.
    The same indexed tree works with any set of rules.

    Args:
        query:          The user's question.
        tree:           Full tree returned by get_document_tree().
        expert_rules:   Multi-line string of routing rules (see constants above).
        openai_client:  Authenticated OpenAI client.
        model:          OpenAI model name.

    Returns:
        Dict with "thinking" (reasoning referencing the rules) and "node_list".
    """
    compressed_tree = compress_tree(tree)

    prompt = f"""You are a domain expert analysing a document.
Find the node IDs most likely to contain the answer to the query.
Use the expert routing rules below to guide your reasoning — they encode
institutional knowledge about where specific topics live in this type of document.

Query: {query}

Document Tree:
{json.dumps(compressed_tree, indent=2)}

Expert Routing Rules (follow these carefully):
{expert_rules}

Reply ONLY in this JSON format:
{{
  "thinking": "<your reasoning, explicitly referencing the expert rules>",
  "node_list": ["node_id1", "node_id2"]
}}"""

    response = openai_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def expert_rag(
    query: str,
    tree: list,
    rules: str,
    openai_client: OpenAI,
    model: str = DEFAULT_MODEL,
) -> str:
    """
    Full expert-guided Vectorless RAG pipeline.

    Identical to vectorless_rag() except the retrieval step uses domain
    expert routing rules for more precise node selection.

    Args:
        query:          The user's question.
        tree:           Full tree returned by get_document_tree().
        rules:          Expert routing rules string (e.g. FINANCIAL_EXPERT_RULES).
        openai_client:  Authenticated OpenAI client.
        model:          OpenAI model name.

    Returns:
        A cited answer string.
    """
    result = llm_tree_search_with_expert(query, tree, rules, openai_client, model)
    nodes = find_nodes_by_ids(tree, result.get("node_list", []))
    return generate_answer(query, nodes, openai_client, model)
