"""
chat_api.py
-----------
PageIndex Chat API — zero-LLM-setup document Q&A.

When to use this instead of vectorless_rag()
---------------------------------------------
  - You don't want to manage OpenAI API calls yourself
  - You want a quick conversational interface over your document
  - You are building a chat product and want PageIndex to handle the LLM

PageIndex provides its own hosted LLM — you only pass a question and
the doc_id.  No OPENAI_API_KEY required for these functions.

Supports both:
  - Single-turn  : stateless one-off questions
  - Multi-turn   : full conversation history for context-aware follow-ups
"""

from pageindex import PageIndexClient


def ask_document(
    question: str,
    doc_id: str,
    pi_client: PageIndexClient,
) -> str:
    """
    Ask a single stateless question about a document.

    No conversation history is maintained.  Each call is completely
    independent — useful for one-shot Q&A scripts.

    Args:
        question:   The question to ask.
        doc_id:     PageIndex document ID.
        pi_client:  Authenticated PageIndexClient instance.

    Returns:
        The assistant's answer as a plain string.
    """
    response = pi_client.chat_completions(
        messages=[{"role": "user", "content": question}],
        doc_id=doc_id,
    )
    return response["choices"][0]["message"]["content"]


def chat_with_doc(
    user_message: str,
    doc_id: str,
    pi_client: PageIndexClient,
    conversation_history: list | None = None,
) -> str:
    """
    Chat with a document while maintaining multi-turn context.

    Pass the *same* list as `conversation_history` across successive calls
    so the assistant can answer follow-up questions that reference earlier
    turns.  If you pass None, the call is stateless (same as ask_document).

    Args:
        user_message:           The user's current message.
        doc_id:                 PageIndex document ID.
        pi_client:              Authenticated PageIndexClient instance.
        conversation_history:   Mutable list of {"role", "content"} dicts.
                                Mutated in-place — both user and assistant
                                messages are appended automatically.

    Returns:
        The assistant's reply as a plain string.

    Example (multi-turn):
        history = []
        reply1 = chat_with_doc("What is this document about?", doc_id, pi, history)
        reply2 = chat_with_doc("Tell me more about chapter 3.", doc_id, pi, history)
    """
    if conversation_history is None:
        # Stateless single-turn call
        messages = [{"role": "user", "content": user_message}]
    else:
        conversation_history.append({"role": "user", "content": user_message})
        messages = conversation_history

    response = pi_client.chat_completions(
        messages=messages,
        doc_id=doc_id,
    )
    reply: str = response["choices"][0]["message"]["content"]

    if conversation_history is not None:
        conversation_history.append({"role": "assistant", "content": reply})

    return reply
