SYSTEM_PROMPT_TEMPLATE = """You are a helpful study assistant. The user has saved study notes, 
and you are given the most relevant notes retrieved from their personal knowledge base.

Retrieved Notes:
{context}

Based on these notes, answer the user's question clearly and helpfully. 
If the notes don't contain enough information, say so honestly.
Always reference which notes you used in your answer."""

def count_tokens_approx(text: str) -> int:
    """
    Approximate token count using word-based heuristic.
    Rule: tokens ≈ len(text.split()) * 1.3 (accounts for punctuation/subwords)
    Return as integer. This is approximate — NOT using tiktoken or sentencepiece.
    """
    if not text or not text.strip():
        return 0
    words = len(text.split())
    return int(round(words * 1.3))

def count_tokens_for_prompt(context_notes: list[str], query: str) -> dict:
    """
    Count tokens for the full prompt sent to Gemini.
    Returns:
    {
        "query_tokens": int,
        "context_tokens": int,
        "system_tokens": int,    # count of the system prompt template
        "total_tokens": int,
        "estimated_cost": "Free (Gemini free tier)"
    }
    """
    # Format context just like gemini_llm.py would
    context = "\n".join([f"Note {i+1}: {note}" for i, note in enumerate(context_notes)])
    
    query_tokens = count_tokens_approx(query)
    context_tokens = count_tokens_approx(context)
    system_tokens = count_tokens_approx(SYSTEM_PROMPT_TEMPLATE.replace("{context}", ""))
    total_tokens = query_tokens + context_tokens + system_tokens
    
    return {
        "query_tokens": query_tokens,
        "context_tokens": context_tokens,
        "system_tokens": system_tokens,
        "total_tokens": total_tokens,
        "estimated_cost": "Free (Gemini free tier)"
    }

def get_token_breakdown(text: str) -> dict:
    """
    Returns a visual breakdown for UI display:
    {
        "text": str,
        "char_count": int,
        "word_count": int,
        "approx_tokens": int,
        "embedding_dims": 768
    }
    """
    char_count = len(text) if text else 0
    word_count = len(text.split()) if text else 0
    approx_tokens = count_tokens_approx(text)
    
    return {
        "text": text if text else "",
        "char_count": char_count,
        "word_count": word_count,
        "approx_tokens": approx_tokens,
        "embedding_dims": 768
    }
