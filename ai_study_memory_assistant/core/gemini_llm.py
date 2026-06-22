import google.generativeai as genai
import os

LLM_MODEL = "gemini-1.5-flash"
FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-3.5-flash",
    "gemini-flash-latest",
    "gemini-pro-latest"
]

SYSTEM_PROMPT_TEMPLATE = """You are a helpful study assistant. The user has saved study notes, 
and you are given the most relevant notes retrieved from their personal knowledge base.

Retrieved Notes:
{context}

Based on these notes, answer the user's question clearly and helpfully. 
If the notes don't contain enough information, say so honestly.
Always reference which notes you used in your answer."""

def generate_answer(query: str, retrieved_notes: list[dict]) -> dict:
    """
    Generate an answer using Gemini LLM with retrieved notes as context.
    
    Steps:
    1. Format context: join retrieved note texts with numbering:
       "Note 1: [text]\nNote 2: [text]\n..."
    2. Build full prompt using SYSTEM_PROMPT_TEMPLATE.format(context=context)
    3. Add user query: f"User Question: {query}"
    4. Call genai.GenerativeModel(model_name).generate_content(full_prompt)
    5. Return dict
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {
            "answer": "Error: GEMINI_API_KEY environment variable is not set. Please set it in your .env file.",
            "prompt_used": "",
            "context_note_count": len(retrieved_notes),
            "model": LLM_MODEL
        }
        
    # Configure genai client
    genai.configure(api_key=api_key)
    
    # Step 1: Format context
    formatted_notes = []
    for i, note in enumerate(retrieved_notes):
        text = note.get("text", note.get("note", {}).get("text", ""))
        formatted_notes.append(f"Note {i+1}: {text}")
        
    context = "\n".join(formatted_notes)
    
    # Step 2: Build full prompt
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
    
    # Step 3: Add user query
    full_prompt = f"{system_prompt}\n\nUser Question: {query}"
    
    # Step 4: Call genai.GenerativeModel with fallbacks
    models_to_try = [LLM_MODEL] + FALLBACK_MODELS
    last_err = None
    
    for model_name in models_to_try:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(full_prompt)
            # Return result dict on success
            return {
                "answer": response.text,
                "prompt_used": full_prompt,
                "context_note_count": len(retrieved_notes),
                "model": model_name
            }
        except Exception as e:
            err_msg = str(e)
            last_err = e
            # Handle rate limits immediately
            if "429" in err_msg or "ResourceExhausted" in err_msg or "Quota exceeded" in err_msg:
                return {
                    "answer": "Error: API rate limit hit. Please wait 60 seconds.",
                    "prompt_used": "",
                    "context_note_count": len(retrieved_notes),
                    "model": model_name
                }
            # Continue trying other models for 404 or support errors
            continue
            
    # All models failed
    return {
        "answer": f"Error: All models failed. Last error: {last_err}",
        "prompt_used": "",
        "context_note_count": len(retrieved_notes),
        "model": LLM_MODEL
    }
