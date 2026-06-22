import google.generativeai as genai
import os

_WORKING_MODEL = None  # cached after first successful call

CANDIDATE_MODELS = [
    "models/embedding-001",
    "models/text-embedding-004",
    "models/text-embedding-preview-0409",
]

def _get_working_model() -> str:
    global _WORKING_MODEL
    if _WORKING_MODEL:
        return _WORKING_MODEL
        
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        genai.configure(api_key=api_key)
        
    # Try each candidate
    for model_name in CANDIDATE_MODELS:
        try:
            result = genai.embed_content(
                model=model_name,
                content="test"
            )
            if result and "embedding" in result:
                _WORKING_MODEL = model_name
                return _WORKING_MODEL
        except Exception:
            continue
            
    # Last resort: scan available models
    try:
        for m in genai.list_models():
            if "embedContent" in m.supported_generation_methods:
                _WORKING_MODEL = m.name
                return _WORKING_MODEL
    except Exception:
        pass
        
    raise RuntimeError(
        "No working Gemini embedding model found. "
        "Check your API key and that the Gemini API is enabled."
    )

def get_embedding(text: str) -> list:
    if not text or not text.strip():
        raise ValueError("Text cannot be empty")
    model = _get_working_model()
    try:
        result = genai.embed_content(
            model=model,
            content=text,
            task_type="retrieval_document"
        )
        return result["embedding"]
    except Exception as e:
        # Fallback: try without task_type if model doesn't support it
        try:
            result = genai.embed_content(model=model, content=text)
            return result["embedding"]
        except Exception as e2:
            raise RuntimeError(f"Gemini Embedding API call failed: {str(e2)}")

def get_query_embedding(query: str) -> list:
    if not query or not query.strip():
        raise ValueError("Query cannot be empty")
    model = _get_working_model()
    try:
        result = genai.embed_content(
            model=model,
            content=query,
            task_type="retrieval_query"
        )
        return result["embedding"]
    except Exception as e:
        # Fallback
        try:
            result = genai.embed_content(model=model, content=query)
            return result["embedding"]
        except Exception as e2:
            raise RuntimeError(f"Gemini Embedding API call failed: {str(e2)}")

def batch_get_embeddings(texts: list) -> list:
    return [get_embedding(text) for text in texts]

def get_available_embedding_models():
    """
    Helper function to list available embedding models.
    """
    try:
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
        models = []
        for m in genai.list_models():
            if "embedContent" in m.supported_generation_methods:
                models.append(m.name)
        return models
    except Exception as e:
        return []
