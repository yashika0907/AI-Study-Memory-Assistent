# AI Study Memory Assistant 🧠

An AI-powered study assistant that remembers your notes using semantic search.

## What This Demonstrates
- *Tokens*: Text broken into tokens before embedding
- *Embeddings*: Notes converted to 768-dimensional vectors
- *Semantic Search*: Find notes by meaning, not just keywords  
- *Vector Similarity Search*: FAISS L2 distance comparison
- *Memory Retrieval*: Most relevant notes retrieved for your query
- *Context Injection*: Retrieved notes injected into Gemini's prompt

## Setup

1. Clone/download this project
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Get a Gemini API key from https://aistudio.google.com
4. Create `.env` file:
   ```env
   GEMINI_API_KEY=your_key_here
   ```
5. Run the app:
   ```bash
   # On Windows (if streamlit command is not found):
   py -m streamlit run app.py
   
   # Or standard:
   streamlit run app.py
   ```

## How It Works

1. **Save notes** → Gemini converts text to 768-dim vectors → stored in FAISS L2 Index
2. **Ask questions** → Gemini converts query to vector → FAISS finds similar notes
3. **Top K notes** injected into Gemini prompt → Gemini generates factually-grounded answer

## Tech Stack
- Streamlit (UI)
- Gemini (embeddings + generation)
- FAISS (vector search)
- JSON (storage)
