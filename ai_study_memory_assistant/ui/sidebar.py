import streamlit as st
from core.token_counter import count_tokens_approx
from core.embeddings import get_embedding

SAMPLE_NOTES = [
    {"tag": "Machine Learning", "text": "Transformer architecture uses multi-head self-attention to process sequences in parallel."},
    {"tag": "Machine Learning", "text": "Gradient descent minimizes loss by updating weights in the negative gradient direction."},
    {"tag": "Operating Systems", "text": "FCFS scheduling algorithm may cause convoy effect where short jobs wait behind long jobs."},
    {"tag": "Operating Systems", "text": "Deadlock requires four conditions: mutual exclusion, hold and wait, no preemption, circular wait."},
    {"tag": "Python", "text": "Python decorators use @syntax to modify or enhance function behavior without changing source code."},
    {"tag": "Python", "text": "List comprehensions are faster than for loops for creating lists: [x**2 for x in range(10)]."},
    {"tag": "Data Structures", "text": "Binary search tree maintains BST property: left < root < right for all nodes."},
    {"tag": "Algorithms", "text": "Dynamic programming solves problems by breaking them into overlapping subproblems and memoizing results."},
    {"tag": "Interview Prep", "text": "Explain your thought process out loud during coding interviews to show problem-solving approach."},
    {"tag": "Database", "text": "SQL JOIN combines rows from two tables based on related columns. INNER JOIN returns only matching rows."}
]

def render_sidebar():
    """
    Renders the sidebar navigation, statistics, and load sample data option.
    """
    st.sidebar.markdown("<h1 style='text-align: center;'>🧠 AI Study Memory</h1>", unsafe_allow_html=True)
    st.sidebar.markdown("<p style='text-align: center; color: #888888;'>Your Personal AI Study Assistant</p>", unsafe_allow_html=True)
    st.sidebar.divider()

    # Navigation Buttons
    st.sidebar.subheader("Navigation")
    
    col_add, col_search, col_view = st.sidebar.columns(3)
    
    # We use active_panel in session state to change views. Highlight active button if possible
    # Streamlit buttons have a primary key type
    if st.sidebar.button("➕ Add Note", use_container_width=True, type="primary" if st.session_state.active_panel == "add" else "secondary"):
        st.session_state.active_panel = "add"
        st.rerun()
        
    if st.sidebar.button("🔍 Search Notes", use_container_width=True, type="primary" if st.session_state.active_panel == "search" else "secondary"):
        st.session_state.active_panel = "search"
        st.rerun()
        
    if st.sidebar.button("📚 View All Notes", use_container_width=True, type="primary" if st.session_state.active_panel == "view" else "secondary"):
        st.session_state.active_panel = "view"
        st.rerun()

    st.sidebar.divider()

    # Memory Stats
    st.sidebar.subheader("📊 Memory Stats")
    note_store = st.session_state.note_store
    faiss_store = st.session_state.faiss_store
    
    total_notes = note_store.get_total_count()
    faiss_vectors = faiss_store.get_total_vectors()
    all_tags = note_store.get_all_tags()
    total_subjects = len(all_tags)
    
    st.sidebar.markdown(f"**Total Notes:** `{total_notes}`")
    st.sidebar.markdown(f"**FAISS Vectors:** `{faiss_vectors}`")
    st.sidebar.markdown(f"**Subjects:** `{total_subjects}`")

    # Load Sample Notes Button
    if total_notes == 0:
        st.sidebar.markdown("---")
        if st.sidebar.button("📥 Load Sample Notes", use_container_width=True):
            with st.sidebar.spinner("🔄 Generating embeddings & loading samples..."):
                try:
                    for sample in SAMPLE_NOTES:
                        text = sample["text"]
                        tag = sample["tag"]
                        
                        # Generate embedding
                        vector = get_embedding(text)
                        
                        # Count tokens
                        tokens = count_tokens_approx(text)
                        
                        # Temp note ID mapping to register first in FAISS, then save to JSON
                        import uuid
                        temp_id = str(uuid.uuid4())
                        
                        # Save embedding and get sequential position
                        emb_idx = faiss_store.add_embedding(temp_id, vector)
                        
                        # Create note in JSON store
                        note = note_store.add_note(text, tag, tokens, emb_idx)
                        
                        # Overwrite the temporary note ID in FAISS metadata mapping with the real note ID
                        faiss_store.id_map[emb_idx] = note["id"]
                    
                    faiss_store.save()
                    st.session_state.notes = note_store.get_all_notes()
                    st.sidebar.success("✅ Sample notes loaded!")
                    st.rerun()
                except Exception as e:
                    st.sidebar.error(f"❌ Load failed: {e}")

    st.sidebar.divider()

    # Subject Tag Filter
    st.sidebar.subheader("🏷️ Filter by Subject")
    # This filter is synchronized with a session state list, used in View All Notes
    selected_tags = st.sidebar.multiselect(
        "Select tags to view:",
        options=all_tags,
        default=st.session_state.get("selected_sidebar_tags", []),
        key="selected_sidebar_tags"
    )
    
    st.sidebar.divider()

    # About Drawer
    with st.sidebar.expander("🔬 About this App", expanded=False):
        st.markdown(
            "This app demonstrates core LLM retrieval & memory concepts:\n"
            "- **Tokens**: Splitting input into subunits estimated with word heuristics.\n"
            "- **Embeddings**: Converting text to vectors using Gemini.\n"
            "- **Semantic Search**: Mapping the meaning of a query to notes using FAISS.\n"
            "- **Vector Similarity Search**: Locating closest matches using L2 (Euclidean) distance.\n"
            "- **Context Injection**: Inserting retrieved notes into the prompt to generate factually-grounded answers."
        )

    # Debug Info Drawer
    with st.sidebar.expander("🔧 Debug Info", expanded=False):
        if st.button("🔍 Check Available Embedding Models"):
            try:
                from core.embeddings import get_available_embedding_models
                models = get_available_embedding_models()
                if models:
                    st.success("Available embedding models:")
                    for m in models:
                        st.code(m)
                else:
                    st.error("No embedding models found. Check your API key.")
            except Exception as e:
                st.error(f"Error: {str(e)}")
        
        if st.button("🧪 Test Embedding API"):
            try:
                from core.embeddings import get_embedding
                vec = get_embedding("test note")
                st.success(f"✅ Embedding API works! Vector dims: {len(vec)}")
            except Exception as e:
                st.error(f"❌ Embedding API failed: {str(e)}")

    # Footer
    st.sidebar.markdown(
        "<div style='text-align: center; color: #888888; font-size: 0.8rem; margin-top: 20px;'>"
        "Powered by Gemini + FAISS"
        "</div>",
        unsafe_allow_html=True
    )
