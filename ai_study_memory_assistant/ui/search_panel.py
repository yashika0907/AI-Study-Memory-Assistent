import streamlit as st
from core.embeddings import get_query_embedding
from core.gemini_llm import generate_answer
from core.token_counter import count_tokens_for_prompt

def render_search_panel():
    """
    Renders Panel B: Search Notes panel.
    """
    st.title("🔍 Search Your Study Memory")
    st.markdown("Ask anything. The AI will find your most relevant notes.")
    st.divider()

    note_store = st.session_state.note_store
    faiss_store = st.session_state.faiss_store

    # Search inputs
    query = st.text_input("💬 Ask your memory...", placeholder="e.g., What did I learn about transformers?", key="query_input")
    
    col_k, col_btn = st.columns([0.8, 0.2])
    with col_k:
        top_k = st.slider("Number of results (K):", min_value=1, max_value=10, value=3, key="top_k")
    
    with col_btn:
        # Pushing layout down slightly for alignment
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        search_btn = st.button("🔍 Search", type="primary", use_container_width=True)

    # Search Trigger
    if search_btn:
        # Validation 1: FAISS empty
        if faiss_store.get_total_vectors() == 0:
            st.error("❌ No notes saved yet. Add notes first before searching.")
            return

        # Validation 2: Query empty
        if not query.strip():
            st.error("❌ Please enter a question to search.")
            return

        with st.spinner("🧠 Thinking... generating query embedding and searching memory..."):
            try:
                # Get query vector (retrieval_query task_type)
                query_vector = get_query_embedding(query)
                
                # Perform FAISS search
                faiss_results = faiss_store.search(query_vector, top_k=top_k)
                
                if not faiss_results:
                    st.error("❌ No relevant notes found. Try a different query or add more notes.")
                    return
                
                # Build SearchResult list
                search_results = []
                retrieved_notes = []
                
                for rank, res in enumerate(faiss_results, 1):
                    note = note_store.get_note_by_id(res["note_id"])
                    if note:
                        search_results.append({
                            "note": note,
                            "similarity_score": res["similarity_score"],
                            "distance": res["distance"],
                            "rank": rank
                        })
                        retrieved_notes.append(note)
                
                if not search_results:
                    st.error("❌ No relevant notes found in local store.")
                    return
                
                st.session_state.search_results = search_results
                
                # Call LLM for summary / answer
                answer_dict = generate_answer(query, retrieved_notes)
                st.session_state.ai_answer = answer_dict
                
                # Update token statistics
                note_texts = [n["text"] for n in retrieved_notes]
                token_stats = count_tokens_for_prompt(note_texts, query)
                st.session_state.token_stats = token_stats
                
            except Exception as e:
                st.error(f"❌ Search error: {e}")

    # Results Display
    if st.session_state.get("search_results") and st.session_state.get("ai_answer"):
        col_left, col_right = st.columns([0.6, 0.4])
        
        with col_left:
            st.subheader("🤖 AI Answer")
            ai_ans = st.session_state.ai_answer
            
            if ai_ans["answer"].startswith("Error:"):
                st.error(ai_ans["answer"])
            else:
                st.info(ai_ans["answer"])
                
            # Token stats box
            t_stats = st.session_state.get("token_stats", {})
            if t_stats:
                with st.container(border=True):
                    st.markdown("**📊 Token Stats Breakdown**")
                    st.write(f"- **Query Tokens:** ~`{t_stats.get('query_tokens', 0)}`")
                    st.write(f"- **Context Tokens:** ~`{t_stats.get('context_tokens', 0)}`")
                    st.write(f"- **System Template Tokens:** ~`{t_stats.get('system_tokens', 0)}`")
                    st.write(f"- **Total Prompt Tokens:** ~`{t_stats.get('total_tokens', 0)}`")
                    st.write(f"- **Cost:** `{t_stats.get('estimated_cost', 'Free')}`")
        
        with col_right:
            k_val = len(st.session_state.search_results)
            st.subheader(f"📌 Retrieved Notes (Top {k_val})")
            
            for res in st.session_state.search_results:
                note = res["note"]
                score = res["similarity_score"]
                distance = res["distance"]
                rank = res["rank"]
                
                # Format rank badge
                if rank == 1:
                    badge = "🥇 #1"
                elif rank == 2:
                    badge = "🥈 #2"
                elif rank == 3:
                    badge = "🥉 #3"
                else:
                    badge = f"📎 #{rank}"
                
                with st.container(border=True):
                    st.markdown(f"### {badge}")
                    st.metric("Similarity Score", f"{score:.2%}")
                    st.write(note["text"])
                    st.markdown(f"**Tag:** `{note['tag']}`")
                    st.caption(f"L2 Distance: {distance:.4f}")

    st.divider()

    # Educational "How This Works" panel
    with st.expander("🎓 How This Works", expanded=False):
        st.markdown(
            "### 🔍 What happens when you search:\n"
            "1. **Your query** → Gemini Embedding API (`models/text-embedding-004`) → **768-dim query vector**\n"
            "2. **Query vector** compared to all stored note vectors using **L2 (Euclidean) distance**\n"
            "3. **Top K** most similar vectors retrieved (smallest distance = highest similarity score)\n"
            "4. **Retrieved note texts** are formatted and injected into the Gemini prompt as context\n"
            "5. **Gemini** (`gemini-1.5-flash`) generates a factually accurate, natural language answer based on that context"
        )
