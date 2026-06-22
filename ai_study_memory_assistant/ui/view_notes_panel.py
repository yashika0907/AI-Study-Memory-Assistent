import streamlit as st
from datetime import datetime
from core.embeddings import get_embedding

def render_view_notes_panel():
    """
    Renders Panel C: View Notes panel.
    """
    st.title("📚 Your Study Memory Bank")
    
    note_store = st.session_state.note_store
    faiss_store = st.session_state.faiss_store
    
    # Pre-calculate count stats
    total_notes = note_store.get_total_count()
    all_tags = note_store.get_all_tags()
    num_subjects = len(all_tags)
    
    st.markdown(f"You have **{total_notes}** notes saved across **{num_subjects}** subjects.")
    st.divider()

    # Handle delete confirmation modal at the top of the page if active
    if st.session_state.get("delete_confirm_id"):
        note_id = st.session_state.delete_confirm_id
        note_to_del = note_store.get_note_by_id(note_id)
        if note_to_del:
            with st.container(border=True):
                st.warning(f"⚠️ **Are you sure you want to delete this note?**")
                st.markdown(f"*\"{note_to_del['text'][:200]}...\"*")
                
                col_yes, col_no = st.columns(2)
                if col_yes.button("❌ Yes, Delete Note", type="primary", use_container_width=True):
                    with st.spinner("🔄 Rebuilding vector index..."):
                        # Delete from local JSON store
                        note_store.delete_note(note_id)
                        
                        # Rebuild FAISS index from remaining notes
                        remaining_notes = note_store.get_all_notes()
                        faiss_store.rebuild_index(remaining_notes, get_embedding)
                        
                        # Clear delete states and reload list
                        st.session_state.delete_confirm_id = None
                        st.session_state.notes = remaining_notes
                        
                        # Clear search results and AI answer if they contain the deleted note
                        st.session_state.search_results = None
                        st.session_state.ai_answer = None
                        
                    st.success("✅ Note deleted. Vector index rebuilt.")
                    st.rerun()
                    
                if col_no.button("Cancel", use_container_width=True):
                    st.session_state.delete_confirm_id = None
                    st.rerun()

    # Filter Row
    col_sel, col_text = st.columns(2)
    with col_sel:
        # Note: Options list is prepended with "All"
        view_filter = st.selectbox(
            "Filter by subject:", 
            options=["All"] + all_tags, 
            key="view_filter"
        )
    with col_text:
        text_filter = st.text_input(
            "Search notes text:", 
            placeholder="Search keywords...", 
            key="text_filter"
        )

    # Process notes filtering
    notes = note_store.get_all_notes()
    
    # Filter by sidebar tags if selected
    sidebar_tags = st.session_state.get("selected_sidebar_tags", [])
    if sidebar_tags:
        notes = [n for n in notes if n["tag"] in sidebar_tags]
        
    # Filter by main selectbox filter
    if view_filter != "All":
        notes = [n for n in notes if n["tag"] == view_filter]
        
    # Filter by keyword search
    if text_filter.strip():
        query_str = text_filter.strip().lower()
        notes = [n for n in notes if query_str in n["text"].lower() or query_str in n["tag"].lower()]

    if not notes:
        st.info("No notes found matching current filters.")
        return

    # Render notes grid (2-column layout)
    for i in range(0, len(notes), 2):
        col1, col2 = st.columns(2)
        
        # Left card in row
        with col1:
            render_note_card(notes[i])
            
        # Right card in row (if exists)
        if i + 1 < len(notes):
            with col2:
                render_note_card(notes[i+1])

    st.divider()

    # Educational "How This Works" panel
    with st.expander("🎓 How This Works", expanded=False):
        st.markdown(
            "### 📚 How the memory bank functions:\n"
            "1. **Notes display** reads flat metadata objects directly from `notes_store.json`.\n"
            "2. **Deleting a note** removes the vector from the list and sequentially resets `embedding_index` in the JSON file.\n"
            "3. **FAISS** index does not support dynamic index deletion for FlatL2, so the index is rebuilt from scratch from the remaining note embeddings."
        )

def render_note_card(note: dict):
    """Helper to render a note card container."""
    with st.container(border=True):
        # 1. Subject Tag Badge (styled using custom CSS look)
        tag = note["tag"]
        st.markdown(
            f'<span style="background-color: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; '
            f'padding: 3px 8px; border-radius: 12px; font-weight: 600; font-size: 0.8em; '
            f'margin-bottom: 10px; display: inline-block;">🏷️ {tag}</span>',
            unsafe_allow_html=True
        )
        
        # 2. Note Text (Truncated to 200 chars if longer, expandable)
        text = note["text"]
        if len(text) > 200:
            st.write(text[:200] + "...")
            with st.expander("Show full note text"):
                st.write(text)
        else:
            st.write(text)
            
        st.divider()
        
        # 3. Footer Metadata (Human readable timestamp + approximate token counts)
        try:
            dt = datetime.fromisoformat(note["timestamp"])
            formatted_time = dt.strftime("%b %d, %Y at %I:%M %p")
        except Exception:
            formatted_time = note["timestamp"]
            
        col_meta, col_del = st.columns([0.7, 0.3])
        with col_meta:
            st.caption(f"📅 {formatted_time}")
            st.caption(f"📊 ~{note['token_count']} tokens | FAISS index: {note.get('embedding_index', 0)}")
            
        with col_del:
            # Action: Trigger delete confirmation mode
            if st.button("🗑️ Delete", key=f"del_{note['id']}", use_container_width=True):
                st.session_state.delete_confirm_id = note["id"]
                st.rerun()
