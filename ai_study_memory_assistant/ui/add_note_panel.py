import streamlit as st
import uuid
from core.token_counter import count_tokens_approx, get_token_breakdown
from core.embeddings import get_embedding

PREDEFINED_TAGS = [
    "Machine Learning", "Deep Learning", "Operating Systems", "Data Structures",
    "Algorithms", "Python", "Mathematics", "Database", "Networks", "Interview Prep",
    "General"
]

def render_add_note_panel():
    """
    Renders Panel A: Add Note panel with PDF extraction capability.
    """
    st.title("➕ Add a New Study Note")
    st.markdown("Save a concept, fact, or study note to your AI memory.")
    st.divider()

    # Retrieve stores
    note_store = st.session_state.note_store
    faiss_store = st.session_state.faiss_store

    # PDF Upload Section ABOVE the columns layout
    st.subheader("📄 Upload PDF (Optional)")
    uploaded_pdf = st.file_uploader(
        "Upload a PDF to extract text as a note",
        type=["pdf"],
        key="pdf_uploader",
        help="PDF text will be extracted and placed in the note field below"
    )
    
    if uploaded_pdf is not None:
        try:
            import pypdf
            pdf_reader = pypdf.PdfReader(uploaded_pdf)
            extracted_text = ""
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    extracted_text += page_text + "\n"
            
            extracted_text = extracted_text.strip()
            
            if not extracted_text:
                st.warning("⚠️ Could not extract text from this PDF. It may be scanned or image-based.")
            else:
                st.success(f"✅ Extracted {len(extracted_text)} characters from {len(pdf_reader.pages)} page(s).")
                
                # Show preview (first 500 chars)
                with st.expander("📖 Preview extracted text"):
                    st.text(extracted_text[:500] + ("..." if len(extracted_text) > 500 else ""))
                
                # IMPORTANT: If PDF text is long, chunk it
                MAX_NOTE_LENGTH = 2000
                if len(extracted_text) > MAX_NOTE_LENGTH:
                    st.info(f"ℹ️ PDF text is long ({len(extracted_text)} chars). "
                            f"It will be split into chunks of {MAX_NOTE_LENGTH} chars each.")
                    
                    # Create chunks
                    chunks = []
                    for i in range(0, len(extracted_text), MAX_NOTE_LENGTH):
                        chunk = extracted_text[i:i + MAX_NOTE_LENGTH].strip()
                        if chunk:
                            chunks.append(chunk)
                    
                    st.write(f"📦 This PDF will create *{len(chunks)} notes*.")
                    
                    # Store chunks in session state for saving
                    st.session_state.pdf_chunks = chunks
                    st.session_state.pdf_filename = uploaded_pdf.name
                    
                    # Tag selection specifically for chunks
                    pdf_tag_select = st.selectbox(
                        "🏷️ Subject Tag for PDF Chunks", 
                        options=PREDEFINED_TAGS + ["Custom..."], 
                        key="pdf_tag_select"
                    )
                    pdf_custom_tag = ""
                    if pdf_tag_select == "Custom...":
                        pdf_custom_tag = st.text_input("Enter custom tag for PDF chunks:", key="pdf_custom_tag")
                    
                    # Button to save all chunks
                    if st.button("💾 Save All PDF Chunks as Notes", type="primary"):
                        tag = pdf_custom_tag.strip() if pdf_tag_select == "Custom..." else pdf_tag_select
                        if not tag:
                            st.error("❌ Please enter or select a subject tag for PDF notes.")
                        else:
                            saved_count = 0
                            progress = st.progress(0)
                            for i, chunk in enumerate(chunks):
                                try:
                                    with st.spinner(f"Saving chunk {i+1}/{len(chunks)}..."):
                                        vector = get_embedding(chunk)
                                        token_count = count_tokens_approx(chunk)
                                        note_text = f"[PDF: {uploaded_pdf.name} | Part {i+1}/{len(chunks)}]\n{chunk}"
                                        
                                        temp_id = str(uuid.uuid4())
                                        embedding_index = faiss_store.add_embedding(temp_id, vector)
                                        note = note_store.add_note(
                                            text=note_text,
                                            tag=tag,
                                            token_count=token_count,
                                            embedding_index=embedding_index
                                        )
                                        # Update the note ID in FAISS mapping
                                        faiss_store.id_map[embedding_index] = note["id"]
                                        saved_count += 1
                                        progress.progress((i + 1) / len(chunks))
                                except Exception as e:
                                    st.error(f"Error saving chunk {i+1}: {str(e)}")
                            
                            faiss_store.save()
                            st.success(f"✅ Saved {saved_count} notes from PDF: {uploaded_pdf.name}")
                            st.session_state.notes = note_store.get_all_notes()
                            st.rerun()
                else:
                    # Short PDF — just fill the text area
                    st.session_state.note_input = extracted_text
                    st.info("✅ Text loaded into note field below. Review and click Save.")
        
        except ImportError:
            st.error("❌ pypdf not installed. Run: pip install pypdf")
        except Exception as e:
            st.error(f"❌ Error reading PDF: {str(e)}")

    st.divider()

    col1, col2 = st.columns([0.7, 0.3])

    with col1:
        # Note input text area
        note_text = st.text_area(
            "📝 Your Note", 
            placeholder="e.g., Transformer architecture uses multi-head self-attention to process sequences in parallel...", 
            height=200, 
            key="note_input"
        )

        # Subject tag selection
        tag_select = st.selectbox(
            "🏷️ Subject Tag", 
            options=PREDEFINED_TAGS + ["Custom..."], 
            key="tag_select"
        )

        # Show text input if custom tag is selected
        custom_tag = ""
        if tag_select == "Custom...":
            custom_tag = st.text_input("Enter custom tag:", key="custom_tag")

        # Save button
        save_btn = st.button("💾 Save Note to Memory", type="primary", use_container_width=True)

        if save_btn:
            # 1. Validation
            text_to_save = note_text.strip()
            if not text_to_save:
                st.error("❌ Please enter a note before saving.")
                return

            if len(text_to_save) > 2000:
                st.error("❌ Note is too long. Please keep under 2000 characters.")
                return

            # Determine the selected tag
            final_tag = custom_tag.strip() if tag_select == "Custom..." else tag_select
            if not final_tag:
                st.error("❌ Please select or enter a subject tag.")
                return

            # 2. Saving Flow
            with st.spinner("🔄 Generating embedding..."):
                try:
                    # Retrieve embedding vector
                    vector = get_embedding(text_to_save)
                    
                    # Calculate token count
                    token_count = count_tokens_approx(text_to_save)
                    
                    # Generate temporary ID for mapping consistency
                    temp_id = str(uuid.uuid4())
                    
                    # Add embedding to FAISS
                    emb_idx = faiss_store.add_embedding(temp_id, vector)
                    
                    # Add note to JSON
                    note = note_store.add_note(text_to_save, final_tag, token_count, emb_idx)
                    
                    # Correct FAISS id mapping with real ID
                    faiss_store.id_map[emb_idx] = note["id"]
                    faiss_store.save()
                    
                    # Update local state list
                    st.session_state.notes = note_store.get_all_notes()
                    
                    # Show Success
                    st.success(f"✅ Note saved! | Tokens: ~{token_count} | Embedding dims: {len(vector)}")
                    
                    # Clear inputs
                    st.session_state.note_input = ""
                    if "custom_tag" in st.session_state:
                        st.session_state.custom_tag = ""
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error saving note: {e}")

    # Right column: Token Inspector
    with col2:
        st.subheader("🔬 Token Inspector")
        
        # Real-time token inspector based on user input
        current_text = st.session_state.get("note_input", "")
        breakdown = get_token_breakdown(current_text)
        
        st.metric(label="Characters", value=breakdown["char_count"])
        st.metric(label="Words", value=breakdown["word_count"])
        st.metric(label="Estimated Tokens", value=breakdown["approx_tokens"])
        
        # Detect dimensions dynamically from embeddings if possible, or show default
        try:
            temp_model = embeddings._get_working_model() if 'embeddings' in globals() else None
        except Exception:
            temp_model = None
        st.metric(label="Embedding Dimensions", value=faiss_store.embedding_dim)
        
        st.info("ℹ️ Tokens are approximate. Actual count may vary slightly.")

    st.divider()

    # Educational "How This Works" panel
    with st.expander("🎓 How This Works", expanded=False):
        current_text = st.session_state.get("note_input", "")
        approx_tokens_display = count_tokens_approx(current_text) if current_text else "X"
        st.markdown(
            f"### 📦 What happens when you save a note:\n"
            f"1. **Your text** → tokenized → **~{approx_tokens_display} tokens**\n"
            f"2. **Tokens** → Gemini Embedding API → **{faiss_store.embedding_dim}-dimensional vector**\n"
            f"3. **Vector** stored in local FAISS L2 index (`data/faiss_index.bin`)\n"
            f"4. **Note text and metadata** stored locally in `data/notes_store.json`"
        )
