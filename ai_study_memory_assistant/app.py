import streamlit as st
import os
import google.generativeai as genai
from dotenv import load_dotenv

# 1. PAGE CONFIG
st.set_page_config(
    page_title="AI Study Memory Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load global custom CSS for premium design
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Custom styling for primary buttons */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 100%);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 4px 10px -1px rgba(79, 70, 229, 0.3);
}

div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #4338ca 0%, #2563eb 100%);
    transform: translateY(-1px);
    box-shadow: 0 6px 15px -1px rgba(79, 70, 229, 0.4);
}

/* Custom styling for secondary buttons */
div.stButton > button[kind="secondary"] {
    border-radius: 8px;
    font-weight: 500;
    transition: all 0.2s ease;
}

/* Info and Alert boxes customization */
div[data-testid="stNotification"] {
    border-radius: 10px;
    border-left: 5px solid #4f46e5;
}
</style>
""", unsafe_allow_html=True)

# 2. INITIALIZATION
# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("❌ `GEMINI_API_KEY` not found. Please create a `.env` file containing your API key.")
    st.info("💡 You can copy `.env.example` to `.env` and paste your key in it.")
    st.stop()

# Configure Generative AI
genai.configure(api_key=GEMINI_API_KEY)

# Import stores after configuring client to prevent initialization exceptions
from core.note_store import NoteStore
from core.faiss_store import FAISSStore

# Initialize Session State values
if "note_store" not in st.session_state:
    try:
        st.session_state.note_store = NoteStore()
    except Exception as e:
        st.error(f"❌ Failed to initialize local JSON store: {e}")
        st.stop()

if "faiss_store" not in st.session_state:
    try:
        st.session_state.faiss_store = FAISSStore()
    except Exception as e:
        st.error(f"❌ Failed to initialize local FAISS vector store: {e}")
        st.stop()

if "notes" not in st.session_state:
    st.session_state.notes = st.session_state.note_store.get_all_notes()

if "active_panel" not in st.session_state:
    st.session_state.active_panel = "add"

# Initialize other optional session state variables to prevent KeyErrors
if "search_results" not in st.session_state:
    st.session_state.search_results = None
if "ai_answer" not in st.session_state:
    st.session_state.ai_answer = None
if "token_stats" not in st.session_state:
    st.session_state.token_stats = None

# Import panels
from ui.sidebar import render_sidebar
from ui.add_note_panel import render_add_note_panel
from ui.search_panel import render_search_panel
from ui.view_notes_panel import render_view_notes_panel

# 3. SIDEBAR RENDERING
render_sidebar()

# 4. MAIN PANEL ROUTING
active_panel = st.session_state.active_panel

if active_panel == "add":
    render_add_note_panel()
elif active_panel == "search":
    render_search_panel()
elif active_panel == "view":
    render_view_notes_panel()
else:
    # Fallback default
    render_add_note_panel()
