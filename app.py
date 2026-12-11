"""
app.py
------
AI Document Intelligence Platform — main Streamlit entrypoint.

WHY a single-file router instead of Streamlit's native multipage `pages/`
folder: session state (uploaded docs, chat history, generated artifacts)
needs to be shared seamlessly across every page, and streamlit-option-menu
gives us a custom-styled sidebar nav (matching our single accent color)
that native multipage nav doesn't support out of the box.
"""

import os
import uuid
from datetime import datetime

import streamlit as st
from streamlit_option_menu import option_menu

from config import ACCENT_COLOR, UPLOADS_DIR, SUPPORTED_LANGUAGES

# WHY no top-level `from modules import ...` here: this file used to import
# every module (ingestion, embeddings, quiz, graph, ppt_generator, etc.) up
# front, which meant opening ANY page — even Analytics — paid the cost of
# loading every heavy dependency in the project, including torch via
# sentence-transformers. Each page below now imports only the modules it
# actually uses, right where it uses them. `exporter` and `analytics` are
# used on nearly every page, so those two stay cheap enough to keep handy.
from modules import exporter, analytics

st.set_page_config(
    page_title="AI Based PDF Summarization & Document Intelligence",
    page_icon="📚",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom CSS: dark glassmorphism theme to complement the WebGL tunnel
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* ---- Google Fonts ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ---- Global typography ---- */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* ---- Main content area: semi-transparent so tunnel shows through ---- */
.stApp {
    background: transparent !important;
}
.stApp > header {
    background: rgba(13, 11, 26, 0.6) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
}
section[data-testid="stMainBlockContainer"] {
    background: transparent !important;
}
.block-container {
    background: transparent !important;
    padding-top: 2rem !important;
}

/* ---- CRITICAL: restore scrolling on Streamlit's main viewport ----
   The tunnel background iframe script may set overflow:visible on
   ancestor elements. These rules re-assert scrollability. ---- */
[data-testid="stAppViewContainer"],
[data-testid="stMainBlockContainer"],
section.main,
.stApp {
    overflow-y: auto !important;
    overflow-x: hidden !important;
}
[data-testid="stAppViewContainer"] > section.main {
    overflow-y: auto !important;
}

/* ---- Sidebar glassmorphism ---- */
section[data-testid="stSidebar"] {
    background: rgba(13, 11, 26, 0.75) !important;
    backdrop-filter: blur(20px) saturate(1.4) !important;
    -webkit-backdrop-filter: blur(20px) saturate(1.4) !important;
    border-right: 1px solid rgba(168, 85, 247, 0.15) !important;
}
section[data-testid="stSidebar"] > div {
    background: transparent !important;
}

/* ---- Cards / expanders: frosted glass ---- */
div[data-testid="stExpander"] {
    background: rgba(26, 23, 48, 0.65) !important;
    backdrop-filter: blur(10px) !important;
    -webkit-backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(168, 85, 247, 0.12) !important;
    border-radius: 12px !important;
    transition: border-color 0.3s ease, box-shadow 0.3s ease !important;
}
div[data-testid="stExpander"]:hover {
    border-color: rgba(168, 85, 247, 0.35) !important;
    box-shadow: 0 0 20px rgba(168, 85, 247, 0.08) !important;
}
div[data-testid="stExpander"] summary {
    color: #E8E4F0 !important;
}

/* ---- Metrics: frosted glass cards ---- */
div[data-testid="stMetric"] {
    background: rgba(26, 23, 48, 0.6) !important;
    backdrop-filter: blur(10px) !important;
    -webkit-backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(168, 85, 247, 0.12) !important;
    border-radius: 12px !important;
    padding: 1rem 1.25rem !important;
    transition: transform 0.2s ease, box-shadow 0.3s ease !important;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(168, 85, 247, 0.12) !important;
}
div[data-testid="stMetric"] label {
    color: rgba(232, 228, 240, 0.7) !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.06em !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #A855F7 !important;
    font-weight: 700 !important;
}

/* ---- Buttons: accent glow ---- */
.stButton > button {
    background: linear-gradient(135deg, #A855F7 0%, #7C3AED 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.25rem !important;
    transition: transform 0.15s ease, box-shadow 0.25s ease !important;
    letter-spacing: 0.02em !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 18px rgba(168, 85, 247, 0.35) !important;
}
.stButton > button:active {
    transform: translateY(0px) !important;
}

/* ---- Download buttons ---- */
.stDownloadButton > button {
    background: rgba(168, 85, 247, 0.12) !important;
    color: #A855F7 !important;
    border: 1px solid rgba(168, 85, 247, 0.3) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: background 0.2s ease, border-color 0.2s ease !important;
}
.stDownloadButton > button:hover {
    background: rgba(168, 85, 247, 0.22) !important;
    border-color: rgba(168, 85, 247, 0.5) !important;
}

/* ---- File uploader: frosted ---- */
div[data-testid="stFileUploader"] {
    background: rgba(26, 23, 48, 0.5) !important;
    backdrop-filter: blur(8px) !important;
    border: 1px dashed rgba(168, 85, 247, 0.25) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    transition: border-color 0.3s ease !important;
}
div[data-testid="stFileUploader"]:hover {
    border-color: rgba(168, 85, 247, 0.5) !important;
}

/* ---- Selectbox / multiselect ---- */
div[data-baseweb="select"] {
    background: rgba(26, 23, 48, 0.6) !important;
    border-radius: 8px !important;
}
div[data-baseweb="select"] > div {
    background: transparent !important;
    border-color: rgba(168, 85, 247, 0.2) !important;
}

/* ---- Chat messages ---- */
div[data-testid="stChatMessage"] {
    background: rgba(26, 23, 48, 0.55) !important;
    backdrop-filter: blur(8px) !important;
    border: 1px solid rgba(168, 85, 247, 0.1) !important;
    border-radius: 12px !important;
}

/* ---- Chat input ---- */
div[data-testid="stChatInput"] {
    background: rgba(26, 23, 48, 0.6) !important;
    border-color: rgba(168, 85, 247, 0.2) !important;
    border-radius: 12px !important;
}

/* ---- Tabs ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px !important;
}
.stTabs [data-baseweb="tab"] {
    background: rgba(26, 23, 48, 0.4) !important;
    border-radius: 8px 8px 0 0 !important;
    border: 1px solid rgba(168, 85, 247, 0.1) !important;
    border-bottom: none !important;
    color: rgba(232, 228, 240, 0.6) !important;
    transition: color 0.2s ease, background 0.2s ease !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(168, 85, 247, 0.15) !important;
    color: #A855F7 !important;
    border-color: rgba(168, 85, 247, 0.3) !important;
}

/* ---- Slider ---- */
div[data-testid="stSlider"] [role="slider"] {
    background: #A855F7 !important;
    box-shadow: 0 0 8px rgba(168, 85, 247, 0.4) !important;
}

/* ---- Success / Info / Warning / Error alerts ---- */
div[data-testid="stAlert"] {
    background: rgba(26, 23, 48, 0.5) !important;
    backdrop-filter: blur(6px) !important;
    border-radius: 8px !important;
}

/* ---- Forms ---- */
div[data-testid="stForm"] {
    background: rgba(26, 23, 48, 0.45) !important;
    backdrop-filter: blur(8px) !important;
    border: 1px solid rgba(168, 85, 247, 0.12) !important;
    border-radius: 12px !important;
    padding: 1.5rem !important;
}

/* ---- Progress bar ---- */
div[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, #A855F7, #7C3AED) !important;
}

/* ---- Dividers ---- */
hr {
    border-color: rgba(168, 85, 247, 0.12) !important;
}

/* ---- Plotly chart backgrounds transparent ---- */
.js-plotly-plot .plotly .main-svg {
    background: transparent !important;
}

/* ---- Titles & headings glow ---- */
h1 {
    background: linear-gradient(135deg, #E8E4F0 0%, #A855F7 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
    font-weight: 700 !important;
}

/* ---- Scrollbar ---- */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: rgba(13, 11, 26, 0.4);
}
::-webkit-scrollbar-thumb {
    background: rgba(168, 85, 247, 0.3);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(168, 85, 247, 0.5);
}

/* ---- Smooth entrance animation ---- */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}
.element-container, div[data-testid="stExpander"],
div[data-testid="stMetric"], div[data-testid="stChatMessage"] {
    animation: fadeInUp 0.4s ease-out both !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "documents" not in st.session_state:
    st.session_state.documents = {}  # doc_id -> {name, size, upload_time, file_type, num_pages, raw_text}
if "messages" not in st.session_state:
    st.session_state.messages = []  # chat history: {role, content, sources?}
if "quiz_data" not in st.session_state:
    st.session_state.quiz_data = None
if "flashcard_data" not in st.session_state:
    st.session_state.flashcard_data = None
if "study_notes" not in st.session_state:
    st.session_state.study_notes = None
if "last_summary" not in st.session_state:
    st.session_state.last_summary = None
if "graph_triples" not in st.session_state:
    st.session_state.graph_triples = None
if "ppt_path" not in st.session_state:
    st.session_state.ppt_path = None


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"<h2 style='color:{ACCENT_COLOR};'>📚 AI Based PDF Summarization & Document Intelligence</h2>",
        unsafe_allow_html=True,
    )
    page = option_menu(
        menu_title=None,
        options=[
            "Upload Documents",
            "Chat (RAG)",
            "Summarize & Notes",
            "Quiz",
            "Flashcards",
            "Knowledge Graph",
            "Presentation",
            "Analytics",
        ],
        icons=[
            "cloud-upload", "chat-dots", "journal-text", "question-circle",
            "card-text", "diagram-3", "file-slides", "bar-chart-line",
        ],
        default_index=0,
        styles={
            "container": {"padding": "0", "background-color": "transparent"},
            "icon": {"color": ACCENT_COLOR, "font-size": "16px"},
            "nav-link": {"font-size": "14px", "text-align": "left", "margin": "2px"},
            "nav-link-selected": {"background-color": ACCENT_COLOR},
        },
    )

    st.divider()
    doc_count = len(st.session_state.documents)
    st.caption(f"{doc_count} document(s) loaded")


# ---------------------------------------------------------------------------
# Helper: document selector used on multiple pages (Phase 6 multi-doc)
# ---------------------------------------------------------------------------
def document_multiselect(key: str, label: str = "Select document(s)"):
    if not st.session_state.documents:
        st.info("Upload at least one document first, on the 'Upload Documents' page.")
        return []
    options = {doc_id: d["name"] for doc_id, d in st.session_state.documents.items()}
    selected_names = st.multiselect(
        label,
        options=list(options.values()),
        default=list(options.values()),
        key=key,
    )
    return [doc_id for doc_id, name in options.items() if name in selected_names]


def combined_text_for_docs(doc_ids: list[str]) -> str:
    """Concatenate raw_text for the given doc_ids (used by summarizer/quiz/etc,
    which operate on whole-document text rather than retrieved chunks)."""
    return "\n\n".join(
        st.session_state.documents[d]["raw_text"] for d in doc_ids if d in st.session_state.documents
    )


def export_buttons(content: str, basename: str, title: str | None = None, key_prefix: str = ""):
    """Contextual export row — placed directly under generated content on
    each page, per the spec (not one catch-all export page)."""
    cols = st.columns(4)
    formats = [("TXT", "txt"), ("Markdown", "md"), ("DOCX", "docx"), ("PDF", "pdf")]
    for col, (label, fmt) in zip(cols, formats):
        with col:
            if st.button(f"Export {label}", key=f"{key_prefix}_{fmt}"):
                with st.spinner(f"Building {label} file..."):
                    path = exporter.export_content(content, fmt, basename=basename, title=title)
                    analytics.log_action("export_used")
                with open(path, "rb") as f:
                    st.download_button(
                        f"Download {label}",
                        data=f.read(),
                        file_name=os.path.basename(path),
                        key=f"{key_prefix}_{fmt}_dl",
                    )


# ---------------------------------------------------------------------------
# PAGE: Upload Documents  (Phase 1 + 2)
# ---------------------------------------------------------------------------
if page == "Upload Documents":
    from modules import ingestion, chunking, embeddings, vectorstore

    st.title("📤 Upload Documents")
    st.caption("PDF, DOCX, PPTX, TXT, or images (scanned pages are auto-OCR'd).")

    uploaded_files = st.file_uploader(
        "Drop files here",
        type=["pdf", "docx", "pptx", "txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        for uf in uploaded_files:
            # Skip re-processing files already ingested this session (matched by name+size).
            already_loaded = any(
                d["name"] == uf.name and d["size"] == uf.size
                for d in st.session_state.documents.values()
            )
            if already_loaded:
                continue

            doc_id = str(uuid.uuid4())
            save_path = os.path.join(UPLOADS_DIR, f"{doc_id}_{uf.name}")
            with open(save_path, "wb") as f:
                f.write(uf.getbuffer())

            with st.spinner(f"Extracting text from {uf.name}..."):
                try:
                    extracted = ingestion.extract_document(save_path)
                except Exception as e:
                    st.error(f"Failed to extract {uf.name}: {e}")
                    continue

            file_type = os.path.splitext(uf.name)[1].lower().lstrip(".")

            st.session_state.documents[doc_id] = {
                "doc_id": doc_id,
                "name": uf.name,
                "size": uf.size,
                "upload_time": datetime.utcnow().isoformat(),
                "file_type": file_type,
                "num_pages": extracted["num_pages"],
                "raw_text": extracted["text"],
                "used_ocr": extracted["used_ocr"],
            }

            # Phase 2 pipeline: chunk -> embed -> store, with a visible progress bar.
            progress = st.progress(0, text=f"Chunking {uf.name}...")
            chunks = chunking.chunk_text(extracted["text"])
            progress.progress(40, text=f"Embedding {len(chunks)} chunks...")
            chunk_embeddings = embeddings.embed([c["text"] for c in chunks])
            progress.progress(80, text="Storing in vector database...")
            vectorstore.add_document(
                doc_id,
                chunks,
                chunk_embeddings,
                metadata={"doc_name": uf.name, "file_type": file_type},
            )
            progress.progress(100, text="Done.")

            analytics.log_action("document_upload", doc_id=doc_id)
            st.success(
                f"✅ {uf.name} — {extracted['num_pages']} page(s), "
                f"{len(chunks)} chunks indexed"
                + (" (OCR used)" if extracted["used_ocr"] else "")
            )

    st.divider()
    st.subheader("Loaded documents")
    if not st.session_state.documents:
        st.info("No documents uploaded yet.")
    else:
        for doc_id, d in st.session_state.documents.items():
            with st.expander(f"📄 {d['name']} ({d['num_pages']} pages)"):
                st.write(f"**Type:** {d['file_type'].upper()}  |  **Size:** {d['size']/1024:.1f} KB")
                st.write(f"**Uploaded:** {d['upload_time']}")
                if d.get("used_ocr"):
                    st.caption("⚠️ OCR was used for scanned page(s).")
                if st.button("🗑️ Remove", key=f"remove_{doc_id}"):
                    vectorstore.delete_document(doc_id)
                    del st.session_state.documents[doc_id]
                    st.rerun()


# ---------------------------------------------------------------------------
# PAGE: Chat (RAG)  (Phase 3 + Phase 6 multi-doc)
# ---------------------------------------------------------------------------
elif page == "Chat (RAG)":
    from modules import rag

    st.title("💬 Chat with your documents")

    selected_doc_ids = document_multiselect("chat_doc_select", "Chat across these document(s)")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 Sources"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['doc_name']}** — page {s['page']}")
                        st.caption(s["text"][:300] + ("..." if len(s["text"]) > 300 else ""))

    user_query = st.chat_input("Ask a question about your document(s)...")
    if user_query:
        if not selected_doc_ids:
            st.warning("Select at least one document above before asking a question.")
        else:
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving relevant context and thinking..."):
                    result = rag.answer_question(user_query, doc_ids=selected_doc_ids)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("📎 Sources"):
                        for s in result["sources"]:
                            st.markdown(f"**{s['doc_name']}** — page {s['page']}")
                            st.caption(s["text"][:300] + ("..." if len(s["text"]) > 300 else ""))

            st.session_state.messages.append(
                {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
            )
            analytics.log_action("question_asked")

    if st.session_state.messages:
        st.divider()
        st.caption("Export this conversation:")
        cols = st.columns(4)
        formats = [("TXT", "txt"), ("Markdown", "md"), ("DOCX", "docx"), ("PDF", "pdf")]
        for col, (label, fmt) in zip(cols, formats):
            with col:
                if st.button(f"Export {label}", key=f"chat_export_{fmt}"):
                    with st.spinner(f"Building {label} file..."):
                        path = exporter.export_chat_history(st.session_state.messages, fmt=fmt)
                        analytics.log_action("export_used")
                    with open(path, "rb") as f:
                        st.download_button(
                            f"Download {label}", data=f.read(),
                            file_name=os.path.basename(path), key=f"chat_export_{fmt}_dl",
                        )


# ---------------------------------------------------------------------------
# PAGE: Summarize & Notes  (Phase 4 + Phase 10 translation)
# ---------------------------------------------------------------------------
elif page == "Summarize & Notes":
    from modules import summarizer, translator

    st.title("📝 Summarize & Study Notes")

    selected_doc_ids = document_multiselect("summary_doc_select")
    if selected_doc_ids:
        text = combined_text_for_docs(selected_doc_ids)

        tab1, tab2 = st.tabs(["Summary", "Study Notes"])

        with tab1:
            style = st.selectbox(
                "Summary style", ["short", "detailed", "bullet", "executive"], key="summary_style"
            )
            if st.button("Generate Summary"):
                with st.spinner("Generating summary..."):
                    result = summarizer.summarize(text, style=style)
                st.session_state.last_summary = result["summary"]
                if result["truncated"]:
                    st.caption("⚠️ Document was long — summary is based on the first portion.")
                analytics.log_action("summary_generated")

            if st.session_state.last_summary:
                st.markdown(st.session_state.last_summary)

                lang = st.selectbox("Translate to", list(SUPPORTED_LANGUAGES.keys()), key="summary_lang")
                if lang != "English" and st.button("Translate Summary"):
                    with st.spinner(f"Translating to {lang}..."):
                        translated = translator.translate_text(st.session_state.last_summary, lang)
                    st.markdown(translated)
                    analytics.log_action("translation_used")

                st.divider()
                export_buttons(st.session_state.last_summary, "summary", title="Summary", key_prefix="summary")

        with tab2:
            if st.button("Generate Study Notes"):
                with st.spinner("Generating structured study notes..."):
                    result = summarizer.generate_study_notes(text)
                st.session_state.study_notes = result["notes"]
                if result["truncated"]:
                    st.caption("⚠️ Document was long — notes are based on the first portion.")
                analytics.log_action("study_notes_generated")

            if st.session_state.study_notes:
                st.markdown(st.session_state.study_notes)

                lang = st.selectbox("Translate to", list(SUPPORTED_LANGUAGES.keys()), key="notes_lang")
                if lang != "English" and st.button("Translate Notes"):
                    with st.spinner(f"Translating to {lang}..."):
                        translated = translator.translate_text(st.session_state.study_notes, lang)
                    st.markdown(translated)
                    analytics.log_action("translation_used")

                st.divider()
                export_buttons(st.session_state.study_notes, "study_notes", title="Study Notes", key_prefix="notes")


# ---------------------------------------------------------------------------
# PAGE: Quiz  (Phase 5)
# ---------------------------------------------------------------------------
elif page == "Quiz":
    from modules import quiz

    st.title("❓ Quiz")

    selected_doc_ids = document_multiselect("quiz_doc_select")
    if selected_doc_ids:
        num_q = st.slider("Number of questions", 3, 10, 5)
        if st.button("Generate Quiz"):
            text = combined_text_for_docs(selected_doc_ids)
            with st.spinner("Generating quiz questions..."):
                try:
                    st.session_state.quiz_data = quiz.generate_quiz(text, num_questions=num_q)
                    analytics.log_action("quiz_generated")
                except ValueError as e:
                    st.error(str(e))
                    st.session_state.quiz_data = None

        if st.session_state.quiz_data:
            with st.form("quiz_form"):
                answers = {}
                for i, q in enumerate(st.session_state.quiz_data):
                    st.markdown(f"**{i+1}. {q['question']}**")
                    answers[i] = st.radio(
                        "Select one:", q["options"], key=f"quiz_q_{i}", label_visibility="collapsed"
                    )
                submitted = st.form_submit_button("Submit Quiz")

            if submitted:
                result = quiz.score_attempt(st.session_state.quiz_data, answers)
                st.success(f"Score: {result['score']} / {result['total']}")
                for d in result["details"]:
                    icon = "✅" if d["correct"] else "❌"
                    st.markdown(f"{icon} **{d['question']}**")
                    if not d["correct"]:
                        st.caption(f"You chose: {d['selected']} — Correct: {d['correct_answer']}")


# ---------------------------------------------------------------------------
# PAGE: Flashcards  (Phase 5)
# ---------------------------------------------------------------------------
elif page == "Flashcards":
    from modules import flashcards

    st.title("🃏 Flashcards")

    selected_doc_ids = document_multiselect("fc_doc_select")
    if selected_doc_ids:
        num_cards = st.slider("Number of flashcards", 5, 20, 10)
        if st.button("Generate Flashcards"):
            text = combined_text_for_docs(selected_doc_ids)
            with st.spinner("Generating flashcards..."):
                try:
                    st.session_state.flashcard_data = flashcards.generate_flashcards(text, num_cards=num_cards)
                    analytics.log_action("flashcards_generated")
                except ValueError as e:
                    st.error(str(e))
                    st.session_state.flashcard_data = None

        if st.session_state.flashcard_data:
            cols = st.columns(2)
            for i, card in enumerate(st.session_state.flashcard_data):
                with cols[i % 2]:
                    with st.expander(f"🔹 {card['front']}"):
                        st.write(card["back"])

            st.divider()
            all_cards_text = "\n\n".join(f"Q: {c['front']}\nA: {c['back']}" for c in st.session_state.flashcard_data)
            export_buttons(all_cards_text, "flashcards", title="Flashcards", key_prefix="fc")


# ---------------------------------------------------------------------------
# PAGE: Knowledge Graph  (Phase 7)
# ---------------------------------------------------------------------------
elif page == "Knowledge Graph":
    from modules import graph

    st.title("🕸️ Knowledge Graph & Mind Map")

    selected_doc_ids = document_multiselect("graph_doc_select")
    if selected_doc_ids:
        if st.button("Generate Graph"):
            text = combined_text_for_docs(selected_doc_ids)
            with st.spinner("Extracting entities and relationships..."):
                try:
                    st.session_state.graph_triples = graph.extract_triples(text)
                    analytics.log_action("knowledge_graph_generated")
                except Exception as e:
                    st.error(f"Could not extract graph: {e}")
                    st.session_state.graph_triples = None

        triples = st.session_state.get("graph_triples")
        if triples:
            from streamlit_agraph import agraph, Config

            view = st.radio("View", ["Network Graph", "Mind Map"], horizontal=True)
            mode = "network" if view == "Network Graph" else "mindmap"
            nodes, edges = graph.to_agraph_elements(triples, mode=mode)

            agraph_config = Config(
                width=900,
                height=550,
                directed=True,
                physics=True,
                hierarchical=(mode == "mindmap"),
            )
            clicked_node = agraph(nodes=nodes, edges=edges, config=agraph_config)
            if clicked_node:
                st.info(f"Selected node: **{clicked_node}**")
                related = [t for t in triples if t["source"] == clicked_node or t["target"] == clicked_node]
                for t in related:
                    st.caption(f"{t['source']} — {t['relation']} → {t['target']}")


# ---------------------------------------------------------------------------
# PAGE: Presentation  (Phase 8)
# ---------------------------------------------------------------------------
elif page == "Presentation":
    from modules import ppt_generator

    st.title("🖥️ Presentation Generator")

    selected_doc_ids = document_multiselect("ppt_doc_select")
    if selected_doc_ids:
        num_slides = st.slider("Number of content slides", 3, 15, 6)
        if st.button("Generate Presentation"):
            text = combined_text_for_docs(selected_doc_ids)
            with st.spinner("Drafting outline and building slides..."):
                try:
                    ppt_path = ppt_generator.generate_presentation(text, num_slides=num_slides)
                    st.session_state.ppt_path = ppt_path
                    analytics.log_action("presentation_generated")
                except Exception as e:
                    st.error(f"Could not generate presentation: {e}")
                    st.session_state.ppt_path = None

        if st.session_state.get("ppt_path"):
            st.success("Presentation ready.")
            with open(st.session_state.ppt_path, "rb") as f:
                st.download_button(
                    "⬇️ Download .pptx",
                    data=f.read(),
                    file_name=os.path.basename(st.session_state.ppt_path),
                    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                )


# ---------------------------------------------------------------------------
# PAGE: Analytics  (Phase 10)
# ---------------------------------------------------------------------------
elif page == "Analytics":
    st.title("📊 Analytics Dashboard")

    metrics = analytics.get_summary_metrics()
    cols = st.columns(4)
    cols[0].metric("Documents Uploaded", metrics["documents_uploaded"])
    cols[1].metric("Questions Asked", metrics["questions_asked"])
    cols[2].metric("Summaries Generated", metrics["summaries_generated"])
    cols[3].metric("Quizzes Generated", metrics["quizzes_generated"])

    st.divider()

    import plotly.express as px

    activity_df = analytics.get_activity_over_time()
    if not activity_df.empty:
        fig1 = px.line(
            activity_df, x="date", y="count", markers=True,
            title="Activity Over Time", color_discrete_sequence=[ACCENT_COLOR],
        )
        st.plotly_chart(fig1, use_container_width=True)
    else:
        st.info("No activity logged yet — use the app to see analytics here.")

    feature_df = analytics.get_feature_usage()
    if not feature_df.empty:
        fig2 = px.bar(
            feature_df, x="action_type", y="count", title="Most-Used Features",
            color_discrete_sequence=[ACCENT_COLOR],
        )
        st.plotly_chart(fig2, use_container_width=True)