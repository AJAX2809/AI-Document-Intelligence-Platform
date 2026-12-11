# AI Document Intelligence Platform

A NotebookLM-style Streamlit app for RAG-based Q&A, summaries, study notes,
quizzes, flashcards, knowledge graphs, presentations, translation, and
analytics over your uploaded documents — built entirely on **zero-cost tools**.

## Why these design choices (viva-ready notes)

- **Local embeddings (`sentence-transformers`, `all-MiniLM-L6-v2`) instead of
  Gemini embeddings** — keeps embedding (which happens on every chunk of every
  upload) completely off the Gemini free-tier quota, so that quota is
  reserved for actual generation calls (chat, summaries, quizzes, etc).
  Local embeddings are also free, fast on CPU, and work offline.
- **One ChromaDB collection with `doc_id` metadata**, not one collection per
  document — lets multi-document chat filter with a single `doc_id IN [...]`
  query instead of merging results from N separate collections.
- **Strict-JSON prompting + one retry** for quiz/flashcards/graph/presentation
  generation — LLMs occasionally wrap JSON in code fences or add a preamble
  despite instructions; one forceful retry with the bad output shown back to
  the model resolves the large majority of cases without infinite retry loops.
- **`st.spinner`/`st.progress` on every long-running action** — uploads,
  embedding, and any Gemini call are all visibly in-progress, never a silent
  freeze.
- **Page-level citations** — ingestion tags every extracted page/slide with a
  `[[PAGE n]]` marker; chunking preserves that as metadata; RAG answers cite
  `(Source: doc.pdf, p.3)` so answers are always traceable back to source.

## Project structure

```
project/
├── app.py                  # Streamlit entrypoint, sidebar nav, all pages
├── config.py                # env/secrets loading, paths, defaults
├── modules/
│   ├── ingestion.py          # Phase 1: PDF/DOCX/PPTX/TXT/image extraction + OCR fallback
│   ├── chunking.py           # Phase 2: recursive text splitting with page tagging
│   ├── embeddings.py         # Phase 2: local sentence-transformers embeddings
│   ├── vectorstore.py        # Phase 2: ChromaDB persistent client
│   ├── rag.py                 # Phase 3: retrieve + prompt + Gemini call
│   ├── summarizer.py          # Phase 4: 4 summary styles + study notes
│   ├── quiz.py                 # Phase 5: MCQ generation (strict JSON + retry)
│   ├── flashcards.py          # Phase 5: flashcard generation (strict JSON + retry)
│   ├── graph.py                # Phase 7: entity/relation extraction + graph rendering
│   ├── ppt_generator.py       # Phase 8: outline -> real .pptx via python-pptx
│   ├── exporter.py             # Phase 9: PDF/DOCX/TXT/MD export
│   ├── translator.py           # Phase 10: free Google Translate wrapper
│   └── analytics.py            # Phase 10: SQLite usage logging + dashboard data
├── data/
│   ├── uploads/               # saved uploaded files
│   ├── chroma_db/              # persistent vector store
│   └── usage_log.db            # SQLite usage log
├── .streamlit/config.toml      # theme (single accent color: #6C5CE7)
├── requirements.txt
└── .env.example
```

## Local setup

1. **Install Tesseract OCR** (required by `pytesseract`, not a pip package):
   - macOS: `brew install tesseract`
   - Ubuntu/Debian: `sudo apt-get install tesseract-ocr`
   - Windows: install from the [UB Mannheim build](https://github.com/UB-Mannheim/tesseract/wiki)

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Get a free Gemini API key** at https://aistudio.google.com/app/apikey

4. **Configure your key:**
   ```bash
   cp .env.example .env
   # edit .env and paste your key into GEMINI_API_KEY=
   ```

5. **Run the app:**
   ```bash
   streamlit run app.py
   ```

## Deploying to Streamlit Community Cloud

1. Push this project to a GitHub repository (the `.gitignore` already
   excludes `.env`, uploaded files, and the vector DB — don't commit secrets).
2. On [share.streamlit.io](https://share.streamlit.io), create a new app
   pointing at your repo, with `app.py` as the entrypoint.
3. In the app's **Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```
   `config.py` reads from `st.secrets` automatically when `.env` isn't present,
   so no code changes are needed between local and cloud environments.
4. **Note on Tesseract on Streamlit Cloud:** the cloud environment doesn't
   have Tesseract pre-installed. Add a `packages.txt` file (Streamlit Cloud's
   apt-package mechanism) containing:
   ```
   tesseract-ocr
   ```

## Recommended demo flow (matches the build phases)

1. **Upload Documents** — upload a PDF/DOCX/PPTX; watch chunk/embed progress.
2. **Chat (RAG)** — ask a question, expand "Sources" to see cited pages.
3. **Summarize & Notes** — generate a summary style, then study notes;
   try translating either one.
4. **Quiz** / **Flashcards** — generate and take a quiz; flip through flashcards.
5. **Knowledge Graph** — visualize entities as a network graph or mind map.
6. **Presentation** — generate and download a real `.pptx`.
7. **Analytics** — see usage metrics and charts update live as you use the app.

## Known limitations (intentional, given the zero-cost constraint)

- Gemini's free tier has rate limits (requests/minute and /day) — heavy quiz/
  flashcard/graph generation in quick succession may hit them.
- Free `deep-translator` (Google Translate web endpoint) has an unofficial
  ~5000-char-per-request limit; `translator.py` chunks long text to work
  around this, but very large documents will make several translation calls.
- OCR quality depends on scan clarity; heavily skewed/low-res scans may
  extract poorly.
