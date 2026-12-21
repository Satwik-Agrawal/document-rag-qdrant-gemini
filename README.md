# Document RAG Pipeline (Qdrant + Gemini)

A lightweight, end-to-end Retrieval-Augmented Generation (RAG) pipeline in a Jupyter notebook (`rag.ipynb`). It converts local PDFs to Markdown, splits them into heading-aware token chunks, embeds them with `sentence-transformers/all-MiniLM-L6-v2`, indexes them in Qdrant, and answers questions strictly from the retrieved context using Google Gemini.

## Features

- **PDF to Markdown conversion** via `pymupdf4llm`, preserving headings and structure for cleaner splitting.
- **Markdown cleanup & heading-aware chunking**: strips trailing `References` sections, removes common OCR/PDF artifacts (separator lines and dot leaders), splits on Markdown headings, and creates overlapping token windows (`CHUNK_SIZE = 200`, `OVERLAP = 40`) using the embedding model's tokenizer. Filters out very short chunks (`<= 10` words).
- **Dense embeddings**: generates L2-normalized 384-dimensional vectors locally with `sentence-transformers/all-MiniLM-L6-v2` and saves them to `data/embeddings.npy`.
- **Vector search with Qdrant**: stores chunk vectors and metadata (`source`, `text`) in a Qdrant collection (`docs`) using cosine distance and retrieves the top-`k` chunks.
- **Grounded Q&A with Gemini**: prompts Gemini to answer *only* from retrieved context, cite the source filename, and respond `"I don't know based on the documents."` when the answer isn't present.
- **No hardcoded secrets**: prompts for the Gemini API key interactively at runtime via `getpass`.

## Project Structure

```text
.
├── rag.ipynb          # End-to-end RAG notebook (ingestion → indexing → retrieval → Q&A)
├── requirements.txt   # Direct Python dependencies
├── .env.example       # Template for environment variables / configuration
├── .gitignore         # Excludes venv, secrets, caches, and local data/
└── data/              # Local only (gitignored) — place your own PDFs in data/pdfs/
    ├── pdfs/          # Input PDF files
    ├── markdown/      # Converted Markdown files
    ├── chunks.json    # Generated text chunks
    └── embeddings.npy # Generated embedding matrix
```

> **Note:** Source documents, converted Markdown, chunks, and embeddings under `data/` are excluded via `.gitignore` so private or copyrighted PDFs are never committed accidentally.

## Prerequisites

- **Python 3.11+**
- **Qdrant** running locally on `http://localhost:6333` (e.g., via Docker)
- **Google Gemini API key**

## Installation & Setup

### 1. Clone the repository and create a virtual environment

**PowerShell (Windows):**
```powershell
git clone https://github.com/Satwik-Agrawal/document-rag-qdrant-gemini.git
cd document-rag-qdrant-gemini
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/Satwik-Agrawal/document-rag-qdrant-gemini.git
cd document-rag-qdrant-gemini
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` for local reference:

```bash
cp .env.example .env
```

Fill in `GEMINI_API_KEY` (and `QDRANT_URL` if different from `http://localhost:6333`).  
Currently, `rag.ipynb` prompts for the Gemini API key securely at runtime using `getpass("Gemini API key: ")` and connects to `http://localhost:6333` directly — so you do not need to hardcode any key in the notebook.

### 3. Prepare local data folders and add your PDFs

**PowerShell (Windows):**
```powershell
New-Item -ItemType Directory -Force -Path data\pdfs, data\markdown
```

**macOS / Linux:**
```bash
mkdir -p data/pdfs data/markdown
```

Place one or more PDF files inside `data/pdfs/`.

### 4. Start Qdrant locally

Using Docker:
```bash
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

## Running the Notebook

1. Open `rag.ipynb` in VS Code or Jupyter and select the `venv` Python kernel.
2. Run cells **0 through 7** in order to:
   - Convert PDFs in `data/pdfs/` to Markdown in `data/markdown/`
   - Clean and chunk the Markdown into `data/chunks.json`
   - Generate and save normalized embeddings to `data/embeddings.npy`
   - Recreate the `docs` collection in Qdrant and upsert all chunks
   - Define the `retrieve(question, k=3)` helper
3. Run cell **8** to test pure vector retrieval (scores, source filenames, and snippets).
4. Run cell **9** and enter your Gemini API key when prompted.
5. Run cell **10** to define `ask(question, k=5)` and cell **12** (or your own cell) to query your documents.

## Usage Examples

### Vector retrieval only
```python
for hit in retrieve("What are the WHO 5 moments of hand hygiene?", k=3):
    print("Score:", round(hit.score, 3), "| Source:", hit.payload["source"])
    print(hit.payload["text"][:300])
```

### Grounded Q&A with Gemini
```python
print(ask("How much alcohol should a hand rub contain?", k=10))
# → Returns an answer grounded in the retrieved chunks with the source filename.

print(ask("What is the recommended dose of the mpox vaccine?", k=10))
# → "I don't know based on the documents." (when not covered by the indexed PDFs)
```

## Notes

- **Model name:** Cell 10 uses `model = "gemini-3.8-flash"`. Update this value if you want to use a different Gemini model available to your API key.
- **Directory creation:** Cell 0 assumes `data/markdown/` already exists; create it first as shown in step 3.
- **Re-indexing:** Cell 5 deletes and recreates the `docs` collection on every run, and contains a leftover check that deletes `data/qdrant` if present from an earlier local-storage setup.
- **OCR:** `pymupdf4llm` works best on text-based PDFs; for scanned PDFs, install an OCR backend such as RapidOCR.

## Security & Copyright

- Never commit `.env`, API keys, or tokens.
- Keep `data/` gitignored so private, sensitive, or copyrighted PDFs and their derived artifacts (`markdown/`, `chunks.json`, `embeddings.npy`) are not uploaded publicly.
