<img src="assets/banner.svg" alt="Ayurveda RAG: ask your documents and get answers with the page number." width="100%">

**Ayurveda RAG** is a chatbot for PDF collections. Ask a question and it finds the most relevant passages, answers only from those, and lists the file and page behind each answer. If the documents don't cover it, it's told to say so rather than guess.

## How it works

```mermaid
flowchart LR
    subgraph Index
        P[PDF upload<br/>or web page link] --> X[Extract text<br/>PyMuPDF]
        X -->|page has little text| O[OCR<br/>Tesseract]
        X --> K[Split into chunks]
        O --> K
        K --> E[Embed<br/>all-MiniLM-L6-v2]
        E --> D[(ChromaDB)]
    end
    subgraph Ask
        Q[Question] --> R[Top 3 passages]
        D --> R
        R --> L[Llama 3.1 on Groq]
        L --> N[Answer + file + page]
    end
```

## What's inside

- **Reads scanned documents.** Pages with almost no text are sent through OCR automatically.
- **Indexes only what changed.** Each PDF is fingerprinted, so unchanged files are skipped and edited ones are replaced.
- **Collects PDFs from the web.** Add a page link and it downloads the PDFs it finds there, up to 5 per run.
- **Shows its sources.** Every answer comes with the file, page and extraction method.
- **Two ways to use it:** a Flask web app or the command line.

## Run it

You need Python 3.13, [uv](https://docs.astral.sh/uv/), a [Groq](https://console.groq.com) API key, and [Tesseract](https://tesseract-ocr.github.io/) for scanned pages.

```bash
git clone https://github.com/S-BIT06/AYURVEDA_RAG.git
cd AYURVEDA_RAG
uv sync
```

Create a `.env` file:

```env
GROQ_API_KEY=your_key_here
# Only if Tesseract isn't on your PATH:
# TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Start the web app, then open http://127.0.0.1:5000:

```bash
uv run app.py
```

Or chat in the terminal:

```bash
uv run main.py
```

The first start takes longer because it downloads the embedding model, fetches PDFs from the links in `data/web_sources.txt` and builds the index.

## Project layout

```text
app.py                 web app
main.py                command-line chat and indexing
src/loader/            PDF text, OCR and web downloads
src/embedding/         sentence embeddings
src/vector_database/   ChromaDB storage
src/retriever/         similarity search
templates/             chat page
data/                  your documents and index (kept out of Git)
```

## Good to know

- **Keep private documents out of Git.** The index in `data/` stores the full text of every PDF you add.
- **This is not medical advice.** Answers are only as good as the documents behind them. Ask a qualified practitioner about health decisions.
- The app runs Flask's development server and is meant for local use.

Built by [Sobhith](https://github.com/S-BIT06).
