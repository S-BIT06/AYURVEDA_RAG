import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from langchain_groq import ChatGroq
from werkzeug.utils import secure_filename

from main import (
    DATA_DIRECTORY,
    VECTOR_STORE_DIRECTORY,
    index_new_or_changed_documents,
    generate_answer
)

from src.loader.web_pdf_scraper import download_pdfs_from_web_sources
from src.embedding.embedding import EmbeddingManager
from src.vector_database.vector_db import VectorStore
from src.retriever.rag_retriever import RAGRetriever


app = Flask(__name__)

WEB_SOURCES_FILE = DATA_DIRECTORY / "web_sources.txt"
WEB_PDF_DIRECTORY = DATA_DIRECTORY / "web_pdfs"
UPLOAD_DIRECTORY = DATA_DIRECTORY / "uploaded_pdfs"
DOWNLOAD_HISTORY_FILE = DATA_DIRECTORY / "downloaded_pdfs.json"

ALLOWED_EXTENSIONS = {"pdf"}

embedding_manager = None
vector_store = None
retriever = None
llm = None


def is_allowed_pdf(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def ensure_project_folders() -> None:
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    WEB_PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if not WEB_SOURCES_FILE.exists():
        WEB_SOURCES_FILE.write_text("", encoding="utf-8")


def refresh_index() -> None:
    """
    Re-index new or changed PDFs after upload/download.
    """
    global retriever

    index_new_or_changed_documents(
        embedding_manager=embedding_manager,
        vector_store=vector_store
    )

    retriever = RAGRetriever(
        vector_store=vector_store,
        embedding_manager=embedding_manager
    )


def initialize_rag() -> None:
    """
    Load the RAG system once when Flask starts.
    """
    global embedding_manager, vector_store, retriever, llm

    load_dotenv()
    ensure_project_folders()

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is missing in .env file.")

    print("Starting Ayurveda RAG web app...")

    embedding_manager = EmbeddingManager()

    vector_store = VectorStore(
        collection_name="ayurveda_pdf_chunks",
        persist_directory=VECTOR_STORE_DIRECTORY
    )

    print("Checking web sources for PDFs...")

    download_pdfs_from_web_sources(
        source_file=WEB_SOURCES_FILE,
        save_directory=WEB_PDF_DIRECTORY,
        history_file=DOWNLOAD_HISTORY_FILE,
        max_pdfs_per_run=5
    )

    refresh_index()

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

    print("RAG web app is ready.")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask_question():
    data = request.get_json()

    question = data.get("question", "").strip()

    if not question:
        return jsonify({
            "answer": "Please enter a valid question.",
            "sources": []
        })

    if vector_store.count() == 0:
        return jsonify({
            "answer": "No documents are indexed yet. Upload a PDF or add a website URL first.",
            "sources": []
        })

    results = retriever.retrieve(
        query=question,
        top_k=3,
        score_threshold=0.0
    )

    if not results:
        return jsonify({
            "answer": "No relevant content found.",
            "sources": []
        })

    answer = generate_answer(
        question=question,
        results=results,
        llm=llm
    )

    sources = []

    for result in results:
        metadata = result["metadata"]

        sources.append({
            "source_file": metadata.get("source_file", "Unknown file"),
            "page": metadata.get("page", 0) + 1,
            "extraction_method": metadata.get("extraction_method", "unknown")
        })

    return jsonify({
        "answer": answer,
        "sources": sources
    })


@app.route("/upload-pdf", methods=["POST"])
def upload_pdf():
    if "pdf_file" not in request.files:
        return jsonify({
            "success": False,
            "message": "No PDF file received."
        }), 400

    file = request.files["pdf_file"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "message": "No file selected."
        }), 400

    if not is_allowed_pdf(file.filename):
        return jsonify({
            "success": False,
            "message": "Only PDF files are allowed."
        }), 400

    filename = secure_filename(file.filename)
    save_path = UPLOAD_DIRECTORY / filename

    file.save(save_path)

    refresh_index()

    return jsonify({
        "success": True,
        "message": f"PDF uploaded and indexed successfully: {filename}"
    })


@app.route("/add-url", methods=["POST"])
def add_url():
    data = request.get_json()
    url = data.get("url", "").strip()

    if not url:
        return jsonify({
            "success": False,
            "message": "Please enter a valid URL."
        }), 400

    if not url.startswith(("http://", "https://")):
        return jsonify({
            "success": False,
            "message": "URL must start with http:// or https://"
        }), 400

    existing_urls = WEB_SOURCES_FILE.read_text(encoding="utf-8").splitlines()

    if url not in existing_urls:
        with WEB_SOURCES_FILE.open("a", encoding="utf-8") as file:
            file.write(url + "\n")

    downloaded_count = download_pdfs_from_web_sources(
        source_file=WEB_SOURCES_FILE,
        save_directory=WEB_PDF_DIRECTORY,
        history_file=DOWNLOAD_HISTORY_FILE,
        max_pdfs_per_run=5
    )

    refresh_index()

    return jsonify({
        "success": True,
        "message": f"URL saved. New PDFs downloaded: {downloaded_count}"
    })


if __name__ == "__main__":
    initialize_rag()
    app.run(debug=True, use_reloader=False)