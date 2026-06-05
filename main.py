import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.loader.pdfloader import (
    get_pdf_files,
    calculate_file_hash,
    process_pdf_file,
    split_documents
)

from src.loader.web_pdf_scraper import download_pdfs_from_web_sources

from src.embedding.embedding import EmbeddingManager
from src.vector_database.vector_db import VectorStore
from src.retriever.rag_retriever import RAGRetriever


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIRECTORY = PROJECT_ROOT / "data"
VECTOR_STORE_DIRECTORY = DATA_DIRECTORY / "vector_store"

WEB_SOURCES_FILE = DATA_DIRECTORY / "web_sources.txt"
WEB_PDF_DIRECTORY = DATA_DIRECTORY / "web_pdfs"
DOWNLOAD_HISTORY_FILE = DATA_DIRECTORY / "downloaded_pdfs.json"


def index_new_or_changed_documents(
    embedding_manager: EmbeddingManager,
    vector_store: VectorStore
) -> None:
    """
    Index only new or changed PDFs.

    If a PDF is already indexed and unchanged, it is skipped.
    If a PDF is changed, old chunks are deleted and new chunks are added.
    If a PDF is new, it is indexed normally.
    """

    pdf_files = get_pdf_files(DATA_DIRECTORY)

    if not pdf_files:
        print("No PDF files found.")
        return

    print(f"Found {len(pdf_files)} PDF file(s) in data folder.")

    total_new_chunks = 0

    for pdf_file in pdf_files:
        source_id = str(pdf_file.relative_to(DATA_DIRECTORY)).replace("\\", "/")
        file_hash = calculate_file_hash(pdf_file)

        if vector_store.has_pdf_version(
            source_id=source_id,
            file_hash=file_hash
        ):
            print(f"Skipping unchanged PDF: {pdf_file.name}")
            continue

        if vector_store.has_pdf(
            source_id=source_id,
            source_file=pdf_file.name
        ):
            print(f"PDF changed. Re-indexing: {pdf_file.name}")

            vector_store.delete_pdf(
                source_id=source_id,
                source_file=pdf_file.name
            )

        else:
            print(f"New PDF found. Indexing: {pdf_file.name}")

        documents = process_pdf_file(
            pdf_file=pdf_file,
            file_hash=file_hash,
            source_id=source_id
        )

        if not documents:
            print(f"No readable content found in: {pdf_file.name}")
            continue

        chunks = split_documents(
            documents=documents,
            chunk_size=1000,
            chunk_overlap=200
        )

        if not chunks:
            print(f"No chunks created for: {pdf_file.name}")
            continue

        texts = [chunk.page_content for chunk in chunks]
        embeddings = embedding_manager.generate_embeddings(texts)

        vector_store.add_documents(chunks, embeddings)

        total_new_chunks += len(chunks)

    print("\nIndexing complete.")
    print(f"New or updated chunks added: {total_new_chunks}")
    print(f"Total chunks in vector store: {vector_store.count()}")


def generate_answer(question: str, results: list, llm: ChatGroq) -> str:
    """
    Generate final answer using Groq LLM.

    The LLM answers only from retrieved PDF chunks.
    """

    context = "\n\n".join(
        result["content"] for result in results
    )

    prompt = f"""
You are an Ayurveda document assistant.

Answer the question only from the provided document context.

If the answer is not present in the context, say:
"The answer is not available in the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)
    return response.content


def main() -> None:
    """
    Main function for Ayurveda RAG chatbot.
    """

    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is missing. Add it to your .env file.")
        return

    print("\nAYURVEDA RAG CHATBOT")
    print("Type 'exit' to stop the application.\n")

    print("Checking web sources for PDF downloads...")

    download_pdfs_from_web_sources(
        source_file=WEB_SOURCES_FILE,
        save_directory=WEB_PDF_DIRECTORY,
        history_file=DOWNLOAD_HISTORY_FILE,
        max_pdfs_per_run=5
    )

    print("\nLoading embedding model and vector store...")

    embedding_manager = EmbeddingManager()

    vector_store = VectorStore(
        collection_name="ayurveda_pdf_chunks",
        persist_directory=VECTOR_STORE_DIRECTORY
    )

    index_new_or_changed_documents(
        embedding_manager=embedding_manager,
        vector_store=vector_store
    )

    if vector_store.count() == 0:
        print("No document content is available for searching.")
        return

    retriever = RAGRetriever(
        vector_store=vector_store,
        embedding_manager=embedding_manager
    )

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

    while True:
        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":
            print("Chatbot closed.")
            break

        if not question:
            print("Enter a valid question.")
            continue

        results = retriever.retrieve(
            query=question,
            top_k=3,
            score_threshold=0.0
        )

        if not results:
            print("No relevant content found.")
            continue

        answer = generate_answer(
            question=question,
            results=results,
            llm=llm
        )

        print("\nAnswer:")
        print(answer)

        print("\nSources:")
        for result in results:
            metadata = result["metadata"]

            source = metadata.get("source_file", "Unknown file")
            page = metadata.get("page", 0) + 1
            extraction_method = metadata.get("extraction_method", "unknown")

            print(f"- {source}, page {page}, method: {extraction_method}")


if __name__ == "__main__":
    main()