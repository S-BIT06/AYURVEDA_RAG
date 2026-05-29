from pathlib import Path

from src.loader.pdfloader import process_pdfs, split_documents
from src.embedding.embedding import EmbeddingManager
from src.vector_database.vector_db import VectorStore
from src.retriever.rag_retriever import RAGRetriever


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIRECTORY = PROJECT_ROOT / "data"
VECTOR_STORE_DIRECTORY = DATA_DIRECTORY / "vector_store"


def index_documents(
    embedding_manager: EmbeddingManager,
    vector_store: VectorStore
) -> None:
    """Load PDFs, split them, embed the chunks and store them."""
    print("\n========== INDEXING PDF DOCUMENTS ==========")

    documents = process_pdfs(DATA_DIRECTORY)

    if not documents:
        print("Indexing stopped because no PDF pages were loaded.")
        return

    chunks = split_documents(
        documents=documents,
        chunk_size=1000,
        chunk_overlap=200
    )

    if not chunks:
        print("Indexing stopped because no chunks were created.")
        return

    chunk_texts = [chunk.page_content for chunk in chunks]

    embeddings = embedding_manager.generate_embeddings(chunk_texts)

    vector_store.add_documents(chunks, embeddings)

    print("========== INDEXING COMPLETED ==========\n")


def search_documents(retriever: RAGRetriever) -> None:
    """Accept a user question and display relevant retrieved passages."""
    print("\n========== SEARCH PDF DOCUMENTS ==========")

    query = input("Enter your Ayurveda question: ").strip()

    if not query:
        print("Question cannot be empty.")
        return

    results = retriever.retrieve(
        query=query,
        top_k=5,
        score_threshold=0.0
    )

    if not results:
        print("No relevant passages were found.")
        return

    print("\nMost relevant retrieved passages:\n")

    for result in results:
        metadata = result["metadata"]
        source_file = metadata.get("source_file", "Unknown file")
        page_number = metadata.get("page", 0) + 1
        score = result["similarity_score"]

        print("=" * 80)
        print(f"Rank: {result['rank']}")
        print(f"Source: {source_file}")
        print(f"Page: {page_number}")
        print(f"Similarity Score: {score:.4f}")
        print("-" * 80)
        print(result["content"])
        print()

    print("=" * 80)


def main() -> None:
    """Start the document retrieval application."""
    print("\nAYURVEDA DOCUMENT RETRIEVAL APPLICATION")
    print("This version retrieves relevant PDF content without using an LLM.\n")

    embedding_manager = EmbeddingManager()

    vector_store = VectorStore(
        collection_name="ayurveda_pdf_chunks",
        persist_directory=VECTOR_STORE_DIRECTORY
    )

    retriever = RAGRetriever(
        vector_store=vector_store,
        embedding_manager=embedding_manager
    )

    while True:
        print("\nChoose an option:")
        print("1. Index PDF documents")
        print("2. Search the documents")
        print("3. View stored chunk count")
        print("4. Clear vector store")
        print("5. Exit")

        choice = input("\nEnter choice: ").strip()

        if choice == "1":
            index_documents(embedding_manager, vector_store)

        elif choice == "2":
            search_documents(retriever)

        elif choice == "3":
            print(f"\nStored chunks: {vector_store.count()}")

        elif choice == "4":
            confirmation = input(
                "This will delete all stored embeddings. Type YES to continue: "
            ).strip()

            if confirmation == "YES":
                vector_store.reset_collection()
            else:
                print("Clear operation cancelled.")

        elif choice == "5":
            print("Application closed.")
            break

        else:
            print("Invalid choice. Enter a number from 1 to 5.")


if __name__ == "__main__":
    main()
