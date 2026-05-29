import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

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
    documents = process_pdfs(DATA_DIRECTORY)

    if not documents:
        print("No PDF documents found.")
        return

    chunks = split_documents(
        documents=documents,
        chunk_size=1000,
        chunk_overlap=200
    )

    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_manager.generate_embeddings(texts)

    vector_store.add_documents(chunks, embeddings)


def generate_answer(question: str, results: list, llm: ChatGroq) -> str:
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
    load_dotenv()

    if not os.getenv("GROQ_API_KEY"):
        print("GROQ_API_KEY is missing. Add it to your .env file.")
        return

    print("\nAYURVEDA RAG CHATBOT")
    print("Type 'exit' to stop the application.\n")

    embedding_manager = EmbeddingManager()

    vector_store = VectorStore(
        collection_name="ayurveda_pdf_chunks",
        persist_directory=VECTOR_STORE_DIRECTORY
    )

    if vector_store.count() == 0:
        print("Vector store is empty. Indexing PDFs...\n")
        index_documents(embedding_manager, vector_store)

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

        answer = generate_answer(question, results, llm)

        print("\nAnswer:")
        print(answer)

        print("\nSources:")
        for result in results:
            metadata = result["metadata"]
            source = metadata.get("source_file", "Unknown file")
            page = metadata.get("page", 0) + 1
            print(f"- {source}, page {page}")


if __name__ == "__main__":
    main()