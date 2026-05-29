from typing import Any, Dict, List

from src.embedding.embedding import EmbeddingManager
from src.vector_database.vector_db import VectorStore


class RAGRetriever:
    """Retrieves relevant PDF chunks for a user query."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_manager: EmbeddingManager
    ):
        """
        Args:
            vector_store: ChromaDB vector store containing chunk embeddings.
            embedding_manager: Embedding model used for query conversion.
        """
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant document chunks for a query.

        Args:
            query: User question.
            top_k: Maximum number of chunks to retrieve.
            score_threshold: Minimum cosine similarity score.

        Returns:
            List of retrieved chunk details.
        """
        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        stored_chunk_count = self.vector_store.count()

        if stored_chunk_count == 0:
            print("The vector store is empty. Index your PDFs first.")
            return []

        result_limit = min(top_k, stored_chunk_count)

        print(f"\nSearching for: {query}")
        print(f"Returning up to {result_limit} relevant chunk(s).")

        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=result_limit,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_documents: List[Dict[str, Any]] = []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        for rank, (document_id, content, metadata, distance) in enumerate(
            zip(ids, documents, metadatas, distances),
            start=1
        ):
            similarity_score = 1 - float(distance)

            if similarity_score >= score_threshold:
                retrieved_documents.append({
                    "id": document_id,
                    "content": content,
                    "metadata": metadata,
                    "similarity_score": similarity_score,
                    "distance": float(distance),
                    "rank": rank
                })

        print(
            f"Retrieved {len(retrieved_documents)} chunk(s) "
            "after score filtering."
        )

        return retrieved_documents