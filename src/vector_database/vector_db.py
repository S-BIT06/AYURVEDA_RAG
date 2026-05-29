import hashlib
from pathlib import Path
from typing import Any, List

import chromadb
import numpy as np


class VectorStore:
    """Stores and searches PDF chunk embeddings using ChromaDB."""

    def __init__(
        self,
        collection_name: str = "ayurveda_pdf_chunks",
        persist_directory: str | Path = "./data/vector_store"
    ):
        """
        Args:
            collection_name: ChromaDB collection name.
            persist_directory: Folder where vector data is stored.
        """
        self.collection_name = collection_name
        self.persist_directory = Path(persist_directory)

        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self._get_or_create_collection()

        print(f"Vector store initialized: {self.collection_name}")
        print(f"Stored chunks currently available: {self.collection.count()}")

    def _get_or_create_collection(self):
        """Create or load the cosine-based Chroma collection."""
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "description": "Ayurveda PDF document chunks for retrieval"
            },
            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            }
        )

    def _create_document_id(self, document: Any, index: int) -> str:
        """
        Create a stable document ID.

        Stable IDs prevent the same chunks from being inserted repeatedly
        every time indexing is run.
        """
        source_file = document.metadata.get("source_file", "unknown")
        page = document.metadata.get("page", "unknown")
        chunk_index = document.metadata.get("chunk_index", index)

        identity = (
            f"{source_file}|{page}|{chunk_index}|{document.page_content}"
        )

        document_hash = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
        return f"chunk_{document_hash}"

    def add_documents(
        self,
        documents: List[Any],
        embeddings: np.ndarray
    ) -> None:
        """
        Add or update document chunks and embeddings inside ChromaDB.

        Args:
            documents: List of LangChain document chunks.
            embeddings: Vector embedding for every chunk.
        """
        if not documents:
            print("No documents supplied to the vector store.")
            return

        if len(documents) != len(embeddings):
            raise ValueError(
                "Number of documents must match number of embeddings."
            )

        print(f"Saving {len(documents)} chunk(s) into ChromaDB...")

        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for index, (document, embedding) in enumerate(zip(documents, embeddings)):
            document_id = self._create_document_id(document, index)

            metadata = dict(document.metadata)
            metadata["content_length"] = len(document.page_content)

            ids.append(document_id)
            metadatas.append(metadata)
            documents_text.append(document.page_content)
            embeddings_list.append(embedding.tolist())

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas,
            documents=documents_text
        )

        print("Chunks stored successfully.")
        print(f"Total stored chunks: {self.collection.count()}")

    def count(self) -> int:
        """Return number of chunks stored in ChromaDB."""
        return self.collection.count()

    def reset_collection(self) -> None:
        """Delete all saved embeddings and create a fresh collection."""
        self.client.delete_collection(name=self.collection_name)
        self.collection = self._get_or_create_collection()

        print("Vector collection cleared successfully.")