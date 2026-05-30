import hashlib
from pathlib import Path
from typing import Any, List

import chromadb
import numpy as np


class VectorStore:
    """
    Stores and searches PDF chunk embeddings using persistent ChromaDB.
    """

    def __init__(
        self,
        collection_name: str = "ayurveda_pdf_chunks",
        persist_directory: str | Path = "./data/vector_store"
    ):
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
        """
        Create or load the cosine-based Chroma collection.
        """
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
        """
        source_id = document.metadata.get("source_id", "unknown")
        page = document.metadata.get("page", "unknown")
        chunk_index = document.metadata.get("chunk_index", index)
        file_hash = document.metadata.get("file_hash", "unknown")

        identity = (
            f"{source_id}|{file_hash}|{page}|{chunk_index}|"
            f"{document.page_content}"
        )

        document_hash = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()[:20]

        return f"chunk_{document_hash}"

    def _exists(self, where_filter: dict) -> bool:
        """
        Check whether a record exists for a metadata filter.
        """
        result = self.collection.get(
            where=where_filter,
            limit=1,
            include=["metadatas"]
        )

        return len(result.get("ids", [])) > 0

    def has_pdf_version(self, source_id: str, file_hash: str) -> bool:
        """
        Check whether this exact PDF version is already indexed.
        """
        return self._exists(
            {
                "$and": [
                    {"source_id": source_id},
                    {"file_hash": file_hash}
                ]
            }
        )

    def has_pdf(self, source_id: str, source_file: str) -> bool:
        """
        Check whether any version of this PDF is already indexed.

        source_file is used as a fallback for older chunks that may not have source_id.
        """
        if self._exists({"source_id": source_id}):
            return True

        if self._exists({"source_file": source_file}):
            return True

        return False

    def delete_pdf(self, source_id: str, source_file: str) -> None:
        """
        Delete old chunks for a particular PDF.

        This is used when the PDF file changed.
        """
        deleted_count = 0

        filters = [
            {"source_id": source_id},
            {"source_file": source_file}
        ]

        for where_filter in filters:
            result = self.collection.get(
                where=where_filter,
                include=["metadatas"]
            )

            ids = result.get("ids", [])

            if ids:
                self.collection.delete(ids=ids)
                deleted_count += len(ids)

        if deleted_count > 0:
            print(f"Deleted {deleted_count} old chunk(s) for {source_file}.")

    def add_documents(
        self,
        documents: List[Any],
        embeddings: np.ndarray
    ) -> None:
        """
        Add or update document chunks and embeddings inside ChromaDB.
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
        """
        Return number of chunks stored in ChromaDB.
        """
        return self.collection.count()

    def reset_collection(self) -> None:
        """
        Delete all saved embeddings and create a fresh collection.
        """
        self.client.delete_collection(name=self.collection_name)
        self.collection = self._get_or_create_collection()

        print("Vector collection cleared successfully.")