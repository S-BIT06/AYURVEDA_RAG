from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingManager:
    """Generates embeddings for document chunks and user queries."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize and load the sentence transformer model.

        Args:
            model_name: Name of the embedding model to load.
        """
        self.model_name = model_name
        self.model = None
        self.embedding_dimension = 0

        self._load_model()

    def _load_model(self) -> None:
        """Load the embedding model."""
        print(f"\nLoading embedding model: {self.model_name}")

        try:
            self.model = SentenceTransformer(self.model_name)

            dimension = self.model.get_sentence_embedding_dimension()
            self.embedding_dimension = int(dimension) if dimension else 0

            print("Embedding model loaded successfully.")
            print(f"Embedding dimension: {self.embedding_dimension}")

        except Exception as error:
            print(f"Error while loading embedding model: {error}")
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Convert text values into embedding vectors.

        Args:
            texts: Document chunks or user query strings.

        Returns:
            Numpy array of embeddings.
        """
        if self.model is None:
            raise ValueError("Embedding model is not loaded.")

        if not texts:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32
            )

        print(f"\nGenerating embeddings for {len(texts)} text item(s)...")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 1
        )

        print(f"Embeddings generated successfully: {embeddings.shape}")

        return embeddings