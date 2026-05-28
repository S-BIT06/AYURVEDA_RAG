from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import uuid
from typing import List,Dict,Any,Tuple
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class EmbeddingManager:

  def _init_(self,model_name:str = "all-MiniLM-L6-V2"):
    """
      Args:HuggingFace model name for sentence embedding

    """

    self.model_name = model_name
    self.model = None
    self._load_model()

  def _load_model(self):
    """ load sentence transformer model """

    try:
      print(f"laoding embedding model:{self.model_name}")
      self.model = SentenceTransformer(self.model_name)
      print(f"model loaded successfully.Embedding dimention: {self.model.get_sentence_embedding_dimention()}")
    except Exception as e:
      print(f"error loading model {self.model_name}: {e}")
      raise

  def generate_embeddings(self , texts:List[str]) -> np.ndarray:

    if not self.model:
      raise ValueError("model not loaded")
    
    print(f"generating embeddings for {len(texts)} texts...")
    embeddings = self.model.encode(texts,show_progress_bar=True)
    print(f"generate embeddings with shape: {embeddings.shape}")
    return embeddings
  
""" initialize embedding manager """

em = EmbeddingManager()



  

