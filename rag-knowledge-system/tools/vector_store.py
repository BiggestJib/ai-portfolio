# tools/vector_store.py
"""
Production-grade vector store manager with ChromaDB.
Handles document embeddings, storage, and retrieval.
"""
import os
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Fix for macOS threading issues
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['OMP_NUM_THREADS'] = '1'

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# Constants
DEFAULT_CHROMA_DIR = "data/processed"
DEFAULT_COLLECTION = "rag_knowledge"
DEFAULT_EMBEDDING_MODEL = "hf"
BATCH_SIZE = 100


@dataclass
class VectorStoreStats:
    """Statistics about the vector store"""
    total_documents: int
    collection_name: str
    embedding_model: str
    storage_path: str


class VectorStoreManager:
    """
    Production-grade vector store manager.
    
    Features:
    - Multiple embedding provider support
    - Batch processing for large datasets
    - Statistics tracking
    - Error handling
    - Collection management
    """
    
    def __init__(
        self,
        persist_directory: str = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model: str = None
    ):
        """
        Initialize vector store manager.
        
        Args:
            persist_directory: Directory for ChromaDB storage
            collection_name: Name of the collection
            embedding_model: 'openai' or 'hf' (default from env)
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.collection_name = collection_name
        self.embedding_model_type = embedding_model or os.getenv(
            "EMBEDDING_MODEL",
            DEFAULT_EMBEDDING_MODEL
        )
        
        # Initialize embedding function
        self.embedding_function = self._initialize_embeddings()
        
        # Initialize or load ChromaDB
        self.vectorstore = self._initialize_vectorstore()
        
        logger.info(
            f"VectorStoreManager initialized: {self.collection_name} "
            f"({self.embedding_model_type})"
        )
    
    def _initialize_embeddings(self):
        """Initialize embedding function based on provider."""
        try:
            if self.embedding_model_type == "openai":
                logger.info("Using OpenAI embeddings")
                return OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    openai_api_key=os.getenv("OPENAI_API_KEY")
                )
            else:
                logger.info("Using HuggingFace embeddings")
                return HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )
        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {e}")
            raise
    
    def _initialize_vectorstore(self) -> Chroma:
        """Initialize or load ChromaDB vectorstore."""
        try:
            vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_function,
                persist_directory=str(self.persist_directory)
            )
            
            count = vectorstore._collection.count()
            logger.info(f"Loaded vectorstore with {count} documents")
            
            return vectorstore
            
        except Exception as e:
            logger.error(f"Failed to initialize vectorstore: {e}")
            raise
    
    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = BATCH_SIZE
    ) -> int:
        """
        Add documents to vector store with batching.
        
        Args:
            documents: List of documents to add
            batch_size: Number of documents per batch
            
        Returns:
            Number of documents added
        """
        if not documents:
            logger.warning("No documents to add")
            return 0
        
        logger.info(f"Adding {len(documents)} documents in batches of {batch_size}...")
        
        total_added = 0
        
        try:
            # Process in batches
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                
                self.vectorstore.add_documents(batch)
                total_added += len(batch)
                
                logger.info(f"Added batch {i // batch_size + 1}: {len(batch)} documents")
            
            # Persist changes
            self.vectorstore.persist()
            
            logger.info(f"✅ Successfully added {total_added} documents")
            return total_added
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise
    
    def search(
        self,
        query: str,
        k: int = 5,
        score_threshold: Optional[float] = None
    ) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
            score_threshold: Minimum similarity score (optional)
            
        Returns:
            List of similar documents
        """
        try:
            if score_threshold is not None:
                # Search with score filtering
                docs = self.vectorstore.similarity_search_with_relevance_scores(
                    query,
                    k=k,
                    score_threshold=score_threshold
                )
                return [doc for doc, _ in docs]
            else:
                # Standard search
                return self.vectorstore.similarity_search(query, k=k)
                
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def search_with_scores(
        self,
        query: str,
        k: int = 5
    ) -> List[Tuple[Document, float]]:
        """
        Search with similarity scores.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of (document, score) tuples
        """
        try:
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            logger.info(f"Found {len(results)} results for query")
            return results
        except Exception as e:
            logger.error(f"Search with scores failed: {e}")
            return []
    
    def get_stats(self) -> VectorStoreStats:
        """Get statistics about the vector store."""
        try:
            count = self.vectorstore._collection.count()
            
            return VectorStoreStats(
                total_documents=count,
                collection_name=self.collection_name,
                embedding_model=self.embedding_model_type,
                storage_path=str(self.persist_directory)
            )
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return VectorStoreStats(
                total_documents=0,
                collection_name=self.collection_name,
                embedding_model=self.embedding_model_type,
                storage_path=str(self.persist_directory)
            )
    
    def delete_collection(self) -> bool:
        """
        Delete the current collection.
        
        Returns:
            True if deleted successfully
        """
        try:
            self.vectorstore.delete_collection()
            logger.info(f"Deleted collection: {self.collection_name}")
            
            # Reinitialize
            self.vectorstore = self._initialize_vectorstore()
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            return False
    
    def as_retriever(self, search_kwargs: Optional[Dict] = None):
        """
        Get LangChain retriever interface.
        
        Args:
            search_kwargs: Optional search parameters
            
        Returns:
            LangChain retriever
        """
        search_kwargs = search_kwargs or {"k": 5}
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs
        )


# Backward-compatible convenience functions
def get_embedding_model():
    """Get embedding model (backward compatible)."""
    model_type = os.getenv("EMBEDDING_MODEL", "hf")
    
    if model_type == "openai":
        return OpenAIEmbeddings(model="text-embedding-3-small")
    else:
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )


def store_embeddings(
    chunks: List[Document],
    collection_name: str = DEFAULT_COLLECTION
):
    """
    Store document embeddings (backward compatible).
    
    Args:
        chunks: List of documents
        collection_name: Collection name
        
    Returns:
        Chroma vectorstore instance
    """
    manager = VectorStoreManager(collection_name=collection_name)
    manager.add_documents(chunks)
    return manager.vectorstore


def load_vector_store(collection_name: str = DEFAULT_COLLECTION):
    """
    Load vector store (backward compatible).
    
    Args:
        collection_name: Collection name
        
    Returns:
        Chroma vectorstore instance
    """
    manager = VectorStoreManager(collection_name=collection_name)
    return manager.vectorstore


# Example usage
if __name__ == "__main__":
    # Initialize manager
    manager = VectorStoreManager()
    
    # Sample documents
    sample_docs = [
        Document(
            page_content="Machine learning is a subset of AI.",
            metadata={"source": "doc1.pdf", "page": 1}
        ),
        Document(
            page_content="Deep learning uses neural networks.",
            metadata={"source": "doc2.pdf", "page": 1}
        )
    ]
    
    # Add documents
    count = manager.add_documents(sample_docs)
    print(f"\n✅ Added {count} documents")
    
    # Search
    results = manager.search("What is machine learning?", k=2)
    print(f"\n🔍 Search results:")
    for doc in results:
        print(f"  - {doc.page_content[:50]}...")
    
    # Get stats
    stats = manager.get_stats()
    print(f"\n📊 Vector Store Stats:")
    print(f"  Documents: {stats.total_documents}")
    print(f"  Collection: {stats.collection_name}")
    print(f"  Model: {stats.embedding_model}")
    print(f"  Path: {stats.storage_path}")