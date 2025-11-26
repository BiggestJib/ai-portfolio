# rag/vector_store.py
"""
Vector Store wrapper for ChromaDB.

⚠️ WARNING: This module duplicates functionality in llm/rag_system.py
Consider using DualRAGSystem instead for production use.

This wrapper is provided for:
- Backward compatibility
- Custom ChromaDB configurations
- Direct ChromaDB access when needed
"""

import logging
import os
from pathlib import Path
from typing import List, Dict, Optional, Any
from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

# Setup logging
logger = logging.getLogger(__name__)


# ==================== EXCEPTIONS ====================

class VectorStoreError(Exception):
    """Base exception for vector store errors"""
    pass


class CollectionError(VectorStoreError):
    """Error with collection operations"""
    pass


class EmbeddingError(VectorStoreError):
    """Error generating embeddings"""
    pass


# ==================== VECTOR STORE ====================

class VectorStore:
    """
    Production-ready ChromaDB vector store wrapper.
    
    Features:
        - Lazy loading of embeddings model
        - Batch processing for large datasets
        - Comprehensive error handling
        - Query result filtering
        - Collection management
    
    ⚠️ Note: For production use, consider DualRAGSystem in llm/rag_system.py
    which provides additional features like text chunking, metadata tracking,
    and LangChain integration.
    
    Example:
        store = VectorStore()
        
        # Initialize collections
        store.initialize_crop_collection(crop_docs)
        
        # Query
        results = store.query_crop_knowledge("tomato blight", n_results=3)
    """
    
    def __init__(
        self,
        persist_directory: str = "data/embeddings",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        distance_metric: str = "cosine"
    ):
        """
        Initialize vector store.
        
        Args:
            persist_directory: Directory for persistent storage
            embedding_model: Name of sentence transformer model
            distance_metric: Distance metric ('cosine', 'l2', 'ip')
        """
        self.persist_directory = Path(persist_directory)
        self.embedding_model_name = embedding_model
        self.distance_metric = distance_metric
        
        # Create directory
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize ChromaDB client
        try:
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            logger.info(f"ChromaDB client initialized at {self.persist_directory}")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}", exc_info=True)
            raise VectorStoreError(f"ChromaDB initialization failed: {e}") from e
        
        # Lazy-loaded resources
        self._embedding_model: Optional[SentenceTransformer] = None
        self._crop_collection = None
        self._animal_collection = None
        
        logger.info("VectorStore initialized successfully")
    
    @property
    def embedding_model(self) -> SentenceTransformer:
        """
        Lazy-load embedding model.
        
        Returns:
            SentenceTransformer instance
        """
        if self._embedding_model is None:
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            try:
                self._embedding_model = SentenceTransformer(self.embedding_model_name)
                logger.info("Embedding model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load embedding model: {e}", exc_info=True)
                raise EmbeddingError(f"Could not load embedding model: {e}") from e
        
        return self._embedding_model
    
    def _create_or_get_collection(
        self,
        name: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Create or retrieve existing collection.
        
        Args:
            name: Collection name
            metadata: Optional collection metadata
            
        Returns:
            ChromaDB collection
            
        Raises:
            CollectionError: If collection operation fails
        """
        if metadata is None:
            metadata = {"hnsw:space": self.distance_metric}
        
        from chromadb.errors import NotFoundError

        try:
            # Try to get existing collection
            collection = self.client.get_collection(name=name)
            logger.debug(f"Retrieved existing collection: {name}")
            return collection

        except (ValueError, NotFoundError):
            # Collection doesn't exist, create it
            logger.info(f"Creating new collection: {name}")
            try:
                collection = self.client.create_collection(
                    name=name,
                    metadata=metadata
                )
                logger.info(f"Collection created: {name}")
                return collection

                
            except Exception as e:
                logger.error(f"Failed to create collection {name}: {e}", exc_info=True)
                raise CollectionError(f"Could not create collection {name}") from e
        
        except Exception as e:
            logger.error(f"Collection operation failed for {name}: {e}", exc_info=True)
            raise CollectionError(f"Collection error: {e}") from e
    
    def _validate_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        Validate and filter documents.
        
        Args:
            documents: List of document dicts
            
        Returns:
            Filtered list of valid documents
            
        Raises:
            ValueError: If no valid documents
        """
        if not documents:
            raise ValueError("No documents provided")
        
        valid_docs = []
        
        for i, doc in enumerate(documents):
            # Check type
            if not isinstance(doc, dict):
                logger.warning(f"Document {i} is not a dict, skipping")
                continue
            
            # Check required fields
            if 'text' not in doc:
                logger.warning(f"Document {i} missing 'text' key, skipping")
                continue
            
            # Check text content
            text = doc['text']
            if not isinstance(text, str) or not text.strip():
                logger.warning(f"Document {i} has empty/invalid text, skipping")
                continue
            
            valid_docs.append(doc)
        
        if not valid_docs:
            raise ValueError("No valid documents after filtering")
        
        logger.debug(f"Validated {len(valid_docs)}/{len(documents)} documents")
        return valid_docs
    
    def _encode_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Encode texts in batches to save memory.
        
        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
            show_progress: Whether to show progress
            
        Returns:
            List of embedding vectors
        """
        embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        logger.info(f"Encoding {len(texts)} texts in {total_batches} batches")
        
        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                batch_embeddings = self.embedding_model.encode(
                    batch,
                    show_progress_bar=False
                )
                embeddings.extend(batch_embeddings.tolist())
                
                if show_progress and (i // batch_size) % 10 == 0:
                    logger.debug(
                        f"Encoded batch {i//batch_size + 1}/{total_batches}"
                    )
            
            logger.info(f"Successfully encoded {len(embeddings)} embeddings")
            return embeddings
            
        except Exception as e:
            logger.error(f"Batch encoding failed: {e}", exc_info=True)
            raise EmbeddingError(f"Failed to encode texts: {e}") from e
    
    def initialize_crop_collection(
        self,
        documents: List[Dict],
        force_reload: bool = False
    ) -> None:
        """
        Initialize crop disease knowledge base.
        
        Args:
            documents: List of document dicts with 'text' and optional 'metadata'
            force_reload: If True, clear existing and reload
            
        Raises:
            CollectionError: If initialization fails
        """
        logger.info("Initializing crop disease collection...")
        
        # Validate documents
        documents = self._validate_documents(documents)
        
        # Get or create collection
        self._crop_collection = self._create_or_get_collection("crop_diseases")
        
        # Check if already populated
        existing_count = self._crop_collection.count()
        
        if existing_count > 0 and not force_reload:
            logger.info(
                f"Crop collection already has {existing_count} documents. "
                f"Use force_reload=True to reload."
            )
            return
        
        if force_reload and existing_count > 0:
            logger.warning(f"Clearing {existing_count} existing documents")
            self.client.delete_collection("crop_diseases")
            self._crop_collection = self._create_or_get_collection("crop_diseases")
        
        # Prepare data
        ids = [f"crop_{i}" for i in range(len(documents))]
        texts = [doc['text'] for doc in documents]
        metadatas = [doc.get('metadata', {}) for doc in documents]
        
        # Generate embeddings
        embeddings = self._encode_batch(texts)
        
        # Add to collection
        try:
            self._crop_collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas
            )
            logger.info(f"Successfully added {len(documents)} crop disease documents")
            
        except Exception as e:
            logger.error(f"Failed to add documents to collection: {e}", exc_info=True)
            raise CollectionError(f"Failed to populate collection: {e}") from e
    
    def initialize_animal_collection(
        self,
        documents: List[Dict],
        force_reload: bool = False
    ) -> None:
        """
        Initialize animal health knowledge base.
        
        Args:
            documents: List of document dicts
            force_reload: If True, clear existing and reload
        """
        logger.info("Initializing animal health collection...")
        
        # Validate documents
        documents = self._validate_documents(documents)
        
        # Get or create collection
        self._animal_collection = self._create_or_get_collection("animal_health")
        
        # Check if already populated
        existing_count = self._animal_collection.count()
        
        if existing_count > 0 and not force_reload:
            logger.info(
                f"Animal collection already has {existing_count} documents. "
                f"Use force_reload=True to reload."
            )
            return
        
        if force_reload and existing_count > 0:
            logger.warning(f"Clearing {existing_count} existing documents")
            self.client.delete_collection("animal_health")
            self._animal_collection = self._create_or_get_collection("animal_health")
        
        # Prepare data
        ids = [f"animal_{i}" for i in range(len(documents))]
        texts = [doc['text'] for doc in documents]
        metadatas = [doc.get('metadata', {}) for doc in documents]
        
        # Generate embeddings
        embeddings = self._encode_batch(texts)
        
        # Add to collection
        try:
            self._animal_collection.add(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas
            )
            logger.info(f"Successfully added {len(documents)} animal health documents")
            
        except Exception as e:
            logger.error(f"Failed to add documents to collection: {e}", exc_info=True)
            raise CollectionError(f"Failed to populate collection: {e}") from e
    
    def query_crop_knowledge(
        self,
        query: str,
        n_results: int = 3,
        min_distance: Optional[float] = None
    ) -> List[Dict]:
        """
        Query crop disease knowledge base.
        
        Args:
            query: Search query
            n_results: Number of results to return
            min_distance: Minimum distance threshold (filter results)
            
        Returns:
            List of result dicts with 'text', 'metadata', 'distance'
        """
        if not self._crop_collection:
            self._crop_collection = self._create_or_get_collection("crop_diseases")
        
        try:
            query_embedding = self.embedding_model.encode([query]).tolist()
            
            results = self._crop_collection.query(
                query_embeddings=query_embedding,
                n_results=n_results
            )
            
            formatted = self._format_results(results, min_distance)
            logger.debug(f"Crop query returned {len(formatted)} results")
            return formatted
            
        except Exception as e:
            logger.error(f"Crop query failed: {e}", exc_info=True)
            return []
    
    def query_animal_knowledge(
        self,
        query: str,
        n_results: int = 3,
        min_distance: Optional[float] = None
    ) -> List[Dict]:
        """
        Query animal health knowledge base.
        
        Args:
            query: Search query
            n_results: Number of results to return
            min_distance: Minimum distance threshold
            
        Returns:
            List of result dicts
        """
        if not self._animal_collection:
            self._animal_collection = self._create_or_get_collection("animal_health")
        
        try:
            query_embedding = self.embedding_model.encode([query]).tolist()
            
            results = self._animal_collection.query(
                query_embeddings=query_embedding,
                n_results=n_results
            )
            
            formatted = self._format_results(results, min_distance)
            logger.debug(f"Animal query returned {len(formatted)} results")
            return formatted
            
        except Exception as e:
            logger.error(f"Animal query failed: {e}", exc_info=True)
            return []
    
    def _format_results(
        self,
        results: Dict,
        min_distance: Optional[float] = None
    ) -> List[Dict]:
        """
        Format ChromaDB query results.
        
        Args:
            results: Raw ChromaDB results
            min_distance: Optional distance threshold
            
        Returns:
            Formatted results list
        """
        formatted = []
        
        if not results['documents'] or not results['documents'][0]:
            return formatted
        
        for i, doc in enumerate(results['documents'][0]):
            distance = results['distances'][0][i] if results['distances'] else 0
            
            # Filter by distance if threshold provided
            if min_distance is not None and distance > min_distance:
                continue
            
            formatted.append({
                'text': doc,
                'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                'distance': distance,
                'similarity': 1 - distance  # Convert distance to similarity
            })
        
        return formatted
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get statistics about collections.
        
        Returns:
            Dict with collection statistics
        """
        stats = {}
        
        try:
            if self._crop_collection:
                stats['crop_diseases'] = {
                    'count': self._crop_collection.count(),
                    'name': 'crop_diseases'
                }
        except:
            stats['crop_diseases'] = {'count': 0, 'error': 'Not initialized'}
        
        try:
            if self._animal_collection:
                stats['animal_health'] = {
                    'count': self._animal_collection.count(),
                    'name': 'animal_health'
                }
        except:
            stats['animal_health'] = {'count': 0, 'error': 'Not initialized'}
        
        return stats
    
    def reset(self) -> None:
        """Reset all collections (⚠️ Deletes all data!)"""
        logger.warning("Resetting all collections...")
        
        try:
            self.client.delete_collection("crop_diseases")
            self._crop_collection = None
            logger.info("Crop collection deleted")
        except:
            pass
        
        try:
            self.client.delete_collection("animal_health")
            self._animal_collection = None
            logger.info("Animal collection deleted")
        except:
            pass


# ==================== TESTING ====================

def test_vector_store():
    """Test vector store functionality"""
    print("🧪 Testing VectorStore...\n")
    
    store = VectorStore()
    
    # Test documents
    test_docs = [
        {'text': 'Tomato early blight causes dark spots on leaves', 'metadata': {'crop': 'tomato'}},
        {'text': 'Late blight affects potatoes and tomatoes', 'metadata': {'crop': 'potato'}},
    ]
    
    print("1. Initializing collections...")
    try:
        store.initialize_crop_collection(test_docs)
        print("   ✅ Collection initialized")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        return
    
    print("\n2. Querying...")
    try:
        results = store.query_crop_knowledge("tomato disease", n_results=2)
        print(f"   ✅ Found {len(results)} results")
        if results:
            print(f"   Top result: {results[0]['text'][:50]}...")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
    
    print("\n3. Stats:")
    stats = store.get_collection_stats()
    print(f"   {stats}")


if __name__ == "__main__":
    test_vector_store()