# llm/rag_system.py
import os
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
from enum import Enum

# Updated LangChain imports (0.2+ compatible)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Setup logging
logger = logging.getLogger(__name__)


class KnowledgeCategory(str, Enum):
    """Categories for knowledge bases"""
    CROP = "crop"
    ANIMAL = "animal"


class RAGConfig:
    """Configuration for RAG system"""
    def __init__(
        self,
        data_dir: str = "data",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        retrieval_k: int = 3
    ):
        self.data_dir = Path(data_dir)
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retrieval_k = retrieval_k
        
        # Paths
        self.knowledge_dir = self.data_dir / "knowledge"
        self.embeddings_dir = self.data_dir / "embeddings"
        
        # Ensure directories exist
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)


class DualRAGSystem:
    """
    Manages separate RAG (Retrieval-Augmented Generation) systems for crops and animals.
    
    Features:
        - Dual vector stores for domain-specific retrieval
        - Automatic embedding generation and persistence
        - Intelligent text chunking with overlap
        - Metadata tracking for source attribution
    
    Example:
        rag = DualRAGSystem()
        docs = rag.retrieve_crop_info("tomato blight symptoms", k=3)
        for doc in docs:
            print(doc.page_content)
    """
    
    def __init__(self, config: Optional[RAGConfig] = None):
        """
        Initialize the dual RAG system.
        
        Args:
            config: Optional RAGConfig instance. Uses defaults if None.
            
        Raises:
            RuntimeError: If initialization fails
        """
        self.config = config or RAGConfig()
        
        logger.info("Initializing DualRAGSystem...")
        
        try:
            # Initialize embeddings model
            logger.info(f"Loading embedding model: {self.config.embedding_model}")
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.config.embedding_model,
                model_kwargs={'device': 'cpu'},  # Use 'cuda' if GPU available
                encode_kwargs={'normalize_embeddings': True}  # Better similarity scores
            )
            
            # Initialize text splitter
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
                separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""],
                length_function=len
            )
            
            # Setup vectorstores
            self._initialize_vectorstores()
            
            logger.info("DualRAGSystem initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG system: {str(e)}", exc_info=True)
            raise RuntimeError("RAG system initialization failed") from e
    
    def _initialize_vectorstores(self) -> None:
        """Initialize or load both vectorstores"""
        # Crop vectorstore
        crop_file = self.config.knowledge_dir / "crop_diseases.txt"
        crop_db = self.config.embeddings_dir / "crops"
        self.crop_vectorstore = self._build_vectorstore(
            crop_file, 
            crop_db, 
            KnowledgeCategory.CROP
        )
        
        # Animal vectorstore
        animal_file = self.config.knowledge_dir / "animal_health.txt"
        animal_db = self.config.embeddings_dir / "animals"
        self.animal_vectorstore = self._build_vectorstore(
            animal_file,
            animal_db,
            KnowledgeCategory.ANIMAL
        )
    
    def _build_vectorstore(
        self,
        file_path: Path,
        persist_dir: Path,
        category: KnowledgeCategory
    ) -> Chroma:
        """
        Creates or loads a vectorstore from a knowledge file.
        
        Args:
            file_path: Path to knowledge text file
            persist_dir: Directory to persist vectorstore
            category: Knowledge category for metadata
            
        Returns:
            Initialized Chroma vectorstore
            
        Raises:
            FileNotFoundError: If knowledge file doesn't exist
            RuntimeError: If vectorstore creation fails
        """
        # Check if persisted vectorstore exists and is valid
        if persist_dir.exists():
            try:
                logger.info(f"Loading existing vectorstore from {persist_dir}")
                vectorstore = Chroma(
                    persist_directory=str(persist_dir),
                    embedding_function=self.embeddings
                )
                
                # Validate vectorstore has data
                doc_count = vectorstore._collection.count()
                if doc_count > 0:
                    logger.info(f"Loaded {doc_count} documents from {category.value} vectorstore")
                    return vectorstore
                else:
                    logger.warning(f"Empty vectorstore at {persist_dir}, rebuilding...")
                    
            except Exception as e:
                logger.warning(f"Failed to load vectorstore from {persist_dir}: {e}")
        
        # Build new vectorstore from knowledge file
        logger.info(f"Building new vectorstore for {category.value} from {file_path}")
        
        if not file_path.exists():
            raise FileNotFoundError(
                f"Knowledge file not found: {file_path}\n"
                f"Please ensure the file exists or run data setup."
            )
        
        try:
            # Read knowledge file
            with open(file_path, 'r', encoding='utf-8') as f:
                raw_text = f.read()
            
            if not raw_text.strip():
                raise ValueError(f"Empty knowledge file: {file_path}")
            
            # Split into documents with metadata
            documents = self._process_knowledge_text(
                raw_text,
                str(file_path),
                category
            )
            
            if not documents:
                raise ValueError(f"No valid documents extracted from {file_path}")
            
            logger.info(f"Created {len(documents)} documents from {file_path}")
            
            # Create vectorstore
            vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=str(persist_dir)
            )
            
            logger.info(f"Vectorstore created and persisted to {persist_dir}")
            return vectorstore
            
        except Exception as e:
            logger.error(f"Failed to build vectorstore from {file_path}: {str(e)}", exc_info=True)
            raise RuntimeError(f"Vectorstore creation failed for {category.value}") from e
    
    def _process_knowledge_text(
        self,
        raw_text: str,
        source_file: str,
        category: KnowledgeCategory
    ) -> List[Document]:
        """
        Process raw knowledge text into chunked documents with metadata.
        
        Args:
            raw_text: Raw text content
            source_file: Source file path for metadata
            category: Knowledge category
            
        Returns:
            List of Document objects with content and metadata
        """
        # Split on double newlines first (assumes structured entries)
        entries = [e.strip() for e in raw_text.split("\n\n") if e.strip()]
        
        documents = []
        
        for i, entry in enumerate(entries):
            # Further split large entries if needed
            if len(entry) > self.config.chunk_size:
                chunks = self.text_splitter.split_text(entry)
                
                for j, chunk in enumerate(chunks):
                    documents.append(Document(
                        page_content=chunk,
                        metadata={
                            "source": source_file,
                            "category": category.value,
                            "entry_id": i,
                            "chunk_id": j,
                            "total_chunks": len(chunks)
                        }
                    ))
            else:
                documents.append(Document(
                    page_content=entry,
                    metadata={
                        "source": source_file,
                        "category": category.value,
                        "entry_id": i,
                        "chunk_id": 0,
                        "total_chunks": 1
                    }
                ))
        
        return documents
    
    def retrieve_crop_info(self, query: str, k: Optional[int] = None) -> List[Document]:
        """
        Retrieve relevant crop disease information.
        
        Args:
            query: Search query (symptoms, disease name, etc.)
            k: Number of results to return (defaults to config value)
            
        Returns:
            List of relevant Document objects
        """
        k = k or self.config.retrieval_k
        
        try:
            logger.info(f"Retrieving crop info for query: '{query}' (k={k})")
            results = self.crop_vectorstore.similarity_search(query, k=k)
            logger.info(f"Retrieved {len(results)} crop documents")
            return results
            
        except Exception as e:
            logger.error(f"Crop retrieval failed: {str(e)}", exc_info=True)
            return []
    
    def retrieve_animal_info(self, query: str, k: Optional[int] = None) -> List[Document]:
        """
        Retrieve relevant animal health information.
        
        Args:
            query: Search query (symptoms, condition name, etc.)
            k: Number of results to return (defaults to config value)
            
        Returns:
            List of relevant Document objects
        """
        k = k or self.config.retrieval_k
        
        try:
            logger.info(f"Retrieving animal info for query: '{query}' (k={k})")
            results = self.animal_vectorstore.similarity_search(query, k=k)
            logger.info(f"Retrieved {len(results)} animal documents")
            return results
            
        except Exception as e:
            logger.error(f"Animal retrieval failed: {str(e)}", exc_info=True)
            return []
    
    def retrieve_by_category(
        self,
        query: str,
        category: str,
        k: Optional[int] = None
    ) -> List[Document]:
        """
        Retrieve information based on category.
        
        Args:
            query: Search query
            category: 'crop' or 'animal'
            k: Number of results to return
            
        Returns:
            List of relevant Document objects
            
        Raises:
            ValueError: If category is invalid
        """
        try:
            category_enum = KnowledgeCategory(category.lower())
        except ValueError:
            logger.error(f"Invalid category: {category}")
            raise ValueError(
                f"Invalid category '{category}'. "
                f"Must be one of: {[c.value for c in KnowledgeCategory]}"
            )
        
        if category_enum == KnowledgeCategory.CROP:
            return self.retrieve_crop_info(query, k)
        else:
            return self.retrieve_animal_info(query, k)
    
    def retrieve_with_scores(
        self,
        query: str,
        category: str,
        k: Optional[int] = None
    ) -> List[tuple[Document, float]]:
        """
        Retrieve documents with similarity scores.
        
        Returns:
            List of (Document, score) tuples sorted by relevance
        """
        k = k or self.config.retrieval_k
        category_enum = KnowledgeCategory(category.lower())
        
        vectorstore = (
            self.crop_vectorstore if category_enum == KnowledgeCategory.CROP
            else self.animal_vectorstore
        )
        
        try:
            results = vectorstore.similarity_search_with_score(query, k=k)
            logger.info(f"Retrieved {len(results)} documents with scores")
            return results
        except Exception as e:
            logger.error(f"Scored retrieval failed: {e}")
            return []
    
    def add_knowledge(
        self,
        texts: List[str],
        category: str,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """
        Add new knowledge to the vectorstore dynamically.
        
        Args:
            texts: List of text content to add
            category: 'crop' or 'animal'
            metadatas: Optional metadata for each text
        """
        category_enum = KnowledgeCategory(category.lower())
        vectorstore = (
            self.crop_vectorstore if category_enum == KnowledgeCategory.CROP
            else self.animal_vectorstore
        )
        
        # Prepare documents
        docs = [
            Document(
                page_content=text,
                metadata=metadatas[i] if metadatas else {"source": "dynamic"}
            )
            for i, text in enumerate(texts)
        ]
        
        try:
            vectorstore.add_documents(docs)
            logger.info(f"Added {len(docs)} documents to {category} vectorstore")
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the RAG system.
        
        Returns:
            Dict containing document counts and configuration
        """
        try:
            crop_count = self.crop_vectorstore._collection.count()
            animal_count = self.animal_vectorstore._collection.count()
            
            return {
                "crop_documents": crop_count,
                "animal_documents": animal_count,
                "total_documents": crop_count + animal_count,
                "embedding_model": self.config.embedding_model,
                "chunk_size": self.config.chunk_size,
                "retrieval_k": self.config.retrieval_k
            }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {}
    
    def __del__(self):
        """Cleanup resources on deletion"""
        try:
            if hasattr(self, 'crop_vectorstore'):
                self.crop_vectorstore = None
            if hasattr(self, 'animal_vectorstore'):
                self.animal_vectorstore = None
            logger.info("RAG system resources cleaned up")
        except:
            pass


# Convenience function for singleton pattern
_rag_instance: Optional[DualRAGSystem] = None

def get_rag_system(config: Optional[RAGConfig] = None) -> DualRAGSystem:
    """Get global RAG system instance (singleton)"""
    global _rag_instance
    
    if _rag_instance is None:
        _rag_instance = DualRAGSystem(config)
    
    return _rag_instance


# Testing function
def test_rag():
    """Test RAG system functionality"""
    rag = DualRAGSystem()
    
    print("Stats:", rag.get_stats())
    
    # Test crop retrieval
    print("\n=== Testing Crop Retrieval ===")
    results = rag.retrieve_crop_info("tomato leaf spots", k=2)
    for doc in results:
        print(f"Content: {doc.page_content[:100]}...")
        print(f"Metadata: {doc.metadata}\n")
    
    # Test with scores
    print("\n=== Testing Scored Retrieval ===")
    scored_results = rag.retrieve_with_scores("chicken not eating", "animal", k=2)
    for doc, score in scored_results:
        print(f"Score: {score:.4f}")
        print(f"Content: {doc.page_content[:100]}...\n")


if __name__ == "__main__":
    test_rag()