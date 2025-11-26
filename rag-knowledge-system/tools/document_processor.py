# tools/document_processor.py
"""
Production-grade document processor for RAG systems.
Supports PDF, TXT, DOCX with robust error handling and logging.
"""
import os
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import logging

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}
DEFAULT_CHUNK_SIZE = 1000  # Industry standard for RAG
DEFAULT_CHUNK_OVERLAP = 200  # 20% overlap is recommended
MAX_FILE_SIZE_MB = 50  # Safety limit


@dataclass
class ProcessingStats:
    """Statistics from document processing"""
    total_files: int = 0
    successful_files: int = 0
    failed_files: int = 0
    total_pages: int = 0
    total_chunks: int = 0
    errors: List[Dict[str, str]] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []


class DocumentProcessor:
    """
    Production-grade document processor with error handling and validation.
    
    Best practices implemented:
    - Type hints for all methods
    - Comprehensive error handling
    - Logging for debugging
    - File size validation
    - Encoding detection for text files
    - Metadata enrichment
    - Processing statistics
    """
    
    def __init__(
        self, 
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        max_file_size_mb: int = MAX_FILE_SIZE_MB
    ):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Target size for text chunks (default: 1000)
            chunk_overlap: Overlap between chunks for context (default: 200)
            max_file_size_mb: Maximum file size to process (default: 50)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        
        # Initialize text splitter with smart separators
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",  # Paragraph breaks
                "\n",    # Line breaks
                ". ",    # Sentences
                "! ",    # Exclamations
                "? ",    # Questions
                "; ",    # Semicolons
                ", ",    # Commas
                " ",     # Spaces
                ""       # Characters
            ],
            keep_separator=True
        )
        
        logger.info(f"DocumentProcessor initialized: chunk_size={chunk_size}, overlap={chunk_overlap}")
    
    def _validate_file(self, file_path: str) -> Tuple[bool, Optional[str]]:
        """
        Validate file before processing.
        
        Args:
            file_path: Path to file
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check existence
        if not os.path.exists(file_path):
            return False, f"File not found: {file_path}"
        
        # Check if it's a file (not directory)
        if not os.path.isfile(file_path):
            return False, f"Not a file: {file_path}"
        
        # Check extension
        ext = Path(file_path).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return False, f"Unsupported extension: {ext}"
        
        # Check file size
        file_size = os.path.getsize(file_path)
        if file_size > self.max_file_size_bytes:
            return False, f"File too large: {file_size / 1024 / 1024:.2f}MB (max: {self.max_file_size_bytes / 1024 / 1024}MB)"
        
        if file_size == 0:
            return False, "Empty file"
        
        return True, None
    
    def _generate_doc_id(self, file_path: str) -> str:
        """Generate unique document ID from file path."""
        return hashlib.md5(file_path.encode()).hexdigest()[:12]
    
    def _load_single_document(self, file_path: str) -> Tuple[List[Document], Optional[str]]:
        """
        Load a single document with appropriate loader.
        
        Args:
            file_path: Path to document
            
        Returns:
            Tuple of (documents, error_message)
        """
        ext = Path(file_path).suffix.lower()
        file_name = os.path.basename(file_path)
        
        try:
            # Select loader based on extension
            if ext == ".pdf":
                loader = PyPDFLoader(file_path)
            elif ext == ".txt":
                # Try UTF-8 first, fallback to latin-1
                try:
                    loader = TextLoader(file_path, encoding='utf-8')
                except UnicodeDecodeError:
                    logger.warning(f"UTF-8 decode failed for {file_name}, trying latin-1")
                    loader = TextLoader(file_path, encoding='latin-1')
            elif ext == ".docx":
                loader = UnstructuredWordDocumentLoader(file_path)
            else:
                return [], f"Unsupported extension: {ext}"
            
            # Load documents
            docs = loader.load()
            
            # Enrich metadata
            doc_id = self._generate_doc_id(file_path)
            for i, doc in enumerate(docs):
                doc.metadata.update({
                    "source": file_path,
                    "filename": file_name,
                    "doc_id": doc_id,
                    "page": doc.metadata.get("page", i + 1),
                    "file_type": ext[1:],  # Remove the dot
                    "total_pages": len(docs)
                })
            
            logger.info(f"✅ Loaded {len(docs)} pages from {file_name}")
            return docs, None
            
        except Exception as e:
            error_msg = f"Failed to load {file_name}: {str(e)}"
            logger.error(error_msg)
            return [], error_msg
    
    def load_documents(self, upload_folder: str) -> Tuple[List[Document], ProcessingStats]:
        """
        Load all documents from a folder.
        
        Args:
            upload_folder: Path to folder containing documents
            
        Returns:
            Tuple of (loaded documents, processing statistics)
        """
        stats = ProcessingStats()
        all_docs = []
        
        # Validate folder
        if not os.path.exists(upload_folder):
            logger.error(f"Folder not found: {upload_folder}")
            return all_docs, stats
        
        # Get all files
        try:
            files = [f for f in os.listdir(upload_folder) if os.path.isfile(os.path.join(upload_folder, f))]
        except Exception as e:
            logger.error(f"Error reading folder: {e}")
            return all_docs, stats
        
        if not files:
            logger.warning(f"No files found in {upload_folder}")
            return all_docs, stats
        
        stats.total_files = len(files)
        logger.info(f"Found {len(files)} files to process")
        
        # Process each file
        for file_name in files:
            file_path = os.path.join(upload_folder, file_name)
            
            # Validate
            is_valid, error_msg = self._validate_file(file_path)
            if not is_valid:
                logger.warning(f"Skipping {file_name}: {error_msg}")
                stats.failed_files += 1
                stats.errors.append({"file": file_name, "error": error_msg})
                continue
            
            # Load
            docs, error = self._load_single_document(file_path)
            
            if error:
                stats.failed_files += 1
                stats.errors.append({"file": file_name, "error": error})
            else:
                stats.successful_files += 1
                stats.total_pages += len(docs)
                all_docs.extend(docs)
        
        logger.info(f"📊 Loaded {stats.successful_files}/{stats.total_files} files, {stats.total_pages} total pages")
        return all_docs, stats
    
    def split_documents(self, documents: List[Document]) -> Tuple[List[Document], ProcessingStats]:
        """
        Split documents into chunks for embedding.
        
        Args:
            documents: List of documents to split
            
        Returns:
            Tuple of (document chunks, processing statistics)
        """
        stats = ProcessingStats()
        
        if not documents:
            logger.warning("No documents to split")
            return [], stats
        
        try:
            logger.info(f"Splitting {len(documents)} documents...")
            chunks = self.text_splitter.split_documents(documents)
            
            # Add chunk metadata
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "chunk_id": i,
                    "chunk_size": len(chunk.page_content),
                })
            
            stats.total_chunks = len(chunks)
            logger.info(f"✅ Created {len(chunks)} chunks")
            
            return chunks, stats
            
        except Exception as e:
            logger.error(f"Error splitting documents: {e}")
            stats.errors.append({"error": str(e)})
            return [], stats
    
    def process_folder(self, upload_folder: str) -> Tuple[List[Document], ProcessingStats]:
        """
        Complete pipeline: load → split → return chunks.
        
        Args:
            upload_folder: Path to folder with documents
            
        Returns:
            Tuple of (processed chunks, combined statistics)
        """
        logger.info(f"🚀 Starting document processing pipeline for: {upload_folder}")
        
        # Load documents
        documents, load_stats = self.load_documents(upload_folder)
        
        if not documents:
            logger.warning("No documents loaded, aborting pipeline")
            return [], load_stats
        
        # Split into chunks
        chunks, split_stats = self.split_documents(documents)
        
        # Combine stats
        combined_stats = ProcessingStats(
            total_files=load_stats.total_files,
            successful_files=load_stats.successful_files,
            failed_files=load_stats.failed_files,
            total_pages=load_stats.total_pages,
            total_chunks=split_stats.total_chunks,
            errors=load_stats.errors + split_stats.errors
        )
        
        logger.info(f"✅ Pipeline complete: {combined_stats.total_chunks} chunks from {combined_stats.successful_files} files")
        
        return chunks, combined_stats


# Example usage
if __name__ == "__main__":
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    
    # Test with a folder
    chunks, stats = processor.process_folder("data/uploads")
    
    print("\n📊 Processing Summary:")
    print(f"Files processed: {stats.successful_files}/{stats.total_files}")
    print(f"Total pages: {stats.total_pages}")
    print(f"Total chunks: {stats.total_chunks}")
    
    if stats.errors:
        print(f"\n⚠️ Errors ({len(stats.errors)}):")
        for error in stats.errors:
            print(f"  - {error}")
    
    if chunks:
        print(f"\n📄 Sample chunk:")
        print(f"Content: {chunks[0].page_content[:200]}...")
        print(f"Metadata: {chunks[0].metadata}")