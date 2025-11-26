# =============================================================================
# core/__init__.py
# =============================================================================
"""
Core processing modules: embeddings, entity extraction, memory management.
"""

from core.embeddings import (
    MultiModalEmbedder,
    get_embedder,
    EmbeddingCache,
    EmbeddingMetadata
)
from core.entity_extractor import (
    EntityExtractor,
    get_entity_extractor,
    Entity,
    EntityRelation,
    EntityCategory,
    ExtractionResult
)
from core.memory_manager import (
    MemoryManager,
    get_memory_manager,
    close_all_managers,
    MemoryTier,
    ConsolidationPriority,
    MemoryContext,
    RetrievalResult,
    MemoryStats
)
from core.processors import (
    InputProcessor,
    get_processor,
    ProcessingResult,
    ProcessingStatus,
    ImageMetadata,
    AudioMetadata,
    DocumentMetadata
)
from core.retrieval import (
    AdvancedRetrieval,
    get_advanced_retrieval,
    RetrievalStrategy,
    RetrievalConfig
)

__all__ = [
    # Embeddings
    'MultiModalEmbedder',
    'get_embedder',
    'EmbeddingCache',
    'EmbeddingMetadata',
    
    # Entity Extraction
    'EntityExtractor',
    'get_entity_extractor',
    'Entity',
    'EntityRelation',
    'EntityCategory',
    'ExtractionResult',
    
    # Memory Management
    'MemoryManager',
    'get_memory_manager',
    'close_all_managers',
    'MemoryTier',
    'ConsolidationPriority',
    'MemoryContext',
    'RetrievalResult',
    'MemoryStats',
    
    # Processing
    'InputProcessor',
    'get_processor',
    'ProcessingResult',
    'ProcessingStatus',
    'ImageMetadata',
    'AudioMetadata',
    'DocumentMetadata',
    
    # Retrieval
    'AdvancedRetrieval',
    'get_advanced_retrieval',
    'RetrievalStrategy',
    'RetrievalConfig',
]

