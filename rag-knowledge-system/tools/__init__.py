# tools/__init__.py
"""
Central imports for RAG Knowledge System.
Ensures consistent imports across all modules.
"""

# Document Processing
from .document_processor import (
    DocumentProcessor,
    ProcessingStats,
    SUPPORTED_EXTENSIONS
)

# Vector Store
from .vector_store import (
    VectorStoreManager,
    VectorStoreStats,
    load_vector_store,
    store_embeddings,
    get_embedding_model as get_vector_embedding_model
)

# Graph Store
from .graph_store import (
    GraphStoreManager,
    MergeResult,
    GraphMetadata,
    load_graph,
    save_graph,
    merge_triples,  # Use the function, not method
    get_default_manager
)

# Graph Builder
from .graph_builder import (
    KnowledgeGraphBuilder,
    GraphStats
)

# Graph Extraction
from .graph_extractor import (
    extract_triples_from_chunk,
    extract_triples_bulk,
    extract_triples_with_stats,
    ExtractionStats,
    get_llm_for_graph
)

# Semantic Search
from .semantic_search import (
    SemanticSearchEngine,
    SearchResult,
    search_graph_nodes,
    get_embedding_model as get_semantic_embedding_model,
    extract_node_text,
    embed_texts
)

# Graph Auto-linking
from .graph_autolink import (
    add_similarity_links,
    add_similarity_links_with_stats,
    LinkingResult,
    GraphAutoLinker
)

# Enrichment Agent
from .enrichment_agent import (
    suggest_new_triples,
    suggest_triples_with_validation,
    enrich_graph_from_chunks,
    parse_triples_from_text,
    EnrichmentAgent
)

# Graph Visualizer
from .graph_visualizer import (
    GraphVisualizer,
    VisualizationConfig,
    display_graph_pyvis
)

# RAG Engine
from .rag_engine import (
    get_llm,
    format_docs,
    run_rag_pipeline,
    multi_doc_chain,
    get_prompt,
    merge_contexts
)

# Hybrid RAG
from .hybrid_rag import (
    run_hybrid_rag,
    HybridRAGEngine,
    format_triples,
    find_related_triples_semantic,
    find_related_triples_keyword,
    score_triple_relevance,
    get_graph_manager,
    get_semantic_engine
)

# User Profile - FIXED: Only import what's actually exported
from .user_profile import (
    UserProfileManager,
    UserPreferences,  # Changed from UserProfile
    default_profile,
    format_profile_context,
    create_custom_profile,
    get_profile_for_user,
    format_profile_for_rag,
    build_user_profile,
    detect_user_preferences
)

# Query Logger
from .logger import (
    QueryLogger,
    QueryLogEntry,
    ErrorLogEntry,
    get_logger,
    init_logger,
    log_query
)

__version__ = "1.0.0"

__all__ = [
    # Document Processing
    'DocumentProcessor',
    'ProcessingStats',
    'SUPPORTED_EXTENSIONS',
    
    # Vector Store
    'VectorStoreManager',
    'VectorStoreStats',
    'load_vector_store',
    'store_embeddings',
    'get_vector_embedding_model',
    
    # Graph Store
    'GraphStoreManager',
    'MergeResult',
    'GraphMetadata',
    'load_graph',
    'save_graph',
    'merge_triples',
    'get_default_manager',
    
    # Graph Builder
    'KnowledgeGraphBuilder',
    'GraphStats',
    
    # Graph Extraction
    'extract_triples_from_chunk',
    'extract_triples_bulk',
    'extract_triples_with_stats',
    'ExtractionStats',
    'get_llm_for_graph',
    
    # Semantic Search
    'SemanticSearchEngine',
    'SearchResult',
    'search_graph_nodes',
    'get_semantic_embedding_model',
    'extract_node_text',
    'embed_texts',
    
    # Graph Auto-linking
    'add_similarity_links',
    'add_similarity_links_with_stats',
    'LinkingResult',
    'GraphAutoLinker',
    
    # Enrichment
    'suggest_new_triples',
    'suggest_triples_with_validation',
    'enrich_graph_from_chunks',
    'parse_triples_from_text',
    'EnrichmentAgent',
    
    # Visualization
    'GraphVisualizer',
    'VisualizationConfig',
    'display_graph_pyvis',
    
    # RAG
    'get_llm',
    'format_docs',
    'run_rag_pipeline',
    'multi_doc_chain',
    'get_prompt',
    'merge_contexts',
    
    # Hybrid RAG
    'run_hybrid_rag',
    'HybridRAGEngine',
    'format_triples',
    'find_related_triples_semantic',
    'find_related_triples_keyword',
    'score_triple_relevance',
    'get_graph_manager',
    'get_semantic_engine',
    
    # User Profile - FIXED
    'UserProfileManager',
    'UserPreferences',  # Changed from UserProfile
    'default_profile',
    'format_profile_context',
    'create_custom_profile',
    'get_profile_for_user',
    'format_profile_for_rag',
    'build_user_profile',
    'detect_user_preferences',
    
    # Logging
    'QueryLogger',
    'QueryLogEntry',
    'ErrorLogEntry',
    'get_logger',
    'init_logger',
    'log_query',
]

# Module-level info
def get_system_info():
    """Get information about the RAG system."""
    return {
        "version": __version__,
        "modules": {
            "document_processing": "DocumentProcessor",
            "vector_store": "VectorStoreManager",
            "graph_store": "GraphStoreManager",
            "graph_builder": "KnowledgeGraphBuilder",
            "graph_extraction": "extract_triples_bulk",
            "semantic_search": "SemanticSearchEngine",
            "graph_linking": "GraphAutoLinker",
            "enrichment": "EnrichmentAgent",
            "visualization": "GraphVisualizer",
            "rag": "run_rag_pipeline",
            "hybrid_rag": "HybridRAGEngine",
            "user_profile": "UserProfileManager",
            "logging": "QueryLogger"
        },
        "features": [
            "Multi-format document processing (PDF, TXT, DOCX)",
            "Vector-based semantic search",
            "Knowledge graph extraction and storage",
            "Semantic graph search with caching",
            "Automatic graph node linking",
            "LLM-based graph enrichment",
            "Interactive graph visualization",
            "Standard RAG pipeline",
            "Hybrid RAG (Vector + Graph)",
            "User profile management",
            "Query logging and analytics"
        ]
    }

if __name__ == "__main__":
    import json
    info = get_system_info()
    print("\n🚀 RAG Knowledge System")
    print("=" * 60)
    print(json.dumps(info, indent=2))